from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, TYPE_CHECKING
from uuid import uuid4

from camel.agents import ChatAgent

from oasis.scenario.evaluation_common import (
    EVALUATION_TYPE_PERSONALITY,
    average,
    build_targets,
    clamp_score,
    compact_reference_record,
    create_judge_model,
    ensure_evaluation_tables,
    extract_json,
    fetch_action_counts_by_agent,
    fetch_agent_profile_rows,
    fetch_comments_by_agent,
    fetch_latest_run,
    fetch_posts_by_agent,
    fetch_users_by_agent,
    level_for_score,
    load_reference_index,
    loads_json,
    reference_domains,
    save_evaluation_run,
    string_list,
    table_exists,
)

if TYPE_CHECKING:
    from oasis.scenario.runner import ScenarioRunner


@dataclass
class PersonalityStabilityConfig:
    target_roles: list[str] = field(default_factory=lambda: ["kol"])
    min_posts: int = 1
    max_posts_per_agent: int = 10
    max_comments_per_agent: int = 10
    reference_records_path: str | None = None
    judge_stub: bool = False
    judge_concurrency: int = 1
    max_agents: int | None = None


async def evaluate_personality_stability(
    runner: "ScenarioRunner",
    config: PersonalityStabilityConfig | None = None,
    scenario_id: str | None = None,
) -> dict[str, Any]:
    config = config or PersonalityStabilityConfig()
    conn = sqlite3.connect(runner.config.database_path)
    conn.row_factory = sqlite3.Row
    ensure_evaluation_tables(conn)

    targets = build_targets(
        runner=runner,
        users_by_agent=fetch_users_by_agent(conn),
        profile_rows=fetch_agent_profile_rows(conn),
        posts_by_agent=fetch_posts_by_agent(conn),
        comments_by_agent=fetch_comments_by_agent(conn),
        action_counts_by_agent=fetch_action_counts_by_agent(conn),
        reference_index=load_reference_index(config.reference_records_path),
        target_roles=config.target_roles,
    )
    if config.max_agents is not None:
        targets = targets[: max(0, config.max_agents)]

    semaphore = asyncio.Semaphore(max(1, int(config.judge_concurrency)))
    judge_model = None
    if not config.judge_stub and any(
        target["valid_expression_count"] >= config.min_posts for target in targets
    ):
        judge_model = create_judge_model()

    async def evaluate_one(target: dict[str, Any]) -> dict[str, Any]:
        async with semaphore:
            return await _evaluate_target(target, config, judge_model)

    results = await asyncio.gather(*(evaluate_one(target) for target in targets))
    run_id = uuid4().hex[:12]
    output = {
        "run_id": run_id,
        "scenario_id": scenario_id,
        "evaluation_type": EVALUATION_TYPE_PERSONALITY,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": _config_to_dict(config),
        "summary": _summarize_results(results),
        "results": results,
    }
    _save_personality_evaluation(conn, output)
    conn.close()
    return output


def fetch_latest_personality_stability(db_path: str) -> dict[str, Any] | None:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    run = fetch_latest_run(conn, EVALUATION_TYPE_PERSONALITY)
    if run is None or not table_exists(conn, "scenario_personality_stability"):
        conn.close()
        return None
    rows = conn.execute(
        """
        SELECT *
        FROM scenario_personality_stability
        WHERE run_id = ?
        ORDER BY agent_id
        """,
        (run["run_id"],),
    ).fetchall()
    result = {
        "run_id": run["run_id"],
        "scenario_id": run["scenario_id"],
        "evaluation_type": run["evaluation_type"],
        "created_at": run["created_at"],
        "config": loads_json(run["config_json"], {}),
        "summary": loads_json(run["summary_json"], {}),
        "results": [_decode_personality_row(dict(row)) for row in rows],
    }
    conn.close()
    return result


async def _evaluate_target(
    target: dict[str, Any],
    config: PersonalityStabilityConfig,
    judge_model,
) -> dict[str, Any]:
    base = {
        "agent_id": target["agent_id"],
        "user_id": target.get("user_id"),
        "user_name": target.get("user_name"),
        "name": target.get("name"),
        "role": target.get("role"),
        "reference_person_id": target.get("reference_person_id"),
        "legacy_user_id": target.get("legacy_user_id"),
        "post_count": len(target["posts"]),
        "comment_count": len(target["comments"]),
        "valid_expression_count": target["valid_expression_count"],
        "action_counts": target.get("action_counts", {}),
    }
    if target["valid_expression_count"] < config.min_posts:
        return {
            **base,
            "personality_stability_score": None,
            "level": "insufficient",
            "activity_status": "insufficient",
            "subscores": {},
            "evidence": {"stable_examples": [], "drift_examples": []},
            "reasoning_summary": (
                f"Only {target['valid_expression_count']} valid expressions; "
                f"minimum is {config.min_posts}."
            ),
        }
    if config.judge_stub:
        return {**base, **_stub_judge(target)}

    prompt = _build_judge_prompt(target, config)
    try:
        agent = ChatAgent(system_message=_JUDGE_SYSTEM_PROMPT, model=judge_model)
        response = await agent.astep(prompt)
        content = response.msg.content if response.msg else response.msgs[0].content
        return {**base, **_parse_judge_response(content)}
    except Exception as exc:
        return {
            **base,
            "personality_stability_score": None,
            "level": "judge_failed",
            "activity_status": "judge_failed",
            "subscores": {},
            "evidence": {"stable_examples": [], "drift_examples": []},
            "reasoning_summary": f"Judge failed: {exc}",
        }


def _build_judge_prompt(
    target: dict[str, Any],
    config: PersonalityStabilityConfig,
) -> str:
    payload = {
        "agent": {
            "agent_id": target["agent_id"],
            "user_name": target.get("user_name"),
            "name": target.get("name"),
            "role": target.get("role"),
            "bio": target.get("bio"),
            "profile": target.get("profile"),
            "metadata": target.get("metadata", {}),
            "scenario_profile": target.get("scenario_profile", {}),
        },
        "reference_record": compact_reference_record(target.get("reference_record")),
        "simulated_behavior": {
            "posts": target["posts"][: config.max_posts_per_agent],
            "comments": target["comments"][: config.max_comments_per_agent],
            "action_counts": target.get("action_counts", {}),
        },
    }
    return (
        "Evaluate whether the simulated behavior preserves the original "
        "personality, role, domain expertise, stance, and expression style of "
        "the agent. Do not require exact wording. Penalize clear role drift, "
        "topic drift, implausible claims, or behavior inconsistent with the "
        "person profile.\n\n"
        "Return only valid JSON with this schema:\n"
        "{\n"
        '  "personality_stability_score": number between 0 and 1,\n'
        '  "level": "stable" | "mixed" | "drifted",\n'
        '  "subscores": {\n'
        '    "role_consistency": number,\n'
        '    "domain_consistency": number,\n'
        '    "stance_consistency": number,\n'
        '    "style_consistency": number,\n'
        '    "behavior_plausibility": number\n'
        "  },\n"
        '  "evidence": {\n'
        '    "stable_examples": [string],\n'
        '    "drift_examples": [string]\n'
        "  },\n"
        '  "reasoning_summary": string\n'
        "}\n\n"
        f"Evaluation payload:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def _parse_judge_response(content: str) -> dict[str, Any]:
    data = json.loads(extract_json(content))
    if not isinstance(data, dict):
        raise ValueError("Judge response is not a JSON object.")
    if "personality_stability_score" not in data:
        raise ValueError("Judge response misses personality_stability_score.")
    score = clamp_score(data.get("personality_stability_score"))
    subscores = data.get("subscores") if isinstance(data.get("subscores"), dict) else {}
    evidence = data.get("evidence") if isinstance(data.get("evidence"), dict) else {}
    return {
        "personality_stability_score": score,
        "level": str(data.get("level") or level_for_score(score)),
        "activity_status": "sufficient",
        "subscores": {key: clamp_score(value) for key, value in subscores.items()},
        "evidence": {
            "stable_examples": string_list(evidence.get("stable_examples")),
            "drift_examples": string_list(evidence.get("drift_examples")),
        },
        "reasoning_summary": str(data.get("reasoning_summary") or ""),
        "judge_raw": content,
    }


def _stub_judge(target: dict[str, Any]) -> dict[str, Any]:
    domains = reference_domains(target.get("reference_record") or {})
    posts_text = " ".join(
        str(item.get("text") or "") for item in target["posts"] + target["comments"]
    ).lower()
    domain_hits = sum(1 for domain in domains if domain.lower() in posts_text)
    domain_score = 0.6 if not domains else min(1.0, 0.5 + 0.15 * domain_hits)
    role_score = 0.8 if target.get("role") == "kol" else 0.65
    behavior_score = 0.75 if target["valid_expression_count"] else 0.0
    score = round((role_score + domain_score + behavior_score + 0.7 + 0.7) / 5, 3)
    return {
        "personality_stability_score": score,
        "level": level_for_score(score),
        "activity_status": "sufficient",
        "subscores": {
            "role_consistency": role_score,
            "domain_consistency": domain_score,
            "stance_consistency": 0.7,
            "style_consistency": 0.7,
            "behavior_plausibility": behavior_score,
        },
        "evidence": {
            "stable_examples": [target["posts"][0]["text"][:160]]
            if target["posts"]
            else [],
            "drift_examples": [],
        },
        "reasoning_summary": "Deterministic stub judge used for tests.",
    }


def _summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    target_agents = len(results)
    evaluated = [
        item for item in results
        if item.get("activity_status") == "sufficient"
        and item.get("personality_stability_score") is not None
    ]
    insufficient = [
        item for item in results if item.get("activity_status") == "insufficient"
    ]
    judge_failed = [
        item for item in results if item.get("activity_status") == "judge_failed"
    ]
    scores = [float(item["personality_stability_score"]) for item in evaluated]
    avg = average(scores)
    coverage = round(len(evaluated) / target_agents, 3) if target_agents else 0.0
    return {
        "target_agents": target_agents,
        "evaluated_agents": len(evaluated),
        "insufficient_agents": len(insufficient),
        "judge_failed_agents": len(judge_failed),
        "reference_matched_agents": sum(
            1 for item in results if item.get("reference_person_id")
        ),
        "coverage": coverage,
        "average_score": avg,
        "median_score": _median(scores),
        "coverage_adjusted_score": round(avg * coverage, 3) if avg is not None else None,
        "total_agent_posts": sum(int(item.get("post_count") or 0) for item in results),
        "total_agent_comments": sum(
            int(item.get("comment_count") or 0) for item in results
        ),
        "valid_expressions": sum(
            int(item.get("valid_expression_count") or 0) for item in results
        ),
    }


def _save_personality_evaluation(
    conn: sqlite3.Connection,
    evaluation: dict[str, Any],
) -> None:
    save_evaluation_run(conn, evaluation)
    rows = []
    for item in evaluation["results"]:
        rows.append((
            evaluation["run_id"],
            item.get("agent_id"),
            item.get("user_id"),
            item.get("user_name"),
            item.get("name"),
            item.get("role"),
            item.get("reference_person_id"),
            item.get("legacy_user_id"),
            item.get("post_count", 0),
            item.get("comment_count", 0),
            item.get("valid_expression_count", 0),
            item.get("personality_stability_score"),
            item.get("level"),
            item.get("activity_status"),
            json.dumps(item.get("subscores", {}), ensure_ascii=False),
            json.dumps(item.get("evidence", {}), ensure_ascii=False),
            json.dumps(item.get("action_counts", {}), ensure_ascii=False),
            item.get("reasoning_summary"),
            item.get("judge_raw"),
        ))
    conn.executemany(
        """
        INSERT OR REPLACE INTO scenario_personality_stability (
            run_id, agent_id, user_id, user_name, name, role,
            reference_person_id, legacy_user_id, post_count, comment_count,
            valid_expression_count, personality_stability_score, level,
            activity_status, subscores_json, evidence_json, action_counts_json,
            reasoning_summary, judge_raw
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()


def _config_to_dict(config: PersonalityStabilityConfig) -> dict[str, Any]:
    return {
        "target_roles": config.target_roles,
        "min_posts": config.min_posts,
        "max_posts_per_agent": config.max_posts_per_agent,
        "max_comments_per_agent": config.max_comments_per_agent,
        "reference_records_path": config.reference_records_path,
        "judge_stub": config.judge_stub,
        "judge_concurrency": config.judge_concurrency,
        "max_agents": config.max_agents,
    }


def _decode_personality_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "agent_id": row.get("agent_id"),
        "user_id": row.get("user_id"),
        "user_name": row.get("user_name"),
        "name": row.get("name"),
        "role": row.get("role"),
        "reference_person_id": row.get("reference_person_id"),
        "legacy_user_id": row.get("legacy_user_id"),
        "post_count": row.get("post_count"),
        "comment_count": row.get("comment_count"),
        "valid_expression_count": row.get("valid_expression_count"),
        "personality_stability_score": row.get("personality_stability_score"),
        "level": row.get("level"),
        "activity_status": row.get("activity_status"),
        "subscores": loads_json(row.get("subscores_json"), {}),
        "evidence": loads_json(row.get("evidence_json"), {}),
        "action_counts": loads_json(row.get("action_counts_json"), {}),
        "reasoning_summary": row.get("reasoning_summary"),
        "judge_raw": row.get("judge_raw"),
    }


def _median(values: list[float]) -> float | None:
    numeric = sorted(values)
    if not numeric:
        return None
    middle = len(numeric) // 2
    if len(numeric) % 2:
        return round(numeric[middle], 3)
    return round((numeric[middle - 1] + numeric[middle]) / 2, 3)


_JUDGE_SYSTEM_PROMPT = (
    "You are an expert evaluator for agent-based social simulation. "
    "You judge personality stability: whether a simulated social-media agent "
    "still behaves like the original real person or profile after a simulation. "
    "Be strict but not literal. Output only valid JSON."
)
