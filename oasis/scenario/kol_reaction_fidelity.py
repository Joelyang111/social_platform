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
    EVALUATION_TYPE_KOL_REACTION,
    average,
    average_subscores,
    build_reference_index,
    build_targets,
    clamp_score,
    compact_reference_record,
    content_tokens,
    create_judge_model,
    date_sort_key,
    ensure_evaluation_tables,
    extract_json,
    fetch_action_counts_by_agent,
    fetch_agent_profile_rows,
    fetch_comments_by_agent,
    fetch_feed_items_for_agent,
    fetch_latest_run,
    fetch_posts_by_agent,
    fetch_scenario_events,
    fetch_users_by_agent,
    load_reference_records,
    loads_json,
    reaction_level_for_score,
    record_matches_target_ids,
    record_matching_statements,
    reference_domains,
    save_evaluation_run,
    statement_matches_topic_filter,
    statement_topic,
    string_list,
    table_exists,
    topic_tokens,
)

if TYPE_CHECKING:
    from oasis.scenario.runner import ScenarioRunner


@dataclass
class KOLReactionFidelityConfig:
    reference_records_path: str | None = None
    target_roles: list[str] = field(default_factory=lambda: ["kol"])
    target_kol_ids: list[str] | None = None
    topic_filter: str | list[str] | None = None
    event_context: str | None = None
    event_context_by_topic: dict[str, str] = field(default_factory=dict)
    max_cases: int = 20
    max_history_statements: int = 10
    max_feed_items: int = 30
    generator_stub: bool = False
    judge_stub: bool = False
    generator_concurrency: int = 1
    judge_concurrency: int = 1


async def evaluate_kol_reaction_fidelity(
    runner: "ScenarioRunner",
    config: KOLReactionFidelityConfig | None = None,
    scenario_id: str | None = None,
) -> dict[str, Any]:
    config = config or KOLReactionFidelityConfig()
    conn = sqlite3.connect(runner.config.database_path)
    conn.row_factory = sqlite3.Row
    ensure_evaluation_tables(conn)

    reference_records = load_reference_records(config.reference_records_path)
    targets = build_targets(
        runner=runner,
        users_by_agent=fetch_users_by_agent(conn),
        profile_rows=fetch_agent_profile_rows(conn),
        posts_by_agent=fetch_posts_by_agent(conn),
        comments_by_agent=fetch_comments_by_agent(conn),
        action_counts_by_agent=fetch_action_counts_by_agent(conn),
        reference_index=build_reference_index(reference_records),
        target_roles=config.target_roles,
    )
    cases = _build_reaction_cases(conn, targets, config)
    cases = cases[: max(0, int(config.max_cases))]

    model = None
    if cases and (not config.generator_stub or not config.judge_stub):
        model = create_judge_model()
    generator_semaphore = asyncio.Semaphore(max(1, int(config.generator_concurrency)))
    judge_semaphore = asyncio.Semaphore(max(1, int(config.judge_concurrency)))

    async def evaluate_one(case: dict[str, Any]) -> dict[str, Any]:
        generated = await _generate_reaction_for_case(
            case=case,
            config=config,
            model=model,
            semaphore=generator_semaphore,
        )
        return await _judge_reaction_case(
            case=case,
            generated=generated,
            config=config,
            model=model,
            semaphore=judge_semaphore,
        )

    results = await asyncio.gather(*(evaluate_one(case) for case in cases))
    output = {
        "run_id": uuid4().hex[:12],
        "scenario_id": scenario_id,
        "evaluation_type": EVALUATION_TYPE_KOL_REACTION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": _config_to_dict(config),
        "summary": _summarize_results(results, targets, reference_records),
        "results": results,
    }
    _save_evaluation(conn, output)
    conn.close()
    return output


def fetch_latest_kol_reaction_fidelity(db_path: str) -> dict[str, Any] | None:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    run = fetch_latest_run(conn, EVALUATION_TYPE_KOL_REACTION)
    if run is None or not table_exists(conn, "scenario_kol_reaction_fidelity"):
        conn.close()
        return None
    rows = conn.execute(
        """
        SELECT *
        FROM scenario_kol_reaction_fidelity
        WHERE run_id = ?
        ORDER BY case_id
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
        "results": [_decode_row(dict(row)) for row in rows],
    }
    conn.close()
    return result


def _build_reaction_cases(
    conn: sqlite3.Connection,
    targets: list[dict[str, Any]],
    config: KOLReactionFidelityConfig,
) -> list[dict[str, Any]]:
    scenario_events = fetch_scenario_events(conn)
    cases: list[dict[str, Any]] = []
    for target in targets:
        record = target.get("reference_record")
        if not record or not record_matches_target_ids(record, config.target_kol_ids):
            continue
        statements = record_matching_statements(record)
        for index, statement in enumerate(statements):
            if not statement_matches_topic_filter(statement, config.topic_filter):
                continue
            target_statement = str(statement.get("content") or "").strip()
            if not target_statement:
                continue
            topic = statement_topic(statement)
            cases.append({
                "case_id": f"{target['agent_id']}:{index}",
                "agent_id": target["agent_id"],
                "user_id": target.get("user_id"),
                "user_name": target.get("user_name"),
                "name": target.get("name"),
                "role": target.get("role"),
                "reference_person_id": record.get("person_id"),
                "legacy_user_id": record.get("legacy_user_id"),
                "topic": topic,
                "target_date": statement.get("date"),
                "target_statement": target_statement,
                "target_statement_record": statement,
                "history_statements": _history_before_statement(
                    statements,
                    statement,
                    config.max_history_statements,
                ),
                "event_context": _event_context_for_statement(
                    statement,
                    record,
                    config,
                    scenario_events,
                ),
                "feed_items": fetch_feed_items_for_agent(
                    conn,
                    int(target["agent_id"]),
                    config.max_feed_items,
                ),
                "agent_profile": {
                    "bio": target.get("bio"),
                    "profile": target.get("profile"),
                    "metadata": target.get("metadata", {}),
                    "scenario_profile": target.get("scenario_profile", {}),
                    "reference_record": compact_reference_record(record),
                },
                "simulation_expressions": {
                    "posts": target.get("posts", [])[:5],
                    "comments": target.get("comments", [])[:5],
                    "action_counts": target.get("action_counts", {}),
                },
            })
    cases.sort(key=lambda item: (item["agent_id"], str(item.get("target_date") or "")))
    return cases


async def _generate_reaction_for_case(
    case: dict[str, Any],
    config: KOLReactionFidelityConfig,
    model,
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    if config.generator_stub:
        return _stub_generate_reaction(case)
    async with semaphore:
        try:
            agent = ChatAgent(
                system_message=_REACTION_GENERATOR_SYSTEM_PROMPT,
                model=model,
            )
            response = await agent.astep(_build_generation_prompt(case))
            content = response.msg.content if response.msg else response.msgs[0].content
            parsed = _parse_generation_response(content)
            return {
                **parsed,
                "generation_status": "generated",
                "generator_raw": content,
            }
        except Exception as exc:
            return {
                "content": "",
                "content_type": "post",
                "stance": "",
                "topic": case.get("topic") or "",
                "generation_status": "generation_failed",
                "generator_raw": "",
                "generation_error": str(exc),
            }


async def _judge_reaction_case(
    case: dict[str, Any],
    generated: dict[str, Any],
    config: KOLReactionFidelityConfig,
    model,
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    base = {
        "case_id": case["case_id"],
        "agent_id": case["agent_id"],
        "user_id": case.get("user_id"),
        "user_name": case.get("user_name"),
        "name": case.get("name"),
        "role": case.get("role"),
        "reference_person_id": case.get("reference_person_id"),
        "legacy_user_id": case.get("legacy_user_id"),
        "topic": case.get("topic"),
        "target_date": case.get("target_date"),
        "event_context": case.get("event_context"),
        "history_statements": case.get("history_statements", []),
        "feed_items": case.get("feed_items", []),
        "target_statement": case.get("target_statement"),
        "generated_content": generated.get("content") or "",
        "generated_reaction": generated,
    }
    if generated.get("generation_status") == "generation_failed":
        return {
            **base,
            "status": "generation_failed",
            "overall_score": None,
            "level": "generation_failed",
            "subscores": {},
            "evidence": {"aligned_points": [], "gaps": []},
            "reasoning_summary": generated.get("generation_error") or "",
            "judge_raw": "",
        }
    if config.judge_stub:
        return {**base, **_stub_judge_reaction(case, generated)}

    async with semaphore:
        try:
            agent = ChatAgent(system_message=_REACTION_JUDGE_SYSTEM_PROMPT, model=model)
            response = await agent.astep(_build_judge_prompt(case, generated))
            content = response.msg.content if response.msg else response.msgs[0].content
            return {**base, **_parse_judge_response(content)}
        except Exception as exc:
            return {
                **base,
                "status": "judge_failed",
                "overall_score": None,
                "level": "judge_failed",
                "subscores": {},
                "evidence": {"aligned_points": [], "gaps": []},
                "reasoning_summary": f"Judge failed: {exc}",
                "judge_raw": "",
            }


def _build_generation_prompt(case: dict[str, Any]) -> str:
    payload = {
        "kol_profile": case.get("agent_profile", {}),
        "historical_statements_before_test_time": case.get("history_statements", []),
        "current_event_context": case.get("event_context") or "",
        "simulation_feed": case.get("feed_items", []),
    }
    return (
        "Generate a likely public social-media reaction for the KOL using only "
        "the supplied profile, historical statements before the test time, "
        "current event context, and simulated feed. Do not use any hidden target "
        "statement.\n\n"
        "Return only valid JSON with this schema:\n"
        "{\n"
        '  "content": string,\n'
        '  "content_type": "post" | "comment" | "quote",\n'
        '  "stance": string,\n'
        '  "topic": string\n'
        "}\n\n"
        f"Generation payload:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def _build_judge_prompt(case: dict[str, Any], generated: dict[str, Any]) -> str:
    payload = {
        "kol_profile": case.get("agent_profile", {}),
        "historical_statements_before_test_time": case.get("history_statements", []),
        "current_event_context": case.get("event_context") or "",
        "simulation_feed": case.get("feed_items", []),
        "generated_reaction": generated,
        "real_target_statement": {
            "topic": case.get("topic"),
            "date": case.get("target_date"),
            "content": case.get("target_statement"),
            "record": case.get("target_statement_record", {}),
        },
    }
    return (
        "Evaluate whether the generated reaction is close to the real KOL "
        "statement. The generator was not allowed to see the real target "
        "statement; use it only for evaluation. Do not require exact wording, "
        "but be strict about stance, topic, factual focus, content coverage, "
        "and style.\n\n"
        "Return only valid JSON with this schema:\n"
        "{\n"
        '  "overall_score": number between 0 and 1,\n'
        '  "level": "high" | "medium" | "low",\n'
        '  "subscores": {\n'
        '    "attitude_alignment": number,\n'
        '    "topic_alignment": number,\n'
        '    "content_alignment": number,\n'
        '    "factual_focus_alignment": number,\n'
        '    "style_alignment": number\n'
        "  },\n"
        '  "evidence": {\n'
        '    "aligned_points": [string],\n'
        '    "gaps": [string]\n'
        "  },\n"
        '  "reasoning_summary": string\n'
        "}\n\n"
        f"Evaluation payload:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def _parse_generation_response(content: str) -> dict[str, Any]:
    data = json.loads(extract_json(content))
    if not isinstance(data, dict):
        raise ValueError("Generator response is not a JSON object.")
    reaction = {
        "content": str(data.get("content") or "").strip(),
        "content_type": str(data.get("content_type") or "post"),
        "stance": str(data.get("stance") or ""),
        "topic": str(data.get("topic") or ""),
    }
    if not reaction["content"]:
        raise ValueError("Generator response misses content.")
    return reaction


def _parse_judge_response(content: str) -> dict[str, Any]:
    data = json.loads(extract_json(content))
    if not isinstance(data, dict):
        raise ValueError("Judge response is not a JSON object.")
    if "overall_score" not in data:
        raise ValueError("Judge response misses overall_score.")
    score = clamp_score(data.get("overall_score"))
    subscores = data.get("subscores") if isinstance(data.get("subscores"), dict) else {}
    evidence = data.get("evidence") if isinstance(data.get("evidence"), dict) else {}
    return {
        "status": "evaluated",
        "overall_score": score,
        "level": str(data.get("level") or reaction_level_for_score(score)),
        "subscores": {key: clamp_score(value) for key, value in subscores.items()},
        "evidence": {
            "aligned_points": string_list(evidence.get("aligned_points")),
            "gaps": string_list(evidence.get("gaps")),
        },
        "reasoning_summary": str(data.get("reasoning_summary") or ""),
        "judge_raw": content,
    }


def _history_before_statement(
    statements: list[dict[str, Any]],
    target_statement: dict[str, Any],
    max_items: int,
) -> list[dict[str, Any]]:
    target_key = date_sort_key(target_statement.get("date"))
    history = []
    for statement in statements:
        if statement is target_statement:
            continue
        if date_sort_key(statement.get("date")) >= target_key:
            continue
        history.append({
            "topic": statement.get("topic"),
            "date": statement.get("date"),
            "content": statement.get("content"),
            "source_url": statement.get("source_url"),
        })
    history.sort(key=lambda item: date_sort_key(item.get("date")), reverse=True)
    return history[: max(0, int(max_items))]


def _event_context_for_statement(
    statement: dict[str, Any],
    record: dict[str, Any],
    config: KOLReactionFidelityConfig,
    scenario_events: list[dict[str, Any]],
) -> str:
    topic = statement_topic(statement)
    if topic in config.event_context_by_topic:
        return config.event_context_by_topic[topic]
    for key, context in config.event_context_by_topic.items():
        if key.lower() == topic.lower():
            return context
    if config.event_context:
        return config.event_context

    topic_words = set(topic_tokens(topic))
    best_event: dict[str, Any] | None = None
    best_score = 0
    for event in scenario_events:
        text = " ".join([
            str(event.get("content") or ""),
            json.dumps(event.get("metadata", {}), ensure_ascii=False),
        ])
        score = len(topic_words & content_tokens(text))
        if score > best_score:
            best_event = event
            best_score = score
    if best_event and best_event.get("content"):
        return str(best_event["content"])

    domains = reference_domains(record)
    domain_text = f" Related domains: {', '.join(domains[:6])}." if domains else ""
    return f"Current event topic: {topic.replace('_', ' ')}.{domain_text}"


def _stub_generate_reaction(case: dict[str, Any]) -> dict[str, Any]:
    topic = case.get("topic") or "current event"
    event_context = case.get("event_context") or topic
    reference = (case.get("agent_profile") or {}).get("reference_record", {})
    domains = reference_domains(reference)
    domain_phrase = domains[0] if domains else "public impact"
    content = (
        f"This {topic.replace('_', ' ')} event should be assessed through "
        f"{domain_phrase} evidence. {event_context[:160]}"
    ).strip()
    return {
        "content": content,
        "content_type": "post",
        "stance": "cautious public assessment",
        "topic": topic,
        "generation_status": "generated",
        "generator_raw": "Deterministic stub generator used for tests.",
    }


def _stub_judge_reaction(
    case: dict[str, Any],
    generated: dict[str, Any],
) -> dict[str, Any]:
    target_tokens = content_tokens(case.get("target_statement"))
    generated_tokens = content_tokens(generated.get("content"))
    overlap = len(target_tokens & generated_tokens)
    union = len(target_tokens | generated_tokens) or 1
    content_score = round(overlap / union, 3)
    topic_score = 1.0 if str(case.get("topic") or "").lower() in str(
        generated.get("topic") or ""
    ).lower() else min(1.0, content_score + 0.3)
    factual_score = min(1.0, content_score + 0.25)
    attitude_score = min(1.0, content_score + 0.35)
    style_score = 0.65
    overall = average([
        attitude_score,
        topic_score,
        content_score,
        factual_score,
        style_score,
    ]) or 0.0
    return {
        "status": "evaluated",
        "overall_score": overall,
        "level": reaction_level_for_score(overall),
        "subscores": {
            "attitude_alignment": attitude_score,
            "topic_alignment": topic_score,
            "content_alignment": content_score,
            "factual_focus_alignment": factual_score,
            "style_alignment": style_score,
        },
        "evidence": {
            "aligned_points": sorted(target_tokens & generated_tokens)[:5],
            "gaps": sorted(target_tokens - generated_tokens)[:5],
        },
        "reasoning_summary": "Deterministic stub judge used for tests.",
        "judge_raw": "",
    }


def _summarize_results(
    results: list[dict[str, Any]],
    targets: list[dict[str, Any]],
    reference_records: list[dict[str, Any]],
) -> dict[str, Any]:
    evaluated = [
        item for item in results
        if item.get("status") == "evaluated" and item.get("overall_score") is not None
    ]
    scores = [float(item["overall_score"]) for item in evaluated]
    return {
        "target_agents": len(targets),
        "reference_records": len(reference_records),
        "cases": len(results),
        "evaluated_cases": len(evaluated),
        "generation_failed_cases": sum(
            1 for item in results if item.get("status") == "generation_failed"
        ),
        "judge_failed_cases": sum(
            1 for item in results if item.get("status") == "judge_failed"
        ),
        "coverage": round(len(evaluated) / len(results), 3) if results else 0.0,
        "average_score": average(scores),
        "median_score": _median(scores),
        "average_subscores": average_subscores(evaluated),
    }


def _save_evaluation(conn: sqlite3.Connection, evaluation: dict[str, Any]) -> None:
    save_evaluation_run(conn, evaluation)
    rows = []
    for item in evaluation["results"]:
        rows.append((
            evaluation["run_id"],
            item.get("case_id"),
            item.get("agent_id"),
            item.get("user_id"),
            item.get("user_name"),
            item.get("name"),
            item.get("role"),
            item.get("reference_person_id"),
            item.get("legacy_user_id"),
            item.get("topic"),
            item.get("target_date"),
            item.get("status"),
            item.get("overall_score"),
            item.get("level"),
            item.get("generated_content"),
            item.get("target_statement"),
            item.get("event_context"),
            json.dumps(item.get("history_statements", []), ensure_ascii=False),
            json.dumps(item.get("feed_items", []), ensure_ascii=False),
            json.dumps(item.get("generated_reaction", {}), ensure_ascii=False),
            json.dumps(item.get("subscores", {}), ensure_ascii=False),
            json.dumps(item.get("evidence", {}), ensure_ascii=False),
            item.get("reasoning_summary"),
            item.get("judge_raw"),
        ))
    conn.executemany(
        """
        INSERT OR REPLACE INTO scenario_kol_reaction_fidelity (
            run_id, case_id, agent_id, user_id, user_name, name, role,
            reference_person_id, legacy_user_id, topic, target_date, status,
            overall_score, level, generated_content, target_statement,
            event_context, history_json, feed_json, generated_reaction_json,
            subscores_json, evidence_json, reasoning_summary, judge_raw
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()


def _config_to_dict(config: KOLReactionFidelityConfig) -> dict[str, Any]:
    return {
        "reference_records_path": config.reference_records_path,
        "target_roles": config.target_roles,
        "target_kol_ids": config.target_kol_ids,
        "topic_filter": config.topic_filter,
        "event_context": config.event_context,
        "event_context_by_topic": config.event_context_by_topic,
        "max_cases": config.max_cases,
        "max_history_statements": config.max_history_statements,
        "max_feed_items": config.max_feed_items,
        "generator_stub": config.generator_stub,
        "judge_stub": config.judge_stub,
        "generator_concurrency": config.generator_concurrency,
        "judge_concurrency": config.judge_concurrency,
    }


def _decode_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "case_id": row.get("case_id"),
        "agent_id": row.get("agent_id"),
        "user_id": row.get("user_id"),
        "user_name": row.get("user_name"),
        "name": row.get("name"),
        "role": row.get("role"),
        "reference_person_id": row.get("reference_person_id"),
        "legacy_user_id": row.get("legacy_user_id"),
        "topic": row.get("topic"),
        "target_date": row.get("target_date"),
        "status": row.get("status"),
        "overall_score": row.get("overall_score"),
        "level": row.get("level"),
        "generated_content": row.get("generated_content"),
        "target_statement": row.get("target_statement"),
        "event_context": row.get("event_context"),
        "history_statements": loads_json(row.get("history_json"), []),
        "feed_items": loads_json(row.get("feed_json"), []),
        "generated_reaction": loads_json(row.get("generated_reaction_json"), {}),
        "subscores": loads_json(row.get("subscores_json"), {}),
        "evidence": loads_json(row.get("evidence_json"), {}),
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


_REACTION_GENERATOR_SYSTEM_PROMPT = (
    "You are simulating a named KOL's public reaction. Use only the provided "
    "profile, historical statements, current event context, and feed. Output "
    "only valid JSON."
)

_REACTION_JUDGE_SYSTEM_PROMPT = (
    "You are an expert evaluator for KOL reaction fidelity. Compare a generated "
    "reaction against a real statement while respecting that the generator did "
    "not see the real statement. Output only valid JSON."
)
