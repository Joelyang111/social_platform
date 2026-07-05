from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, TYPE_CHECKING
from uuid import uuid4

from oasis.scenario.evaluation_common import (
    EVALUATION_TYPE_TEMPORAL_STATEMENT,
    average,
    best_topic_for_text,
    build_reference_index,
    clamp_score,
    content_tokens,
    date_sort_key,
    ensure_evaluation_tables,
    fetch_agent_profile_rows,
    fetch_latest_run,
    fetch_simulated_expression_items,
    fetch_users_by_agent,
    is_int_like,
    load_reference_records,
    loads_json,
    match_reference_record,
    normalize_key,
    record_matches_target_ids,
    record_matching_statements,
    reference_domains,
    save_evaluation_run,
    statement_matches_topic_filter,
    statement_topic,
    table_exists,
    topic_tokens,
)

if TYPE_CHECKING:
    from oasis.scenario.runner import ScenarioRunner


@dataclass
class TemporalStatementMatchingConfig:
    reference_records_path: str | None = None
    topic_filter: str | list[str] | None = None
    target_kol_ids: list[str] | None = None
    include_comments: bool = True
    include_reposts: bool = True
    include_news_posts: bool = False
    min_match_score: float = 0.5
    max_real_statements: int | None = None
    max_candidates_per_statement: int | None = None
    top_k_candidates: int = 3
    time_score_mode: str = "discrete"
    time_decay_lambda: float = 0.7
    weights: dict[str, float] = field(default_factory=lambda: {
        "time": 0.25,
        "actor": 0.20,
        "topic": 0.20,
        "content": 0.25,
        "stance": 0.10,
    })


async def evaluate_temporal_statement_matching(
    runner: "ScenarioRunner",
    config: TemporalStatementMatchingConfig | None = None,
    scenario_id: str | None = None,
) -> dict[str, Any]:
    config = config or TemporalStatementMatchingConfig()
    conn = sqlite3.connect(runner.config.database_path)
    conn.row_factory = sqlite3.Row
    ensure_evaluation_tables(conn)

    reference_records = load_reference_records(config.reference_records_path)
    real_cases = _build_real_statement_cases(reference_records, config)
    if config.max_real_statements is not None:
        real_cases = real_cases[: max(0, int(config.max_real_statements))]

    topic_profiles = _build_topic_profiles(real_cases)
    actor_profiles = _build_actor_profiles(
        runner=runner,
        users_by_agent=fetch_users_by_agent(conn),
        profile_rows=fetch_agent_profile_rows(conn),
        reference_index=build_reference_index(reference_records),
    )
    simulated_statements = _prepare_simulated_statements(
        runner=runner,
        expression_items=fetch_simulated_expression_items(
            conn,
            include_comments=config.include_comments,
            include_reposts=config.include_reposts,
            include_news_posts=config.include_news_posts,
        ),
        actor_profiles=actor_profiles,
        topic_profiles=topic_profiles,
    )

    results = [
        _match_real_statement(case, simulated_statements, config)
        for case in real_cases
    ]
    output = {
        "run_id": uuid4().hex[:12],
        "scenario_id": scenario_id,
        "evaluation_type": EVALUATION_TYPE_TEMPORAL_STATEMENT,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": _config_to_dict(config),
        "summary": _summarize_results(results, real_cases, simulated_statements),
        "results": results,
    }
    _save_evaluation(conn, output)
    conn.close()
    return output


def fetch_latest_temporal_statement_matching(db_path: str) -> dict[str, Any] | None:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    run = fetch_latest_run(conn, EVALUATION_TYPE_TEMPORAL_STATEMENT)
    if run is None or not table_exists(conn, "scenario_temporal_statement_matching"):
        conn.close()
        return None
    rows = conn.execute(
        """
        SELECT *
        FROM scenario_temporal_statement_matching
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


def _build_real_statement_cases(
    records: list[dict[str, Any]],
    config: TemporalStatementMatchingConfig,
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for record in records:
        if not record_matches_target_ids(record, config.target_kol_ids):
            continue
        for index, statement in enumerate(record_matching_statements(record)):
            if not statement_matches_topic_filter(statement, config.topic_filter):
                continue
            content = str(statement.get("content") or "").strip()
            if not content:
                continue
            real_topic = statement_topic(statement)
            cases.append({
                "case_id": f"{record.get('person_id') or record.get('legacy_user_id') or 'record'}:{index}",
                "record": record,
                "statement": statement,
                "real_person_id": record.get("person_id"),
                "real_legacy_user_id": record.get("legacy_user_id"),
                "real_name": (record.get("identity") or {}).get("name"),
                "real_role": _real_role_label(record),
                "real_domains": reference_domains(record),
                "real_domain_tokens": _record_domain_tokens(record),
                "real_role_tokens": _record_role_tokens(record),
                "real_topic": real_topic,
                "real_topic_tokens": topic_tokens(real_topic),
                "real_date": statement.get("date"),
                "real_month": _month_index_from_date(statement.get("date")),
                "real_statement": content,
                "real_tokens": content_tokens(content),
                "real_stance": _stance_categories(content),
            })
    cases.sort(key=lambda item: (str(item.get("real_date") or ""), item["case_id"]))
    return cases


def _build_actor_profiles(
    runner: "ScenarioRunner",
    users_by_agent: dict[int, dict[str, Any]],
    profile_rows: dict[int, dict[str, Any]],
    reference_index: dict[str, dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    profiles: dict[int, dict[str, Any]] = {}
    for agent_id, agent in runner.env.agent_graph.get_agents():
        user_info = agent.user_info
        user_row = users_by_agent.get(agent_id, {})
        profile_row = profile_rows.get(agent_id, {})
        metadata = (user_info.profile or {}).get("other_info", {})
        reference_record = match_reference_record(
            {
                "user_name": user_row.get("user_name") or user_info.user_name,
                "name": user_row.get("name") or user_info.name,
                "metadata": metadata,
            },
            reference_index,
        )
        role = (
            profile_row.get("role")
            or getattr(agent, "oasis_scenario_role", None)
            or metadata.get("agent_type")
            or "ordinary"
        )
        profile_text = " ".join([
            str(user_row.get("bio") or user_info.description or ""),
            str(metadata.get("user_profile") or ""),
            json.dumps(metadata, ensure_ascii=False),
        ])
        profiles[int(agent_id)] = {
            "agent_id": int(agent_id),
            "user_id": user_row.get("user_id"),
            "user_name": user_row.get("user_name") or user_info.user_name,
            "name": user_row.get("name") or user_info.name,
            "role": str(role),
            "profile_text": profile_text,
            "reference_record": reference_record,
            "person_id": reference_record.get("person_id") if reference_record else None,
            "legacy_user_id": (
                reference_record.get("legacy_user_id") if reference_record else None
            ),
            "domain_tokens": _actor_domain_tokens(reference_record, profile_text),
            "role_tokens": _actor_role_tokens(reference_record, str(role), profile_text),
        }
    return profiles


def _build_topic_profiles(real_cases: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    profiles: dict[str, dict[str, Any]] = {}
    for case in real_cases:
        topic = str(case["real_topic"])
        profile = profiles.setdefault(topic, {"keywords": set(topic_tokens(topic))})
        profile["keywords"].update(case["real_tokens"])
    for profile in profiles.values():
        profile["keywords"] = sorted(profile["keywords"])
    return profiles


def _prepare_simulated_statements(
    runner: "ScenarioRunner",
    expression_items: list[dict[str, Any]],
    actor_profiles: dict[int, dict[str, Any]],
    topic_profiles: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    simulated = []
    for item in expression_items:
        text = str(item.get("text") or "")
        tokens = content_tokens(text)
        if not tokens:
            continue
        actor = actor_profiles.get(int(item["agent_id"])) if item.get("agent_id") is not None else {}
        topic, topic_confidence, matched_keywords = best_topic_for_text(text, topic_profiles)
        created_at = item.get("created_at")
        simulated.append({
            **item,
            "actor": actor,
            "text": text,
            "tokens": tokens,
            "stance": _stance_categories(text),
            "assigned_topic": topic,
            "topic_confidence": topic_confidence,
            "matched_keywords": matched_keywords,
            "month": _month_index_from_simulated_time(created_at, runner),
            "time_bin": _month_bin_from_simulated_time(created_at, runner),
        })
    return simulated


def _match_real_statement(
    case: dict[str, Any],
    simulated_statements: list[dict[str, Any]],
    config: TemporalStatementMatchingConfig,
) -> dict[str, Any]:
    candidate_scores = [
        _score_candidate(case, candidate, config)
        for candidate in simulated_statements
    ]
    candidate_scores.sort(key=lambda item: item["match_score"], reverse=True)
    if config.max_candidates_per_statement is not None:
        candidate_scores = candidate_scores[: max(0, int(config.max_candidates_per_statement))]
    best = candidate_scores[0] if candidate_scores else None
    matched = bool(best and best["match_score"] >= config.min_match_score)
    top_candidates = [
        _candidate_brief(item) for item in candidate_scores[: max(0, config.top_k_candidates)]
    ]
    base = {
        "case_id": case["case_id"],
        "real_person_id": case.get("real_person_id"),
        "real_legacy_user_id": case.get("real_legacy_user_id"),
        "real_name": case.get("real_name"),
        "real_role": case.get("real_role"),
        "real_domains": case.get("real_domains", []),
        "real_topic": case.get("real_topic"),
        "real_date": case.get("real_date"),
        "real_statement": case.get("real_statement"),
        "matched": matched,
        "top_candidates": top_candidates,
    }
    if not best:
        return {
            **base,
            "match_score": None,
            "match_level": "no_candidate",
            "scores": {},
            "simulated_statement": {},
            "reason": "No simulated statements were available.",
        }
    return {
        **base,
        "match_score": best["match_score"],
        "match_level": _match_level(best["match_score"], matched),
        "scores": best["scores"],
        "simulated_statement": best["simulated_statement"],
        "reason": _match_reason(best),
    }


def _score_candidate(
    case: dict[str, Any],
    candidate: dict[str, Any],
    config: TemporalStatementMatchingConfig,
) -> dict[str, Any]:
    scores = {
        "time": _time_score(
            case.get("real_month"),
            candidate.get("month"),
            config,
        ),
        "actor": _actor_score(case, candidate.get("actor") or {}),
        "topic": _topic_score(case, candidate),
        "content": _content_score(case.get("real_tokens", set()), candidate.get("tokens", set())),
        "stance": _stance_score(case.get("real_stance", set()), candidate.get("stance", set())),
    }
    weights = _normalized_weights(config.weights)
    match_score = round(
        sum(scores[key] * weights[key] for key in weights),
        3,
    )
    return {
        "match_score": match_score,
        "scores": scores,
        "simulated_statement": _simulated_statement_payload(candidate),
    }


def _time_score(
    real_month: int | None,
    simulated_month: int | None,
    config: TemporalStatementMatchingConfig,
) -> float:
    if real_month is None or simulated_month is None:
        return 0.0
    diff = abs(simulated_month - real_month)
    if config.time_score_mode == "exponential":
        return clamp_score(math.exp(-max(0.0, config.time_decay_lambda) * diff))
    if diff == 0:
        return 1.0
    if diff == 1:
        return 0.7
    if diff == 2:
        return 0.4
    return 0.0


def _actor_score(case: dict[str, Any], actor: dict[str, Any]) -> float:
    if not actor:
        return 0.0
    if _same_person(case, actor):
        return 1.0
    domain_score = _token_cosine(
        set(case.get("real_domain_tokens", set())),
        set(actor.get("domain_tokens", set())),
    )
    role_score = _token_cosine(
        set(case.get("real_role_tokens", set())),
        set(actor.get("role_tokens", set())),
    )
    if domain_score >= 0.2 and role_score >= 0.2:
        return 0.8
    if domain_score >= 0.2:
        return 0.65
    if role_score >= 0.2:
        return 0.45
    return 0.0


def _same_person(case: dict[str, Any], actor: dict[str, Any]) -> bool:
    person_id = normalize_key(case.get("real_person_id"))
    legacy_user_id = normalize_key(case.get("real_legacy_user_id"))
    return bool(
        (person_id and person_id == normalize_key(actor.get("person_id")))
        or (
            legacy_user_id
            and legacy_user_id == normalize_key(actor.get("legacy_user_id"))
        )
        or (
            legacy_user_id
            and legacy_user_id == normalize_key(actor.get("user_name"))
        )
    )


def _topic_score(case: dict[str, Any], candidate: dict[str, Any]) -> float:
    real_topic = normalize_key(case.get("real_topic"))
    candidate_topic = normalize_key(candidate.get("assigned_topic"))
    if real_topic and candidate_topic == real_topic:
        return 1.0
    overlap = _token_cosine(
        set(case.get("real_topic_tokens", set())),
        topic_tokens(candidate.get("assigned_topic") or candidate.get("text") or ""),
    )
    if overlap > 0:
        return min(0.5, round(overlap, 3))
    return 0.0


def _content_score(real_tokens: set[str], simulated_tokens: set[str]) -> float:
    return _token_cosine(real_tokens, simulated_tokens)


def _stance_score(real_stance: set[str], simulated_stance: set[str]) -> float:
    if not real_stance and not simulated_stance:
        return 0.5
    if _contradictory_stance(real_stance, simulated_stance):
        return 0.0
    if real_stance == simulated_stance:
        return 1.0
    overlap = real_stance & simulated_stance
    if overlap:
        return max(0.5, round(len(overlap) / max(len(real_stance), len(simulated_stance)), 3))
    return 0.0


def _token_cosine(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return clamp_score(len(left & right) / math.sqrt(len(left) * len(right)))


def _stance_categories(text: Any) -> set[str]:
    normalized = normalize_key(text)
    categories: set[str] = set()
    if any(term in normalized for term in [
        "risk", "danger", "warn", "threat", "hazard", "concern",
        "respiratory", "acidic", "health", "unsafe", "harm",
    ]):
        categories.add("risk_alert")
    if any(term in normalized for term in [
        "safe", "low risk", "no danger", "not dangerous", "contained",
        "under control",
    ]):
        categories.add("reassurance")
    if any(term in normalized for term in [
        "condemn", "blame", "attack", "violate", "illegal", "responsible",
    ]):
        categories.add("blame")
    if any(term in normalized for term in [
        "oil", "price", "market", "finance", "trade", "economic",
    ]):
        categories.add("economic")
    if any(term in normalized for term in [
        "policy", "government", "response", "regulation", "public",
        "monitor", "assess", "should",
    ]):
        categories.add("policy_response")
    if any(term in normalized for term in [
        "may", "could", "likely", "possible", "investigate", "uncertain",
    ]):
        categories.add("uncertainty")
    return categories


def _contradictory_stance(left: set[str], right: set[str]) -> bool:
    return (
        ("risk_alert" in left and "reassurance" in right)
        or ("reassurance" in left and "risk_alert" in right)
    )


def _month_index_from_date(value: Any) -> int | None:
    key = date_sort_key(value)
    if key[0] == 0:
        return None
    return key[0] * 12 + key[1] - 1


def _month_bin_from_date(value: Any) -> str | None:
    key = date_sort_key(value)
    if key[0] == 0:
        return None
    return f"{key[0]:04d}-{key[1]:02d}"


def _month_index_from_simulated_time(
    value: Any,
    runner: "ScenarioRunner",
) -> int | None:
    dt = _datetime_from_simulated_time(value, runner)
    if dt is not None:
        return dt.year * 12 + dt.month - 1
    return _month_index_from_date(value)


def _month_bin_from_simulated_time(
    value: Any,
    runner: "ScenarioRunner",
) -> str | None:
    dt = _datetime_from_simulated_time(value, runner)
    if dt is not None:
        return dt.strftime("%Y-%m")
    return _month_bin_from_date(value)


def _datetime_from_simulated_time(
    value: Any,
    runner: "ScenarioRunner",
) -> datetime | None:
    if value is None or value == "":
        return None
    if is_int_like(value):
        step = int(float(value))
        return runner.config.simulation.start_datetime + timedelta(
            minutes=runner.config.simulation.step_minutes * step
        )
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def _record_domain_tokens(record: dict[str, Any]) -> set[str]:
    values = reference_domains(record)
    profile = record.get("profile") or {}
    values.extend([
        profile.get("primary_domain"),
        profile.get("short_bio"),
        profile.get("primary_organization"),
    ])
    return content_tokens(" ".join(str(item) for item in values if item))


def _record_role_tokens(record: dict[str, Any]) -> set[str]:
    values = [record.get("legacy_role_type")]
    for role in record.get("roles") or []:
        if not isinstance(role, dict):
            continue
        values.extend([
            role.get("role_type"),
            role.get("role_family"),
            role.get("title"),
            role.get("organization"),
            role.get("organization_type"),
        ])
    return content_tokens(" ".join(str(item) for item in values if item))


def _actor_domain_tokens(
    reference_record: dict[str, Any] | None,
    profile_text: str,
) -> set[str]:
    tokens = content_tokens(profile_text)
    if reference_record:
        tokens |= _record_domain_tokens(reference_record)
    return tokens


def _actor_role_tokens(
    reference_record: dict[str, Any] | None,
    role: str,
    profile_text: str,
) -> set[str]:
    tokens = content_tokens(f"{role} {profile_text}")
    if reference_record:
        tokens |= _record_role_tokens(reference_record)
    return tokens


def _real_role_label(record: dict[str, Any]) -> str:
    roles = [role for role in record.get("roles") or [] if isinstance(role, dict)]
    if roles:
        primary = next((role for role in roles if role.get("is_primary")), roles[0])
        return str(
            primary.get("role_type")
            or primary.get("role_family")
            or primary.get("title")
            or ""
        )
    return str(record.get("legacy_role_type") or "")


def _normalized_weights(weights: dict[str, float]) -> dict[str, float]:
    defaults = {
        "time": 0.25,
        "actor": 0.20,
        "topic": 0.20,
        "content": 0.25,
        "stance": 0.10,
    }
    merged = {
        key: max(0.0, float(weights.get(key, default)))
        for key, default in defaults.items()
    }
    total = sum(merged.values())
    if total <= 0:
        return defaults
    return {key: value / total for key, value in merged.items()}


def _simulated_statement_payload(candidate: dict[str, Any]) -> dict[str, Any]:
    actor = candidate.get("actor") or {}
    return {
        "kind": candidate.get("kind"),
        "id": candidate.get("id"),
        "post_id": candidate.get("post_id"),
        "agent_id": candidate.get("agent_id"),
        "user_name": actor.get("user_name") or candidate.get("user_name"),
        "name": actor.get("name"),
        "role": actor.get("role") or candidate.get("role"),
        "created_at": candidate.get("created_at"),
        "time_bin": candidate.get("time_bin"),
        "assigned_topic": candidate.get("assigned_topic"),
        "topic_confidence": candidate.get("topic_confidence"),
        "matched_keywords": candidate.get("matched_keywords"),
        "content": candidate.get("text"),
    }


def _candidate_brief(scored: dict[str, Any]) -> dict[str, Any]:
    statement = scored["simulated_statement"]
    return {
        "match_score": scored["match_score"],
        "scores": scored["scores"],
        "kind": statement.get("kind"),
        "id": statement.get("id"),
        "agent_id": statement.get("agent_id"),
        "user_name": statement.get("user_name"),
        "role": statement.get("role"),
        "time_bin": statement.get("time_bin"),
        "assigned_topic": statement.get("assigned_topic"),
        "content": str(statement.get("content") or "")[:240],
    }


def _match_level(score: float | None, matched: bool) -> str:
    if score is None:
        return "no_candidate"
    if not matched:
        return "unmatched"
    if score >= 0.75:
        return "strong"
    return "partial"


def _match_reason(best: dict[str, Any]) -> str:
    scores = best["scores"]
    statement = best["simulated_statement"]
    return (
        f"Best candidate score={best['match_score']}; "
        f"time={scores['time']}, actor={scores['actor']}, "
        f"topic={scores['topic']}, content={scores['content']}, "
        f"stance={scores['stance']}; matched {statement.get('kind')} "
        f"{statement.get('id')} by {statement.get('user_name') or 'unknown'}."
    )


def _summarize_results(
    results: list[dict[str, Any]],
    real_cases: list[dict[str, Any]],
    simulated_statements: list[dict[str, Any]],
) -> dict[str, Any]:
    matched = [item for item in results if item.get("matched")]
    scores = [
        float(item["match_score"]) for item in results
        if item.get("match_score") is not None
    ]
    component_keys = ["time", "actor", "topic", "content", "stance"]
    average_components = {}
    for key in component_keys:
        values = [
            item.get("scores", {}).get(key)
            for item in results
            if item.get("scores", {}).get(key) is not None
        ]
        average_components[key] = average(values)
    avg = average(scores)
    coverage = round(len(matched) / len(real_cases), 3) if real_cases else 0.0
    return {
        "real_statements": len(real_cases),
        "simulated_statements": len(simulated_statements),
        "matched_statements": len(matched),
        "coverage": coverage,
        "average_score": avg,
        "median_score": _median(scores),
        "coverage_adjusted_score": round(avg * coverage, 3) if avg is not None else None,
        "average_components": average_components,
        "strong_matches": sum(1 for item in matched if item.get("match_level") == "strong"),
        "partial_matches": sum(1 for item in matched if item.get("match_level") == "partial"),
        "unmatched_statements": len(real_cases) - len(matched),
    }


def _save_evaluation(conn: sqlite3.Connection, evaluation: dict[str, Any]) -> None:
    save_evaluation_run(conn, evaluation)
    rows = []
    for item in evaluation["results"]:
        simulated = item.get("simulated_statement", {})
        rows.append((
            evaluation["run_id"],
            item.get("case_id"),
            item.get("real_person_id"),
            item.get("real_legacy_user_id"),
            item.get("real_name"),
            item.get("real_role"),
            json.dumps(item.get("real_domains", []), ensure_ascii=False),
            item.get("real_topic"),
            item.get("real_date"),
            item.get("real_statement"),
            1 if item.get("matched") else 0,
            item.get("match_score"),
            item.get("match_level"),
            json.dumps(item.get("scores", {}), ensure_ascii=False),
            simulated.get("kind"),
            simulated.get("id"),
            simulated.get("agent_id"),
            simulated.get("user_name"),
            simulated.get("name"),
            simulated.get("role"),
            str(simulated.get("created_at")) if simulated.get("created_at") is not None else None,
            simulated.get("time_bin"),
            simulated.get("assigned_topic"),
            simulated.get("content"),
            json.dumps(item.get("top_candidates", []), ensure_ascii=False),
            item.get("reason"),
        ))
    conn.executemany(
        """
        INSERT OR REPLACE INTO scenario_temporal_statement_matching (
            run_id, case_id, real_person_id, real_legacy_user_id, real_name,
            real_role, real_domains_json, real_topic, real_date,
            real_statement, matched, match_score, match_level, scores_json,
            simulated_kind, simulated_id, simulated_agent_id,
            simulated_user_name, simulated_name, simulated_role,
            simulated_created_at, simulated_time_bin, simulated_topic,
            simulated_content, top_candidates_json, reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()


def _config_to_dict(config: TemporalStatementMatchingConfig) -> dict[str, Any]:
    return {
        "reference_records_path": config.reference_records_path,
        "topic_filter": config.topic_filter,
        "target_kol_ids": config.target_kol_ids,
        "include_comments": config.include_comments,
        "include_reposts": config.include_reposts,
        "include_news_posts": config.include_news_posts,
        "min_match_score": config.min_match_score,
        "max_real_statements": config.max_real_statements,
        "max_candidates_per_statement": config.max_candidates_per_statement,
        "top_k_candidates": config.top_k_candidates,
        "time_score_mode": config.time_score_mode,
        "time_decay_lambda": config.time_decay_lambda,
        "weights": config.weights,
    }


def _decode_row(row: dict[str, Any]) -> dict[str, Any]:
    simulated = {
        "kind": row.get("simulated_kind"),
        "id": row.get("simulated_id"),
        "agent_id": row.get("simulated_agent_id"),
        "user_name": row.get("simulated_user_name"),
        "name": row.get("simulated_name"),
        "role": row.get("simulated_role"),
        "created_at": row.get("simulated_created_at"),
        "time_bin": row.get("simulated_time_bin"),
        "assigned_topic": row.get("simulated_topic"),
        "content": row.get("simulated_content"),
    }
    return {
        "case_id": row.get("case_id"),
        "real_person_id": row.get("real_person_id"),
        "real_legacy_user_id": row.get("real_legacy_user_id"),
        "real_name": row.get("real_name"),
        "real_role": row.get("real_role"),
        "real_domains": loads_json(row.get("real_domains_json"), []),
        "real_topic": row.get("real_topic"),
        "real_date": row.get("real_date"),
        "real_statement": row.get("real_statement"),
        "matched": bool(row.get("matched")),
        "match_score": row.get("match_score"),
        "match_level": row.get("match_level"),
        "scores": loads_json(row.get("scores_json"), {}),
        "simulated_statement": simulated,
        "top_candidates": loads_json(row.get("top_candidates_json"), []),
        "reason": row.get("reason"),
    }


def _median(values: list[float]) -> float | None:
    numeric = sorted(values)
    if not numeric:
        return None
    middle = len(numeric) // 2
    if len(numeric) % 2:
        return round(numeric[middle], 3)
    return round((numeric[middle - 1] + numeric[middle]) / 2, 3)
