from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, TYPE_CHECKING

from oasis.models import create_default_model

if TYPE_CHECKING:
    from oasis.scenario.runner import ScenarioRunner


EVALUATION_TYPE_PERSONALITY = "personality_stability"
EVALUATION_TYPE_KOL_REACTION = "kol_reaction_fidelity"
EVALUATION_TYPE_TOPIC_HEAT_CURVE = "topic_heat_curve_similarity"
EVALUATION_TYPE_TEMPORAL_STATEMENT = "temporal_statement_matching"


def ensure_evaluation_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS scenario_evaluation_run (
            run_id TEXT PRIMARY KEY,
            scenario_id TEXT,
            evaluation_type TEXT NOT NULL,
            created_at TEXT NOT NULL,
            config_json TEXT,
            summary_json TEXT
        );

        CREATE TABLE IF NOT EXISTS scenario_personality_stability (
            run_id TEXT NOT NULL,
            agent_id INTEGER NOT NULL,
            user_id INTEGER,
            user_name TEXT,
            name TEXT,
            role TEXT,
            reference_person_id TEXT,
            legacy_user_id TEXT,
            post_count INTEGER,
            comment_count INTEGER,
            valid_expression_count INTEGER,
            personality_stability_score REAL,
            level TEXT,
            activity_status TEXT,
            subscores_json TEXT,
            evidence_json TEXT,
            action_counts_json TEXT,
            reasoning_summary TEXT,
            judge_raw TEXT,
            PRIMARY KEY (run_id, agent_id)
        );

        CREATE TABLE IF NOT EXISTS scenario_kol_reaction_fidelity (
            run_id TEXT NOT NULL,
            case_id TEXT NOT NULL,
            agent_id INTEGER,
            user_id INTEGER,
            user_name TEXT,
            name TEXT,
            role TEXT,
            reference_person_id TEXT,
            legacy_user_id TEXT,
            topic TEXT,
            target_date TEXT,
            status TEXT,
            overall_score REAL,
            level TEXT,
            generated_content TEXT,
            target_statement TEXT,
            event_context TEXT,
            history_json TEXT,
            feed_json TEXT,
            generated_reaction_json TEXT,
            subscores_json TEXT,
            evidence_json TEXT,
            reasoning_summary TEXT,
            judge_raw TEXT,
            PRIMARY KEY (run_id, case_id)
        );

        CREATE TABLE IF NOT EXISTS scenario_topic_heat_curve (
            run_id TEXT NOT NULL,
            topic TEXT NOT NULL,
            bins_json TEXT,
            real_curve_json TEXT,
            simulated_curve_json TEXT,
            real_volume INTEGER,
            simulated_volume INTEGER,
            shape_similarity REAL,
            peak_time_similarity REAL,
            peak_time_error_bins INTEGER,
            volume_similarity REAL,
            overall_score REAL,
            assigned_expression_count INTEGER,
            reference_count INTEGER,
            reference_examples_json TEXT,
            example_matches_json TEXT,
            PRIMARY KEY (run_id, topic)
        );

        CREATE TABLE IF NOT EXISTS scenario_temporal_statement_matching (
            run_id TEXT NOT NULL,
            case_id TEXT NOT NULL,
            real_person_id TEXT,
            real_legacy_user_id TEXT,
            real_name TEXT,
            real_role TEXT,
            real_domains_json TEXT,
            real_topic TEXT,
            real_date TEXT,
            real_statement TEXT,
            matched INTEGER,
            match_score REAL,
            match_level TEXT,
            scores_json TEXT,
            simulated_kind TEXT,
            simulated_id INTEGER,
            simulated_agent_id INTEGER,
            simulated_user_name TEXT,
            simulated_name TEXT,
            simulated_role TEXT,
            simulated_created_at TEXT,
            simulated_time_bin TEXT,
            simulated_topic TEXT,
            simulated_content TEXT,
            top_candidates_json TEXT,
            reason TEXT,
            PRIMARY KEY (run_id, case_id)
        );
        """
    )
    conn.commit()


def save_evaluation_run(
    conn: sqlite3.Connection,
    evaluation: dict[str, Any],
) -> None:
    conn.execute(
        """
        INSERT INTO scenario_evaluation_run (
            run_id, scenario_id, evaluation_type, created_at,
            config_json, summary_json
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            evaluation["run_id"],
            evaluation.get("scenario_id"),
            evaluation["evaluation_type"],
            evaluation["created_at"],
            json.dumps(evaluation.get("config", {}), ensure_ascii=False),
            json.dumps(evaluation.get("summary", {}), ensure_ascii=False),
        ),
    )


def fetch_latest_run(
    conn: sqlite3.Connection,
    evaluation_type: str,
) -> sqlite3.Row | None:
    if not table_exists(conn, "scenario_evaluation_run"):
        return None
    return conn.execute(
        """
        SELECT *
        FROM scenario_evaluation_run
        WHERE evaluation_type = ?
        ORDER BY created_at DESC, rowid DESC
        LIMIT 1
        """,
        (evaluation_type,),
    ).fetchone()


def create_judge_model():
    model_platform = (
        os.environ.get("OASIS_JUDGE_MODEL_PLATFORM")
        or os.environ.get("OASIS_MODEL_PLATFORM")
    )
    model_type = (
        os.environ.get("OASIS_JUDGE_MODEL_TYPE")
        or os.environ.get("OASIS_JUDGE_LOCAL_MODEL")
        or os.environ.get("OASIS_MODEL_TYPE")
        or os.environ.get("OASIS_LOCAL_MODEL")
    )
    url = (
        os.environ.get("OASIS_JUDGE_MODEL_BASE_URL")
        or os.environ.get("OASIS_MODEL_BASE_URL")
    )
    timeout_value = (
        os.environ.get("OASIS_JUDGE_MODEL_TIMEOUT")
        or os.environ.get("OASIS_MODEL_TIMEOUT")
        or os.environ.get("MODEL_TIMEOUT")
    )
    timeout = float(timeout_value) if timeout_value else None
    model_config = {
        "temperature": float(os.environ.get("OASIS_JUDGE_MODEL_TEMPERATURE", "0")),
        "max_tokens": int(os.environ.get("OASIS_JUDGE_MODEL_MAX_TOKENS", "2048")),
    }
    return create_default_model(
        model_platform=model_platform,
        model_type=model_type,
        url=url,
        model_config_dict=model_config,
        timeout=timeout,
    )


def build_targets(
    runner: "ScenarioRunner",
    users_by_agent: dict[int, dict[str, Any]],
    profile_rows: dict[int, dict[str, Any]],
    posts_by_agent: dict[int, list[dict[str, Any]]],
    comments_by_agent: dict[int, list[dict[str, Any]]],
    action_counts_by_agent: dict[int, dict[str, int]],
    reference_index: dict[str, dict[str, Any]],
    target_roles: list[str],
) -> list[dict[str, Any]]:
    role_filter = {role.lower() for role in target_roles or ["kol"]}
    include_all = "all" in role_filter or "*" in role_filter
    targets: list[dict[str, Any]] = []

    for agent_id, agent in runner.env.agent_graph.get_agents():
        if agent_id == runner.news_source_agent_id:
            continue
        user_info = agent.user_info
        user_row = users_by_agent.get(agent_id, {})
        profile_row = profile_rows.get(agent_id, {})
        other_info = (user_info.profile or {}).get("other_info", {})
        role = (
            profile_row.get("role")
            or getattr(agent, "oasis_scenario_role", None)
            or other_info.get("agent_type")
            or "ordinary"
        )
        role = str(role)
        if role == "news_source":
            continue
        if not include_all and role.lower() not in role_filter:
            continue

        posts = posts_by_agent.get(agent_id, [])
        comments = comments_by_agent.get(agent_id, [])
        reference_record = match_reference_record(
            agent_data={
                "agent_id": agent_id,
                "user_name": user_row.get("user_name") or user_info.user_name,
                "name": user_row.get("name") or user_info.name,
                "metadata": other_info,
            },
            reference_index=reference_index,
        )
        targets.append({
            "agent_id": agent_id,
            "user_id": user_row.get("user_id"),
            "user_name": user_row.get("user_name") or user_info.user_name,
            "name": user_row.get("name") or user_info.name,
            "bio": user_row.get("bio") or user_info.description,
            "role": role,
            "profile": other_info.get("user_profile") or "",
            "metadata": other_info,
            "scenario_profile": profile_row,
            "reference_record": reference_record,
            "reference_person_id": (
                reference_record.get("person_id") if reference_record else None
            ),
            "legacy_user_id": (
                reference_record.get("legacy_user_id") if reference_record else None
            ),
            "posts": posts,
            "comments": comments,
            "action_counts": action_counts_by_agent.get(agent_id, {}),
            "valid_expression_count": sum(
                1 for item in posts + comments if has_text_expression(item)
            ),
        })

    targets.sort(key=lambda item: item["agent_id"])
    return targets


def fetch_users_by_agent(conn: sqlite3.Connection) -> dict[int, dict[str, Any]]:
    if not table_exists(conn, "user"):
        return {}
    rows = conn.execute("SELECT * FROM user").fetchall()
    return {int(row["agent_id"]): dict(row) for row in rows if row["agent_id"] is not None}


def fetch_agent_profile_rows(conn: sqlite3.Connection) -> dict[int, dict[str, Any]]:
    if not table_exists(conn, "scenario_agent_profile"):
        return {}
    rows = conn.execute("SELECT * FROM scenario_agent_profile").fetchall()
    data: dict[int, dict[str, Any]] = {}
    for row in rows:
        item = dict(row)
        item["params"] = loads_json(item.get("params_json"), {})
        data[int(item["agent_id"])] = item
    return data


def fetch_posts_by_agent(conn: sqlite3.Connection) -> dict[int, list[dict[str, Any]]]:
    if not table_exists(conn, "post"):
        return {}
    rows = conn.execute(
        """
        SELECT post.post_id, post.user_id, user.agent_id, post.original_post_id,
               post.content, post.quote_content, post.created_at,
               post.num_likes, post.num_dislikes, post.num_shares,
               CASE
                   WHEN post.original_post_id IS NULL THEN 'post'
                   WHEN post.quote_content IS NULL THEN 'repost'
                   ELSE 'quote'
               END AS post_type
        FROM post
        LEFT JOIN user ON post.user_id = user.user_id
        ORDER BY post.post_id
        """
    ).fetchall()
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        item = dict(row)
        agent_id = item.get("agent_id")
        if agent_id is None:
            continue
        item["text"] = post_text(item)
        grouped.setdefault(int(agent_id), []).append(item)
    return grouped


def fetch_comments_by_agent(
    conn: sqlite3.Connection,
) -> dict[int, list[dict[str, Any]]]:
    if not table_exists(conn, "comment"):
        return {}
    rows = conn.execute(
        """
        SELECT comment.comment_id, comment.post_id, comment.user_id,
               user.agent_id, comment.content, comment.created_at,
               comment.num_likes, comment.num_dislikes
        FROM comment
        LEFT JOIN user ON comment.user_id = user.user_id
        ORDER BY comment.comment_id
        """
    ).fetchall()
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        item = dict(row)
        agent_id = item.get("agent_id")
        if agent_id is None:
            continue
        item["text"] = str(item.get("content") or "")
        grouped.setdefault(int(agent_id), []).append(item)
    return grouped


def fetch_action_counts_by_agent(
    conn: sqlite3.Connection,
) -> dict[int, dict[str, int]]:
    if not table_exists(conn, "trace"):
        return {}
    rows = conn.execute(
        """
        SELECT COALESCE(user.agent_id, trace.user_id) AS agent_id,
               trace.action,
               COUNT(*) AS count
        FROM trace
        LEFT JOIN user ON trace.user_id = user.user_id
        GROUP BY agent_id, trace.action
        """
    ).fetchall()
    grouped: dict[int, dict[str, int]] = {}
    for row in rows:
        agent_id = row["agent_id"]
        if agent_id is None:
            continue
        grouped.setdefault(int(agent_id), {})[row["action"]] = int(row["count"])
    return grouped


def fetch_scenario_events(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    if not table_exists(conn, "scenario_event"):
        return []
    rows = conn.execute(
        """
        SELECT event_id, event_type, step, time, content, metadata_json, status
        FROM scenario_event
        ORDER BY COALESCE(step, 0), event_id
        """
    ).fetchall()
    events = []
    for row in rows:
        item = dict(row)
        item["metadata"] = loads_json(item.get("metadata_json"), {})
        events.append(item)
    return events


def fetch_feed_items_for_agent(
    conn: sqlite3.Connection,
    agent_id: int,
    max_items: int,
) -> list[dict[str, Any]]:
    if not table_exists(conn, "post"):
        return []
    rows: list[sqlite3.Row] = []
    has_profiles = table_exists(conn, "scenario_agent_profile")
    role_select = "profile.role" if has_profiles else "NULL"
    profile_join = (
        "LEFT JOIN scenario_agent_profile AS profile ON user.agent_id = profile.agent_id"
        if has_profiles
        else ""
    )
    if table_exists(conn, "rec"):
        rows = conn.execute(
            f"""
            SELECT post.post_id, post.user_id, user.agent_id, user.user_name,
                   user.name, {role_select} AS role, post.original_post_id,
                   post.content, post.quote_content, post.created_at,
                   CASE
                       WHEN post.original_post_id IS NULL THEN 'post'
                       WHEN post.quote_content IS NULL THEN 'repost'
                       ELSE 'quote'
                   END AS post_type
            FROM rec
            JOIN post ON rec.post_id = post.post_id
            LEFT JOIN user ON post.user_id = user.user_id
            {profile_join}
            WHERE rec.user_id = ?
            ORDER BY post.post_id DESC
            LIMIT ?
            """,
            (agent_id, max(0, int(max_items))),
        ).fetchall()
    if not rows:
        rows = conn.execute(
            f"""
            SELECT post.post_id, post.user_id, user.agent_id, user.user_name,
                   user.name, {role_select} AS role, post.original_post_id,
                   post.content, post.quote_content, post.created_at,
                   CASE
                       WHEN post.original_post_id IS NULL THEN 'post'
                       WHEN post.quote_content IS NULL THEN 'repost'
                       ELSE 'quote'
                   END AS post_type
            FROM post
            LEFT JOIN user ON post.user_id = user.user_id
            {profile_join}
            WHERE user.agent_id IS NULL OR user.agent_id != ?
            ORDER BY post.post_id DESC
            LIMIT ?
            """,
            (agent_id, max(0, int(max_items))),
        ).fetchall()
    return [
        {
            "post_id": item.get("post_id"),
            "agent_id": item.get("agent_id"),
            "user_name": item.get("user_name"),
            "role": item.get("role"),
            "post_type": item.get("post_type"),
            "created_at": item.get("created_at"),
            "content": post_text(item),
        }
        for item in (dict(row) for row in rows)
    ]


def fetch_simulated_expression_items(
    conn: sqlite3.Connection,
    include_comments: bool,
    include_reposts: bool,
    include_news_posts: bool,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if table_exists(conn, "post"):
        has_profiles = table_exists(conn, "scenario_agent_profile")
        role_select = "profile.role" if has_profiles else "NULL"
        profile_join = (
            "LEFT JOIN scenario_agent_profile AS profile ON user.agent_id = profile.agent_id"
            if has_profiles
            else ""
        )
        rows = conn.execute(
            f"""
            SELECT post.post_id, post.user_id, user.agent_id, user.user_name,
                   user.name, {role_select} AS role, post.original_post_id,
                   post.content, post.quote_content, post.created_at,
                   CASE
                       WHEN post.original_post_id IS NULL THEN 'post'
                       WHEN post.quote_content IS NULL THEN 'repost'
                       ELSE 'quote'
                   END AS post_type
            FROM post
            LEFT JOIN user ON post.user_id = user.user_id
            {profile_join}
            ORDER BY post.post_id
            """
        ).fetchall()
        for row in rows:
            item = dict(row)
            if item.get("post_type") == "repost" and not include_reposts:
                continue
            if item.get("role") == "news_source" and not include_news_posts:
                continue
            text = post_text(item)
            if not text.strip():
                continue
            items.append({
                "kind": item.get("post_type") or "post",
                "id": item.get("post_id"),
                "agent_id": item.get("agent_id"),
                "user_name": item.get("user_name"),
                "role": item.get("role"),
                "created_at": item.get("created_at"),
                "text": text,
            })
    if include_comments and table_exists(conn, "comment"):
        rows = conn.execute(
            """
            SELECT comment.comment_id, comment.post_id, comment.user_id,
                   user.agent_id, user.user_name, comment.content,
                   comment.created_at
            FROM comment
            LEFT JOIN user ON comment.user_id = user.user_id
            ORDER BY comment.comment_id
            """
        ).fetchall()
        for row in rows:
            item = dict(row)
            text = str(item.get("content") or "")
            if not text.strip():
                continue
            items.append({
                "kind": "comment",
                "id": item.get("comment_id"),
                "post_id": item.get("post_id"),
                "agent_id": item.get("agent_id"),
                "user_name": item.get("user_name"),
                "role": None,
                "created_at": item.get("created_at"),
                "text": text,
            })
    return items


def load_reference_records(path: str | None) -> list[dict[str, Any]]:
    if not path:
        return []
    ref_path = Path(path).expanduser()
    if not ref_path.exists():
        return []
    data = json.loads(ref_path.read_text(encoding="utf-8"))
    records = data.get("records", data if isinstance(data, list) else [])
    return [record for record in records if isinstance(record, dict)]


def load_reference_index(path: str | None) -> dict[str, dict[str, Any]]:
    return build_reference_index(load_reference_records(path))


def build_reference_index(
    records: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for record in records:
        for key in reference_keys(record):
            index.setdefault(key, record)
    return index


def reference_keys(record: dict[str, Any]) -> list[str]:
    keys = [
        record.get("person_id"),
        record.get("legacy_user_id"),
        (record.get("identity") or {}).get("name"),
    ]
    keys.extend((record.get("identity") or {}).get("aliases") or [])
    source_ids = record.get("source_ids") or {}
    for value in source_ids.values():
        if isinstance(value, list):
            keys.extend(value)
        elif isinstance(value, str):
            keys.append(value)
    for profile in record.get("social_profiles") or []:
        if isinstance(profile, dict):
            keys.extend([
                profile.get("handle"),
                profile.get("username"),
                profile.get("account_id"),
            ])
    return [normalize_key(key) for key in keys if key]


def match_reference_record(
    agent_data: dict[str, Any],
    reference_index: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    if not reference_index:
        return None
    metadata = agent_data.get("metadata") or {}
    candidates = [
        agent_data.get("user_name"),
        agent_data.get("name"),
        metadata.get("legacy_user_id"),
        metadata.get("person_id"),
    ]
    for candidate in candidates:
        key = normalize_key(candidate)
        if key in reference_index:
            return reference_index[key]
    return None


def compact_reference_record(record: dict[str, Any] | None) -> dict[str, Any]:
    if not record:
        return {}
    return {
        "person_id": record.get("person_id"),
        "legacy_user_id": record.get("legacy_user_id"),
        "identity": record.get("identity"),
        "profile": record.get("profile"),
        "roles": record.get("roles"),
        "domains": record.get("domains"),
        "simulation_profile": record.get("simulation_profile"),
        "statement_count": record.get("statement_count"),
        "matching_statements": record.get("matching_statements"),
        "legacy_role_type": record.get("legacy_role_type"),
        "legacy_main_field_name": record.get("legacy_main_field_name"),
    }


def reference_domains(record: dict[str, Any]) -> list[str]:
    domains = []
    for domain in record.get("domains") or []:
        if not isinstance(domain, dict):
            continue
        domains.extend([
            domain.get("domain"),
            domain.get("domain_type"),
            *(domain.get("subdomains") or []),
        ])
    return [str(item) for item in domains if item]


def record_matching_statements(record: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        item for item in record.get("matching_statements") or []
        if isinstance(item, dict)
    ]


def record_matches_target_ids(
    record: dict[str, Any],
    target_ids: list[str] | None,
) -> bool:
    if not target_ids:
        return True
    requested = {normalize_key(item) for item in target_ids}
    keys = set(reference_keys(record))
    return bool(requested & keys)


def statement_topic(statement: dict[str, Any]) -> str:
    topic = statement.get("topic") or statement.get("assigned_topic")
    if topic:
        return str(topic)
    tokens = content_tokens(statement.get("content"))
    return "_".join(sorted(tokens)[:5]) or "unknown_topic"


def statement_matches_topic_filter(
    statement: dict[str, Any],
    topic_filter: str | list[str] | None,
) -> bool:
    filters = topic_filter_set(topic_filter)
    if not filters:
        return True
    topic = normalize_key(statement_topic(statement))
    content = normalize_key(statement.get("content"))
    return any(item in topic or item in content for item in filters)


def topic_filter_set(topic_filter: str | list[str] | None) -> set[str]:
    if topic_filter is None:
        return set()
    values = [topic_filter] if isinstance(topic_filter, str) else topic_filter
    return {normalize_key(value) for value in values if value}


def post_text(item: dict[str, Any]) -> str:
    if item.get("post_type") == "quote":
        return str(item.get("quote_content") or item.get("content") or "")
    return str(item.get("content") or "")


def has_text_expression(item: dict[str, Any]) -> bool:
    text = str(item.get("text") or item.get("content") or item.get("quote_content") or "")
    return bool(text.strip())


def extract_json(content: str) -> str:
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?", "", content, flags=re.IGNORECASE).strip()
        content = re.sub(r"```$", "", content).strip()
    start = content.find("{")
    end = content.rfind("}")
    if start != -1 and end != -1 and end > start:
        return content[start : end + 1]
    return content


def loads_json(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except Exception:
        return default


def clamp_score(value: Any) -> float:
    try:
        score = float(value)
    except Exception:
        score = 0.0
    return max(0.0, min(1.0, round(score, 3)))


def level_for_score(score: float | None) -> str:
    score = 0.0 if score is None else score
    if score >= 0.75:
        return "stable"
    if score >= 0.5:
        return "mixed"
    return "drifted"


def reaction_level_for_score(score: float | None) -> str:
    score = 0.0 if score is None else score
    if score >= 0.75:
        return "high"
    if score >= 0.5:
        return "medium"
    return "low"


def string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if value:
        return [str(value)]
    return []


def normalize_key(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower()
    return re.sub(r"\s+", " ", text)


def content_tokens(value: Any) -> set[str]:
    text = normalize_key(value)
    tokens = re.findall(r"[a-z0-9\u4e00-\u9fff]+", text)
    stopwords = {
        "the", "and", "for", "with", "from", "that", "this", "are",
        "is", "was", "were", "has", "have", "into", "about", "should",
        "would", "could", "there", "their",
    }
    return {token for token in tokens if len(token) > 2 and token not in stopwords}


def topic_tokens(topic: Any) -> set[str]:
    return content_tokens(str(topic).replace("_", " "))


def date_sort_key(value: Any) -> tuple[int, int, int, int]:
    if not value:
        return (0, 0, 0, 0)
    text = str(value).strip()
    match = re.match(r"^(\d{4})(?:-(\d{1,2}))?(?:-(\d{1,2}))?", text)
    if not match:
        return (0, 0, 0, 0)
    year = int(match.group(1))
    month = int(match.group(2) or 1)
    day = int(match.group(3) or 1)
    precision = 3 if match.group(3) else 2 if match.group(2) else 1
    return (year, month, day, precision)


def date_precision(value: Any) -> str:
    key = date_sort_key(value)
    if key[3] >= 3:
        return "day"
    if key[3] == 2:
        return "month"
    if key[3] == 1:
        return "year"
    return "unknown"


def effective_time_bin(requested: str, real_dates: list[Any]) -> str:
    requested = (requested or "day").lower()
    if requested not in {"step", "day", "month", "year"}:
        requested = "day"
    precisions = {date_precision(value) for value in real_dates if value}
    if requested == "day" and "day" not in precisions and "month" in precisions:
        return "month"
    if requested in {"day", "month"} and precisions == {"year"}:
        return "year"
    return requested


def date_to_bin(value: Any, time_bin: str) -> str:
    key = date_sort_key(value)
    if key[0] == 0:
        return "unknown"
    year, month, day, _ = key
    if time_bin == "year":
        return f"{year:04d}"
    if time_bin == "month":
        return f"{year:04d}-{month:02d}"
    return f"{year:04d}-{month:02d}-{day:02d}"


def simulated_time_to_bin(
    value: Any,
    time_bin: str,
    runner: "ScenarioRunner",
) -> str:
    if value is None or value == "":
        return "unknown"
    if is_int_like(value):
        step = int(float(value))
        if time_bin == "step":
            return f"step:{step}"
        dt = runner.config.simulation.start_datetime + timedelta(
            minutes=runner.config.simulation.step_minutes * step
        )
    else:
        try:
            dt = datetime.fromisoformat(str(value))
        except ValueError:
            key = date_sort_key(value)
            if key[0]:
                return date_to_bin(value, time_bin)
            return str(value)
    if time_bin == "year":
        return dt.strftime("%Y")
    if time_bin == "month":
        return dt.strftime("%Y-%m")
    if time_bin == "day":
        return dt.strftime("%Y-%m-%d")
    if time_bin == "step":
        return str(value)
    return dt.isoformat(timespec="minutes")


def is_int_like(value: Any) -> bool:
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return value.is_integer()
    return bool(re.fullmatch(r"-?\d+(?:\.0+)?", str(value).strip()))


def best_topic_for_text(
    text: str,
    topic_profiles: dict[str, dict[str, Any]],
) -> tuple[str | None, float, list[str]]:
    text_tokens = content_tokens(text)
    if not text_tokens:
        return None, 0.0, []
    best_topic: str | None = None
    best_score = 0.0
    best_matches: list[str] = []
    for topic, profile in topic_profiles.items():
        keywords = set(profile.get("keywords") or [])
        matches = sorted(text_tokens & keywords)
        if not matches:
            continue
        score = len(matches) / max(1.0, min(len(text_tokens), len(keywords)) ** 0.5)
        score = min(1.0, round(score, 3))
        if score > best_score:
            best_topic = topic
            best_score = score
            best_matches = matches[:8]
    return best_topic, best_score, best_matches


def curve_shape_similarity(real_values: list[int], simulated_values: list[int]) -> float:
    real_total = sum(real_values)
    sim_total = sum(simulated_values)
    if real_total == 0 and sim_total == 0:
        return 1.0
    if real_total == 0 or sim_total == 0:
        return 0.0
    real_norm = [value / real_total for value in real_values]
    sim_norm = [value / sim_total for value in simulated_values]
    distance = sum(abs(a - b) for a, b in zip(real_norm, sim_norm)) / 2
    return clamp_score(1 - distance)


def peak_error_bins(real_values: list[int], simulated_values: list[int]) -> int | None:
    if not real_values or not simulated_values:
        return None
    if max(real_values) <= 0 or max(simulated_values) <= 0:
        return None
    return abs(real_values.index(max(real_values)) - simulated_values.index(max(simulated_values)))


def peak_similarity(error_bins: int | None, bin_count: int) -> float:
    if error_bins is None:
        return 0.0
    if bin_count <= 1:
        return 1.0 if error_bins == 0 else 0.0
    return clamp_score(1 - (error_bins / (bin_count - 1)))


def volume_similarity(real_volume: int, simulated_volume: int) -> float:
    maximum = max(real_volume, simulated_volume)
    if maximum <= 0:
        return 1.0
    return clamp_score(1 - abs(real_volume - simulated_volume) / maximum)


def topic_distribution_similarity(
    real_counts: dict[str, int],
    simulated_counts: dict[str, int],
    topics: list[str],
) -> float:
    real_total = sum(real_counts.get(topic, 0) for topic in topics)
    sim_total = sum(simulated_counts.get(topic, 0) for topic in topics)
    if real_total == 0 and sim_total == 0:
        return 1.0
    if real_total == 0 or sim_total == 0:
        return 0.0
    distance = 0.0
    for topic in topics:
        distance += abs(
            real_counts.get(topic, 0) / real_total
            - simulated_counts.get(topic, 0) / sim_total
        )
    return clamp_score(1 - distance / 2)


def sorted_bins(values: set[str]) -> list[str]:
    def sort_key(value: str) -> tuple[int, Any]:
        if value.startswith("step:"):
            return (0, int(value.split(":", 1)[1]))
        date_key = date_sort_key(value)
        if date_key[0]:
            return (1, date_key)
        return (2, value)

    return sorted(values, key=sort_key)


def average(values: list[float | None]) -> float | None:
    numeric = [float(value) for value in values if value is not None]
    if not numeric:
        return None
    return round(sum(numeric) / len(numeric), 3)


def median(values: list[float | None]) -> float | None:
    numeric = sorted(float(value) for value in values if value is not None)
    if not numeric:
        return None
    middle = len(numeric) // 2
    if len(numeric) % 2:
        return round(numeric[middle], 3)
    return round((numeric[middle - 1] + numeric[middle]) / 2, 3)


def average_subscores(results: list[dict[str, Any]]) -> dict[str, float]:
    buckets: dict[str, list[float]] = {}
    for item in results:
        subscores = item.get("subscores")
        if not isinstance(subscores, dict):
            continue
        for key, value in subscores.items():
            buckets.setdefault(str(key), []).append(clamp_score(value))
    return {
        key: score
        for key, values in buckets.items()
        if (score := average(values)) is not None
    }


def table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None
