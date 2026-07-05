from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from typing import Any, TYPE_CHECKING
from uuid import uuid4

from oasis.scenario.evaluation_common import (
    EVALUATION_TYPE_TOPIC_HEAT_CURVE,
    average,
    best_topic_for_text,
    curve_shape_similarity,
    date_sort_key,
    date_to_bin,
    effective_time_bin,
    ensure_evaluation_tables,
    fetch_latest_run,
    fetch_simulated_expression_items,
    load_reference_records,
    loads_json,
    peak_error_bins,
    peak_similarity,
    record_matching_statements,
    save_evaluation_run,
    simulated_time_to_bin,
    sorted_bins,
    statement_matches_topic_filter,
    statement_topic,
    table_exists,
    topic_distribution_similarity,
    topic_tokens,
    content_tokens,
    volume_similarity,
)

if TYPE_CHECKING:
    from oasis.scenario.runner import ScenarioRunner


@dataclass
class TopicHeatCurveConfig:
    reference_records_path: str | None = None
    time_bin: str = "day"
    topic_filter: str | list[str] | None = None
    include_comments: bool = True
    include_reposts: bool = True
    include_news_posts: bool = True
    min_topic_confidence: float = 0.1
    max_topics: int | None = None
    max_examples_per_topic: int = 5


async def evaluate_topic_heat_curve(
    runner: "ScenarioRunner",
    config: TopicHeatCurveConfig | None = None,
    scenario_id: str | None = None,
) -> dict[str, Any]:
    config = config or TopicHeatCurveConfig()
    conn = sqlite3.connect(runner.config.database_path)
    conn.row_factory = sqlite3.Row
    ensure_evaluation_tables(conn)

    reference_items = _reference_statement_items(
        load_reference_records(config.reference_records_path),
        config.topic_filter,
    )
    topic_profiles = _build_topic_profiles(reference_items)
    if config.max_topics is not None:
        kept_topics = set(list(topic_profiles)[: max(0, config.max_topics)])
        topic_profiles = {
            topic: data for topic, data in topic_profiles.items()
            if topic in kept_topics
        }
        reference_items = [
            item for item in reference_items if item.get("topic") in kept_topics
        ]

    bin_name = effective_time_bin(
        config.time_bin,
        [item.get("date") for item in reference_items],
    )
    expression_items = fetch_simulated_expression_items(
        conn,
        include_comments=config.include_comments,
        include_reposts=config.include_reposts,
        include_news_posts=config.include_news_posts,
    )
    real_curves = _build_real_topic_curves(reference_items, bin_name)
    assignments = _assign_simulated_topics(
        expression_items,
        topic_profiles,
        config,
        runner,
        bin_name,
    )
    simulated_curves = _build_simulated_topic_curves(assignments)
    results, summary = _compare_topic_curves(
        topic_profiles=topic_profiles,
        real_curves=real_curves,
        simulated_curves=simulated_curves,
        assignments=assignments,
        config=config,
        effective_bin=bin_name,
    )

    output = {
        "run_id": uuid4().hex[:12],
        "scenario_id": scenario_id,
        "evaluation_type": EVALUATION_TYPE_TOPIC_HEAT_CURVE,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": _config_to_dict(config),
        "summary": summary,
        "results": results,
    }
    _save_evaluation(conn, output)
    conn.close()
    return output


def fetch_latest_topic_heat_curve(db_path: str) -> dict[str, Any] | None:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    run = fetch_latest_run(conn, EVALUATION_TYPE_TOPIC_HEAT_CURVE)
    if run is None or not table_exists(conn, "scenario_topic_heat_curve"):
        conn.close()
        return None
    rows = conn.execute(
        """
        SELECT *
        FROM scenario_topic_heat_curve
        WHERE run_id = ?
        ORDER BY topic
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


def _reference_statement_items(
    records: list[dict[str, Any]],
    topic_filter: str | list[str] | None,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for record in records:
        for statement in record_matching_statements(record):
            if not statement_matches_topic_filter(statement, topic_filter):
                continue
            content = str(statement.get("content") or "").strip()
            topic = statement_topic(statement)
            if not content or not topic:
                continue
            items.append({
                "person_id": record.get("person_id"),
                "legacy_user_id": record.get("legacy_user_id"),
                "topic": topic,
                "date": statement.get("date"),
                "content": content,
                "statement": statement,
                "record": record,
            })
    items.sort(key=lambda item: (item["topic"], date_sort_key(item.get("date"))))
    return items


def _build_topic_profiles(
    reference_items: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    profiles: dict[str, dict[str, Any]] = {}
    for item in reference_items:
        topic = str(item["topic"])
        profile = profiles.setdefault(
            topic,
            {
                "topic": topic,
                "keywords": set(topic_tokens(topic)),
                "reference_count": 0,
                "reference_examples": [],
            },
        )
        profile["reference_count"] += 1
        profile["keywords"].update(content_tokens(item.get("content")))
        if len(profile["reference_examples"]) < 5:
            profile["reference_examples"].append({
                "date": item.get("date"),
                "content": item.get("content"),
                "legacy_user_id": item.get("legacy_user_id"),
            })
    for profile in profiles.values():
        profile["keywords"] = sorted(profile["keywords"])
    return profiles


def _build_real_topic_curves(
    reference_items: list[dict[str, Any]],
    time_bin: str,
) -> dict[str, dict[str, int]]:
    curves: dict[str, dict[str, int]] = {}
    for item in reference_items:
        topic = str(item["topic"])
        bin_key = date_to_bin(item.get("date"), time_bin)
        topic_curve = curves.setdefault(topic, {})
        topic_curve[bin_key] = topic_curve.get(bin_key, 0) + 1
    return curves


def _assign_simulated_topics(
    expression_items: list[dict[str, Any]],
    topic_profiles: dict[str, dict[str, Any]],
    config: TopicHeatCurveConfig,
    runner: "ScenarioRunner",
    time_bin: str,
) -> list[dict[str, Any]]:
    assignments: list[dict[str, Any]] = []
    for item in expression_items:
        topic, confidence, matched_keywords = best_topic_for_text(
            item.get("text") or "",
            topic_profiles,
        )
        if not topic or confidence < config.min_topic_confidence:
            continue
        assignments.append({
            **item,
            "topic": topic,
            "topic_confidence": confidence,
            "matched_keywords": matched_keywords,
            "bin": simulated_time_to_bin(
                item.get("created_at"),
                time_bin=time_bin,
                runner=runner,
            ),
        })
    return assignments


def _build_simulated_topic_curves(
    assignments: list[dict[str, Any]],
) -> dict[str, dict[str, int]]:
    curves: dict[str, dict[str, int]] = {}
    for assignment in assignments:
        topic = str(assignment["topic"])
        bin_key = str(assignment["bin"])
        topic_curve = curves.setdefault(topic, {})
        topic_curve[bin_key] = topic_curve.get(bin_key, 0) + 1
    return curves


def _compare_topic_curves(
    topic_profiles: dict[str, dict[str, Any]],
    real_curves: dict[str, dict[str, int]],
    simulated_curves: dict[str, dict[str, int]],
    assignments: list[dict[str, Any]],
    config: TopicHeatCurveConfig,
    effective_bin: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    results: list[dict[str, Any]] = []
    assignments_by_topic: dict[str, list[dict[str, Any]]] = {}
    for assignment in assignments:
        assignments_by_topic.setdefault(str(assignment["topic"]), []).append(assignment)

    for topic in topic_profiles:
        real_curve = real_curves.get(topic, {})
        simulated_curve = simulated_curves.get(topic, {})
        bins = sorted_bins(set(real_curve) | set(simulated_curve))
        real_values = [int(real_curve.get(bin_key, 0)) for bin_key in bins]
        simulated_values = [int(simulated_curve.get(bin_key, 0)) for bin_key in bins]
        real_volume = sum(real_values)
        simulated_volume = sum(simulated_values)
        shape_score = curve_shape_similarity(real_values, simulated_values)
        peak_error = peak_error_bins(real_values, simulated_values)
        peak_score = peak_similarity(peak_error, len(bins))
        volume_score = volume_similarity(real_volume, simulated_volume)
        examples = [
            {
                "kind": item.get("kind"),
                "id": item.get("id"),
                "bin": item.get("bin"),
                "confidence": item.get("topic_confidence"),
                "matched_keywords": item.get("matched_keywords"),
                "text": str(item.get("text") or "")[:240],
            }
            for item in assignments_by_topic.get(topic, [])[: config.max_examples_per_topic]
        ]
        results.append({
            "topic": topic,
            "bins": bins,
            "real_curve": real_values,
            "simulated_curve": simulated_values,
            "real_volume": real_volume,
            "simulated_volume": simulated_volume,
            "shape_similarity": shape_score,
            "peak_time_similarity": peak_score,
            "peak_time_error_bins": peak_error,
            "volume_similarity": volume_score,
            "overall_score": average([shape_score, peak_score, volume_score]),
            "assigned_expression_count": len(assignments_by_topic.get(topic, [])),
            "reference_count": topic_profiles[topic].get("reference_count", 0),
            "reference_examples": topic_profiles[topic].get("reference_examples", []),
            "example_matches": examples,
        })

    overall_scores = [
        float(item["overall_score"]) for item in results
        if item.get("overall_score") is not None
    ]
    distribution_score = topic_distribution_similarity(
        {topic: sum(curve.values()) for topic, curve in real_curves.items()},
        {topic: sum(curve.values()) for topic, curve in simulated_curves.items()},
        list(topic_profiles),
    )
    avg_score = average(overall_scores)
    summary = {
        "topics": len(topic_profiles),
        "time_bin": config.time_bin,
        "effective_time_bin": effective_bin,
        "assigned_expressions": len(assignments),
        "real_statements": sum(sum(curve.values()) for curve in real_curves.values()),
        "simulated_expressions": sum(
            sum(curve.values()) for curve in simulated_curves.values()
        ),
        "average_score": avg_score,
        "median_score": _median(overall_scores),
        "topic_distribution_similarity": distribution_score,
        "overall_score": average([avg_score, distribution_score])
        if avg_score is not None
        else None,
    }
    return results, summary


def _save_evaluation(conn: sqlite3.Connection, evaluation: dict[str, Any]) -> None:
    save_evaluation_run(conn, evaluation)
    rows = []
    for item in evaluation["results"]:
        rows.append((
            evaluation["run_id"],
            item.get("topic"),
            json.dumps(item.get("bins", []), ensure_ascii=False),
            json.dumps(item.get("real_curve", []), ensure_ascii=False),
            json.dumps(item.get("simulated_curve", []), ensure_ascii=False),
            item.get("real_volume", 0),
            item.get("simulated_volume", 0),
            item.get("shape_similarity"),
            item.get("peak_time_similarity"),
            item.get("peak_time_error_bins"),
            item.get("volume_similarity"),
            item.get("overall_score"),
            item.get("assigned_expression_count", 0),
            item.get("reference_count", 0),
            json.dumps(item.get("reference_examples", []), ensure_ascii=False),
            json.dumps(item.get("example_matches", []), ensure_ascii=False),
        ))
    conn.executemany(
        """
        INSERT OR REPLACE INTO scenario_topic_heat_curve (
            run_id, topic, bins_json, real_curve_json, simulated_curve_json,
            real_volume, simulated_volume, shape_similarity,
            peak_time_similarity, peak_time_error_bins, volume_similarity,
            overall_score, assigned_expression_count, reference_count,
            reference_examples_json, example_matches_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()


def _config_to_dict(config: TopicHeatCurveConfig) -> dict[str, Any]:
    return {
        "reference_records_path": config.reference_records_path,
        "time_bin": config.time_bin,
        "topic_filter": config.topic_filter,
        "include_comments": config.include_comments,
        "include_reposts": config.include_reposts,
        "include_news_posts": config.include_news_posts,
        "min_topic_confidence": config.min_topic_confidence,
        "max_topics": config.max_topics,
        "max_examples_per_topic": config.max_examples_per_topic,
    }


def _decode_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "topic": row.get("topic"),
        "bins": loads_json(row.get("bins_json"), []),
        "real_curve": loads_json(row.get("real_curve_json"), []),
        "simulated_curve": loads_json(row.get("simulated_curve_json"), []),
        "real_volume": row.get("real_volume"),
        "simulated_volume": row.get("simulated_volume"),
        "shape_similarity": row.get("shape_similarity"),
        "peak_time_similarity": row.get("peak_time_similarity"),
        "peak_time_error_bins": row.get("peak_time_error_bins"),
        "volume_similarity": row.get("volume_similarity"),
        "overall_score": row.get("overall_score"),
        "assigned_expression_count": row.get("assigned_expression_count"),
        "reference_count": row.get("reference_count"),
        "reference_examples": loads_json(row.get("reference_examples_json"), []),
        "example_matches": loads_json(row.get("example_matches_json"), []),
    }


def _median(values: list[float]) -> float | None:
    numeric = sorted(values)
    if not numeric:
        return None
    middle = len(numeric) // 2
    if len(numeric) % 2:
        return round(numeric[middle], 3)
    return round((numeric[middle - 1] + numeric[middle]) / 2, 3)
