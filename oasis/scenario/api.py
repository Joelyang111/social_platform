from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from camel.models import ModelFactory
from camel.types import ModelPlatformType, ModelType
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from oasis.scenario.config import ScenarioConfig, event_from_dict
from oasis.scenario.evaluation import (
    KOLReactionFidelityConfig,
    PersonalityStabilityConfig,
    TemporalStatementMatchingConfig,
    TopicHeatCurveConfig,
    evaluate_kol_reaction_fidelity,
    evaluate_personality_stability,
    evaluate_temporal_statement_matching,
    evaluate_topic_heat_curve,
    fetch_latest_kol_reaction_fidelity,
    fetch_latest_personality_stability,
    fetch_latest_temporal_statement_matching,
    fetch_latest_topic_heat_curve,
)
from oasis.scenario.runner import ScenarioRunner


app = FastAPI(title="OASIS Scenario API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CreateScenarioRequest(BaseModel):
    config: dict[str, Any] = Field(default_factory=dict)
    stub_model: bool = False
    reset_database: bool = True


class AddEventRequest(BaseModel):
    event: dict[str, Any]


class PersonalityStabilityRequest(BaseModel):
    target_roles: list[str] = Field(default_factory=lambda: ["kol"])
    min_posts: int = 1
    max_posts_per_agent: int = 10
    max_comments_per_agent: int = 10
    reference_records_path: str | None = None
    judge_stub: bool = False
    judge_concurrency: int = 1
    max_agents: int | None = None


class KOLReactionFidelityRequest(BaseModel):
    reference_records_path: str | None = None
    target_roles: list[str] = Field(default_factory=lambda: ["kol"])
    target_kol_ids: list[str] | None = None
    topic_filter: str | list[str] | None = None
    event_context: str | None = None
    event_context_by_topic: dict[str, str] = Field(default_factory=dict)
    max_cases: int = 20
    max_history_statements: int = 10
    max_feed_items: int = 30
    generator_stub: bool = False
    judge_stub: bool = False
    generator_concurrency: int = 1
    judge_concurrency: int = 1


class TopicHeatCurveRequest(BaseModel):
    reference_records_path: str | None = None
    time_bin: str = "day"
    topic_filter: str | list[str] | None = None
    include_comments: bool = True
    include_reposts: bool = True
    include_news_posts: bool = True
    min_topic_confidence: float = 0.1
    max_topics: int | None = None
    max_examples_per_topic: int = 5


class TemporalStatementMatchingRequest(BaseModel):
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
    weights: dict[str, float] = Field(default_factory=lambda: {
        "time": 0.25,
        "actor": 0.20,
        "topic": 0.20,
        "content": 0.25,
        "stance": 0.10,
    })


@dataclass
class ScenarioRuntime:
    runner: ScenarioRunner
    task: asyncio.Task | None = None
    error: str | None = None
    results: list[dict[str, Any]] = field(default_factory=list)


_runtimes: dict[str, ScenarioRuntime] = {}


@app.post("/api/scenarios")
async def create_scenario(request: CreateScenarioRequest) -> dict[str, Any]:
    config = ScenarioConfig.from_dict(request.config) if request.config else ScenarioConfig()
    model = _make_model(request.stub_model)
    runner = await ScenarioRunner.from_config(
        config,
        model=model,
        reset_database=request.reset_database,
    )
    scenario_id = uuid4().hex[:12]
    _runtimes[scenario_id] = ScenarioRuntime(runner=runner)
    return {
        "scenario_id": scenario_id,
        "config": config.to_dict(),
    }


@app.post("/api/scenarios/{scenario_id}/start")
async def start_scenario(scenario_id: str) -> dict[str, Any]:
    runtime = _get_runtime(scenario_id)
    if runtime.task and not runtime.task.done():
        if runtime.runner.paused:
            runtime.runner.resume()
        return {"status": "running"}
    runtime.runner.resume()
    runtime.task = asyncio.create_task(_run_to_completion(runtime))
    return {"status": "running"}


@app.post("/api/scenarios/{scenario_id}/step")
async def step_scenario(scenario_id: str) -> dict[str, Any]:
    runtime = _get_runtime(scenario_id)
    if runtime.task and not runtime.task.done():
        raise HTTPException(status_code=409, detail="Scenario is running.")
    result = await runtime.runner.run_step()
    runtime.results.append(result.to_dict())
    return result.to_dict()


@app.post("/api/scenarios/{scenario_id}/pause")
async def pause_scenario(scenario_id: str) -> dict[str, Any]:
    runtime = _get_runtime(scenario_id)
    runtime.runner.pause()
    return {"status": "paused"}


@app.post("/api/scenarios/{scenario_id}/resume")
async def resume_scenario(scenario_id: str) -> dict[str, Any]:
    runtime = _get_runtime(scenario_id)
    runtime.runner.resume()
    return {"status": "ready"}


@app.post("/api/scenarios/{scenario_id}/close")
async def close_scenario(scenario_id: str) -> dict[str, Any]:
    runtime = _get_runtime(scenario_id)
    await runtime.runner.close()
    return {"status": "closed"}


@app.post("/api/scenarios/{scenario_id}/events")
async def add_event(scenario_id: str, request: AddEventRequest) -> dict[str, Any]:
    runtime = _get_runtime(scenario_id)
    event = runtime.runner.add_event(event_from_dict(request.event), source="runtime")
    return event.to_dict()


@app.get("/api/scenarios/{scenario_id}/status")
async def get_status(scenario_id: str) -> dict[str, Any]:
    runtime = _get_runtime(scenario_id)
    task_state = "idle"
    if runtime.runner.paused:
        task_state = "paused"
    elif runtime.task and not runtime.task.done():
        task_state = "running"
    elif runtime.error:
        task_state = "failed"
    elif runtime.runner.current_step >= runtime.runner.config.simulation.total_steps:
        task_state = "complete"
    return {
        "scenario_id": scenario_id,
        "state": task_state,
        "current_step": runtime.runner.current_step,
        "total_steps": runtime.runner.config.simulation.total_steps,
        "paused": runtime.runner.paused,
        "closed": runtime.runner.is_closed,
        "error": runtime.error,
        "database_path": runtime.runner.config.database_path,
    }


@app.get("/api/scenarios/{scenario_id}/metrics")
async def get_metrics(scenario_id: str) -> dict[str, Any]:
    runtime = _get_runtime(scenario_id)
    rows = _fetch_table(runtime.runner.config.database_path, "step_metrics")
    return {"metrics": rows}


@app.get("/api/scenarios/{scenario_id}/profiles")
async def get_profiles(scenario_id: str) -> dict[str, Any]:
    runtime = _get_runtime(scenario_id)
    users_by_agent = _fetch_users_by_agent(runtime.runner.config.database_path)
    profile_rows = _fetch_agent_profile_rows(runtime.runner.config.database_path)

    profiles = []
    for agent_id, agent in runtime.runner.env.agent_graph.get_agents():
        user_info = agent.user_info
        user_row = users_by_agent.get(agent_id, {})
        profile_row = profile_rows.get(agent_id, {})
        other_info = (user_info.profile or {}).get("other_info", {})
        role = profile_row.get("role") or _infer_agent_role(runtime, agent_id, agent)
        profiles.append({
            "agent_id": agent_id,
            "user_id": user_row.get("user_id"),
            "user_name": user_row.get("user_name") or user_info.user_name,
            "name": user_row.get("name") or user_info.name,
            "bio": user_row.get("bio") or user_info.description,
            "role": role,
            "followers_count": (
                profile_row.get("followers_count")
                or user_row.get("num_followers")
                or other_info.get("followers_count")
                or 0
            ),
            "active_multiplier": profile_row.get(
                "active_multiplier",
                getattr(agent, "oasis_scenario_active_multiplier", None),
            ),
            "exposure_multiplier": profile_row.get(
                "exposure_multiplier",
                getattr(agent, "oasis_scenario_exposure_multiplier", None),
            ),
            "post_tendency": profile_row.get(
                "post_tendency",
                getattr(agent, "oasis_scenario_post_tendency", None),
            ),
            "profile": other_info.get("user_profile") or "",
            "metadata": other_info,
        })
    profiles.sort(key=lambda item: (item["role"] != "kol", item["agent_id"]))
    return {"profiles": profiles}


@app.get("/api/scenarios/{scenario_id}/events/todo")
async def get_todo_events(scenario_id: str) -> dict[str, Any]:
    runtime = _get_runtime(scenario_id)
    current_step = runtime.runner.current_step
    executed = set(getattr(runtime.runner.event_queue, "_executed", set()))
    events = []
    for event in runtime.runner.event_queue.events:
        event_data = event.to_dict()
        status = "executed" if event.event_id in executed else "pending"
        if status == "pending" and (event.step is None or event.step >= current_step):
            events.append({
                **event_data,
                "status": status,
                "steps_until": (
                    None if event.step is None else max(0, event.step - current_step)
                ),
            })
    events.sort(key=lambda item: (item.get("step") or 0, item["event_id"]))
    return {"events": events}


@app.get("/api/scenarios/{scenario_id}/posts")
async def get_posts(scenario_id: str, limit: int = 50) -> dict[str, Any]:
    runtime = _get_runtime(scenario_id)
    conn = sqlite3.connect(runtime.runner.config.database_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    has_profiles = _table_exists(cur, "scenario_agent_profile")
    role_select = "profile.role" if has_profiles else "NULL"
    profile_join = (
        "LEFT JOIN scenario_agent_profile AS profile "
        "ON user.agent_id = profile.agent_id"
        if has_profiles
        else ""
    )
    cur.execute(
        f"""
        SELECT post.post_id, post.user_id, user.agent_id, user.user_name,
               user.name, {role_select} AS role, post.original_post_id,
               original.user_id AS original_user_id,
               original_user.user_name AS original_user_name,
               post.content, post.quote_content, post.created_at,
               post.num_likes, post.num_dislikes, post.num_shares,
               post.num_reports,
               CASE
                   WHEN post.original_post_id IS NULL THEN 'post'
                   WHEN post.quote_content IS NULL THEN 'repost'
                   ELSE 'quote'
               END AS post_type,
               (
                   SELECT COUNT(*)
                   FROM comment
                   WHERE comment.post_id = post.post_id
               ) AS comment_count
        FROM post
        LEFT JOIN user ON post.user_id = user.user_id
        {profile_join}
        LEFT JOIN post AS original ON post.original_post_id = original.post_id
        LEFT JOIN user AS original_user ON original.user_id = original_user.user_id
        ORDER BY post.post_id DESC
        LIMIT ?
        """,
        (limit,),
    )
    rows = [dict(row) for row in cur.fetchall()]
    conn.close()
    return {"posts": rows}


@app.post("/api/scenarios/{scenario_id}/evaluations/personality-stability")
async def run_personality_stability_evaluation(
    scenario_id: str,
    request: PersonalityStabilityRequest,
) -> dict[str, Any]:
    runtime = _get_runtime(scenario_id)
    _ensure_evaluation_allowed(runtime)
    config = PersonalityStabilityConfig(
        target_roles=request.target_roles,
        min_posts=request.min_posts,
        max_posts_per_agent=request.max_posts_per_agent,
        max_comments_per_agent=request.max_comments_per_agent,
        reference_records_path=request.reference_records_path,
        judge_stub=request.judge_stub,
        judge_concurrency=request.judge_concurrency,
        max_agents=request.max_agents,
    )
    return await evaluate_personality_stability(
        runtime.runner,
        config=config,
        scenario_id=scenario_id,
    )


@app.get("/api/scenarios/{scenario_id}/evaluations/personality-stability/latest")
async def get_latest_personality_stability_evaluation(
    scenario_id: str,
) -> dict[str, Any]:
    runtime = _get_runtime(scenario_id)
    result = fetch_latest_personality_stability(runtime.runner.config.database_path)
    return {"evaluation": result}


@app.post("/api/scenarios/{scenario_id}/evaluations/kol-reaction-fidelity")
async def run_kol_reaction_fidelity_evaluation(
    scenario_id: str,
    request: KOLReactionFidelityRequest,
) -> dict[str, Any]:
    runtime = _get_runtime(scenario_id)
    _ensure_evaluation_allowed(runtime)
    config = KOLReactionFidelityConfig(
        reference_records_path=request.reference_records_path,
        target_roles=request.target_roles,
        target_kol_ids=request.target_kol_ids,
        topic_filter=request.topic_filter,
        event_context=request.event_context,
        event_context_by_topic=request.event_context_by_topic,
        max_cases=request.max_cases,
        max_history_statements=request.max_history_statements,
        max_feed_items=request.max_feed_items,
        generator_stub=request.generator_stub,
        judge_stub=request.judge_stub,
        generator_concurrency=request.generator_concurrency,
        judge_concurrency=request.judge_concurrency,
    )
    return await evaluate_kol_reaction_fidelity(
        runtime.runner,
        config=config,
        scenario_id=scenario_id,
    )


@app.get("/api/scenarios/{scenario_id}/evaluations/kol-reaction-fidelity/latest")
async def get_latest_kol_reaction_fidelity_evaluation(
    scenario_id: str,
) -> dict[str, Any]:
    runtime = _get_runtime(scenario_id)
    result = fetch_latest_kol_reaction_fidelity(runtime.runner.config.database_path)
    return {"evaluation": result}


@app.post("/api/scenarios/{scenario_id}/evaluations/topic-heat-curve")
async def run_topic_heat_curve_evaluation(
    scenario_id: str,
    request: TopicHeatCurveRequest,
) -> dict[str, Any]:
    runtime = _get_runtime(scenario_id)
    _ensure_evaluation_allowed(runtime)
    config = TopicHeatCurveConfig(
        reference_records_path=request.reference_records_path,
        time_bin=request.time_bin,
        topic_filter=request.topic_filter,
        include_comments=request.include_comments,
        include_reposts=request.include_reposts,
        include_news_posts=request.include_news_posts,
        min_topic_confidence=request.min_topic_confidence,
        max_topics=request.max_topics,
        max_examples_per_topic=request.max_examples_per_topic,
    )
    return await evaluate_topic_heat_curve(
        runtime.runner,
        config=config,
        scenario_id=scenario_id,
    )


@app.get("/api/scenarios/{scenario_id}/evaluations/topic-heat-curve/latest")
async def get_latest_topic_heat_curve_evaluation(
    scenario_id: str,
) -> dict[str, Any]:
    runtime = _get_runtime(scenario_id)
    result = fetch_latest_topic_heat_curve(runtime.runner.config.database_path)
    return {"evaluation": result}


@app.post("/api/scenarios/{scenario_id}/evaluations/temporal-statement-matching")
async def run_temporal_statement_matching_evaluation(
    scenario_id: str,
    request: TemporalStatementMatchingRequest,
) -> dict[str, Any]:
    runtime = _get_runtime(scenario_id)
    _ensure_evaluation_allowed(runtime)
    config = TemporalStatementMatchingConfig(
        reference_records_path=request.reference_records_path,
        topic_filter=request.topic_filter,
        target_kol_ids=request.target_kol_ids,
        include_comments=request.include_comments,
        include_reposts=request.include_reposts,
        include_news_posts=request.include_news_posts,
        min_match_score=request.min_match_score,
        max_real_statements=request.max_real_statements,
        max_candidates_per_statement=request.max_candidates_per_statement,
        top_k_candidates=request.top_k_candidates,
        time_score_mode=request.time_score_mode,
        time_decay_lambda=request.time_decay_lambda,
        weights=request.weights,
    )
    return await evaluate_temporal_statement_matching(
        runtime.runner,
        config=config,
        scenario_id=scenario_id,
    )


@app.get("/api/scenarios/{scenario_id}/evaluations/temporal-statement-matching/latest")
async def get_latest_temporal_statement_matching_evaluation(
    scenario_id: str,
) -> dict[str, Any]:
    runtime = _get_runtime(scenario_id)
    result = fetch_latest_temporal_statement_matching(
        runtime.runner.config.database_path
    )
    return {"evaluation": result}


async def _run_to_completion(runtime: ScenarioRuntime) -> None:
    try:
        total_steps = runtime.runner.config.simulation.total_steps
        while runtime.runner.current_step < total_steps:
            if runtime.runner.paused:
                await asyncio.sleep(0.2)
                continue
            result = await runtime.runner.run_step()
            runtime.results.append(result.to_dict())
    except Exception as exc:
        runtime.error = str(exc)


def _get_runtime(scenario_id: str) -> ScenarioRuntime:
    runtime = _runtimes.get(scenario_id)
    if runtime is None:
        raise HTTPException(status_code=404, detail="Scenario not found.")
    return runtime


def _ensure_evaluation_allowed(runtime: ScenarioRuntime) -> None:
    if (
        runtime.task
        and not runtime.task.done()
        and not runtime.runner.paused
    ):
        raise HTTPException(
            status_code=409,
            detail="Pause or finish the scenario before running evaluation.",
        )


def _make_model(stub_model: bool):
    if not stub_model:
        return None
    return ModelFactory.create(
        model_platform=ModelPlatformType.DEFAULT,
        model_type=ModelType.STUB,
    )


def _fetch_table(db_path: str, table_name: str) -> list[dict[str, Any]]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute(f"SELECT * FROM {table_name} ORDER BY rowid")
    rows = [dict(row) for row in cur.fetchall()]
    conn.close()
    return rows


def _fetch_users_by_agent(db_path: str) -> dict[int, dict[str, Any]]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    if not _table_exists(cur, "user"):
        conn.close()
        return {}
    cur.execute("SELECT * FROM user")
    rows = {int(row["agent_id"]): dict(row) for row in cur.fetchall()}
    conn.close()
    return rows


def _fetch_agent_profile_rows(db_path: str) -> dict[int, dict[str, Any]]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    if not _table_exists(cur, "scenario_agent_profile"):
        conn.close()
        return {}
    cur.execute("SELECT * FROM scenario_agent_profile")
    rows = {}
    for row in cur.fetchall():
        data = dict(row)
        if data.get("params_json"):
            try:
                data["params"] = json.loads(data["params_json"])
            except json.JSONDecodeError:
                data["params"] = {}
        rows[int(data["agent_id"])] = data
    conn.close()
    return rows


def _infer_agent_role(runtime: ScenarioRuntime, agent_id: int, agent) -> str:
    if agent_id == runtime.runner.news_source_agent_id:
        return "news_source"
    if agent.user_info.user_name == "news_source":
        return "news_source"
    if runtime.runner.config.audience.enabled:
        return "kol" if agent_id in runtime.runner.kol_agent_ids else "ordinary"
    return getattr(agent, "oasis_scenario_role", "pending")


def _table_exists(cursor, table_name: str) -> bool:
    cursor.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    )
    return cursor.fetchone() is not None


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("oasis.scenario.api:app", host="127.0.0.1", port=8000, reload=True)
