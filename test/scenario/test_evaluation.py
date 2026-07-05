import json
import sqlite3

import pytest
from camel.models import ModelFactory
from camel.types import ModelPlatformType, ModelType

from oasis import ActionType, AgentGraph, SocialAgent, UserInfo
from oasis.environment.env import OasisEnv
from oasis.scenario import (
    KOLReactionFidelityConfig,
    KOLConfig,
    NodeControlEvent,
    PersonalityStabilityConfig,
    ScenarioConfig,
    ScenarioRunner,
    ScenarioSimulationConfig,
    TemporalStatementMatchingConfig,
    TopicHeatCurveConfig,
    evaluate_kol_reaction_fidelity,
    evaluate_personality_stability,
    evaluate_temporal_statement_matching,
    evaluate_topic_heat_curve,
)
from oasis.social_platform.channel import Channel
from oasis.social_platform.platform import Platform


@pytest.mark.asyncio
async def test_personality_stability_stub_evaluates_and_persists(tmp_path):
    db_path = tmp_path / "scenario.db"
    reference_path = tmp_path / "records.json"
    reference_path.write_text(
        json.dumps({
            "records": [
                {
                    "person_id": "person_kol_aligned",
                    "source_ids": {"kol_ids": ["kol_aligned"]},
                    "identity": {"name": "Aligned Expert"},
                    "profile": {
                        "short_bio": "Public health expert.",
                        "primary_domain": "healthcare_life_sciences",
                    },
                    "roles": [{"role_type": "public_official"}],
                    "domains": [
                        {
                            "domain": "Public health",
                            "domain_type": "healthcare_life_sciences",
                            "subdomains": ["respiratory risk"],
                        }
                    ],
                    "matching_statements": [
                        {
                            "content": "Respiratory risk is the key public health concern.",
                            "topic": "health_risk",
                        }
                    ],
                    "legacy_user_id": "kol_aligned",
                }
            ]
        }),
        encoding="utf-8",
    )

    model = ModelFactory.create(
        model_platform=ModelPlatformType.DEFAULT,
        model_type=ModelType.STUB,
    )
    agent_graph = AgentGraph()
    for agent_id, username in enumerate(["kol_aligned", "kol_silent"]):
        agent = SocialAgent(
            agent_id=agent_id,
            user_info=UserInfo(
                user_name=username,
                name=f"User {agent_id}",
                description="Public health expert",
                profile={
                    "nodes": [],
                    "edges": [],
                    "other_info": {
                        "user_profile": "Public health expert focused on respiratory risk."
                    },
                },
                recsys_type="twitter",
            ),
            model=model,
            agent_graph=agent_graph,
            available_actions=[ActionType.CREATE_POST],
        )
        agent_graph.add_agent(agent)

    channel = Channel()
    platform = Platform(
        db_path=str(db_path),
        channel=channel,
        recsys_type="random",
    )
    env = OasisEnv(agent_graph=agent_graph, platform=platform)
    config = ScenarioConfig(
        database_path=str(db_path),
        simulation=ScenarioSimulationConfig(
            total_steps=1,
            max_llm_agents_per_step=0,
            random_seed=7,
        ),
        kol=KOLConfig(ratio=1.0, min_followers=100, max_followers=100),
        events=[
            NodeControlEvent(
                step=0,
                agent_id=0,
                action_type="create_post",
                args={
                    "content": (
                        "Respiratory risk and public health communication "
                        "should guide the response."
                    )
                },
            )
        ],
    )
    runner = ScenarioRunner(env=env, config=config)

    await runner.run()
    result = await evaluate_personality_stability(
        runner,
        PersonalityStabilityConfig(
            target_roles=["kol"],
            min_posts=1,
            reference_records_path=str(reference_path),
            judge_stub=True,
        ),
        scenario_id="test_scenario",
    )
    await runner.close()

    assert result["summary"]["target_agents"] == 2
    assert result["summary"]["evaluated_agents"] == 1
    assert result["summary"]["insufficient_agents"] == 1
    evaluated = [
        item for item in result["results"]
        if item["activity_status"] == "sufficient"
    ][0]
    assert evaluated["agent_id"] == 0
    assert evaluated["legacy_user_id"] == "kol_aligned"
    assert evaluated["personality_stability_score"] is not None

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM scenario_evaluation_run")
    assert cur.fetchone()[0] == 1
    cur.execute("SELECT COUNT(*) FROM scenario_personality_stability")
    assert cur.fetchone()[0] == 2
    conn.close()


@pytest.mark.asyncio
async def test_kol_reaction_fidelity_stub_evaluates_and_persists(tmp_path):
    db_path = tmp_path / "scenario.db"
    reference_path = tmp_path / "records.json"
    reference_path.write_text(
        json.dumps({
            "records": [
                {
                    "person_id": "person_kol_aligned",
                    "source_ids": {"kol_ids": ["kol_aligned"]},
                    "identity": {"name": "Aligned Expert"},
                    "profile": {"short_bio": "Public health expert."},
                    "domains": [
                        {
                            "domain": "Public health",
                            "subdomains": ["respiratory risk", "black rain"],
                        }
                    ],
                    "matching_statements": [
                        {
                            "content": "Respiratory risks require careful public messaging.",
                            "topic": "prior_health",
                            "date": "2026-01-01",
                        },
                        {
                            "content": "Black rain and acidic rain are respiratory dangers.",
                            "topic": "black_rain_health",
                            "date": "2026-03-10",
                        },
                    ],
                    "legacy_user_id": "kol_aligned",
                }
            ]
        }),
        encoding="utf-8",
    )

    runner = await _make_stub_runner(db_path)
    await runner.run()
    result = await evaluate_kol_reaction_fidelity(
        runner,
        KOLReactionFidelityConfig(
            reference_records_path=str(reference_path),
            topic_filter="black_rain_health",
            generator_stub=True,
            judge_stub=True,
        ),
        scenario_id="test_scenario",
    )
    await runner.close()

    assert result["summary"]["cases"] == 1
    assert result["summary"]["evaluated_cases"] == 1
    assert result["results"][0]["legacy_user_id"] == "kol_aligned"
    assert result["results"][0]["target_statement"]
    assert result["results"][0]["generated_content"]

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT COUNT(*) FROM scenario_evaluation_run WHERE evaluation_type = ?",
        ("kol_reaction_fidelity",),
    )
    assert cur.fetchone()[0] == 1
    cur.execute("SELECT COUNT(*) FROM scenario_kol_reaction_fidelity")
    assert cur.fetchone()[0] == 1
    conn.close()


@pytest.mark.asyncio
async def test_topic_heat_curve_evaluates_and_persists(tmp_path):
    db_path = tmp_path / "scenario.db"
    reference_path = tmp_path / "records.json"
    reference_path.write_text(
        json.dumps({
            "records": [
                {
                    "person_id": "person_kol_aligned",
                    "source_ids": {"kol_ids": ["kol_aligned"]},
                    "identity": {"name": "Aligned Expert"},
                    "matching_statements": [
                        {
                            "content": "Respiratory risk from black rain is a public health concern.",
                            "topic": "black_rain_health",
                            "date": "2026-01-01",
                        }
                    ],
                    "legacy_user_id": "kol_aligned",
                }
            ]
        }),
        encoding="utf-8",
    )

    runner = await _make_stub_runner(db_path)
    await runner.run()
    result = await evaluate_topic_heat_curve(
        runner,
        TopicHeatCurveConfig(
            reference_records_path=str(reference_path),
            time_bin="day",
            min_topic_confidence=0.1,
        ),
        scenario_id="test_scenario",
    )
    await runner.close()

    assert result["summary"]["topics"] == 1
    assert result["summary"]["assigned_expressions"] >= 1
    assert result["results"][0]["topic"] == "black_rain_health"
    assert result["results"][0]["simulated_volume"] >= 1

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT COUNT(*) FROM scenario_evaluation_run WHERE evaluation_type = ?",
        ("topic_heat_curve_similarity",),
    )
    assert cur.fetchone()[0] == 1
    cur.execute("SELECT COUNT(*) FROM scenario_topic_heat_curve")
    assert cur.fetchone()[0] == 1
    conn.close()


@pytest.mark.asyncio
async def test_temporal_statement_matching_evaluates_and_persists(tmp_path):
    db_path = tmp_path / "scenario.db"
    reference_path = tmp_path / "records.json"
    reference_path.write_text(
        json.dumps({
            "records": [
                {
                    "person_id": "person_kol_aligned",
                    "source_ids": {"kol_ids": ["kol_aligned"]},
                    "identity": {"name": "Aligned Expert"},
                    "profile": {
                        "short_bio": "Public health expert.",
                        "primary_domain": "healthcare_life_sciences",
                    },
                    "roles": [
                        {
                            "role_type": "public_official",
                            "role_family": "public_official",
                            "title": "Spokesperson",
                        }
                    ],
                    "domains": [
                        {
                            "domain": "Public health",
                            "domain_type": "healthcare_life_sciences",
                            "subdomains": ["respiratory risk", "black rain"],
                        }
                    ],
                    "matching_statements": [
                        {
                            "content": (
                                "Black rain and acidic rain are respiratory "
                                "dangers for the population."
                            ),
                            "topic": "black_rain_health",
                            "date": "2026-01",
                        }
                    ],
                    "legacy_user_id": "kol_aligned",
                }
            ]
        }),
        encoding="utf-8",
    )

    runner = await _make_stub_runner(db_path)
    await runner.run()
    result = await evaluate_temporal_statement_matching(
        runner,
        TemporalStatementMatchingConfig(
            reference_records_path=str(reference_path),
            topic_filter="black_rain_health",
            min_match_score=0.5,
        ),
        scenario_id="test_scenario",
    )
    await runner.close()

    assert result["summary"]["real_statements"] == 1
    assert result["summary"]["matched_statements"] == 1
    assert result["results"][0]["matched"] is True
    assert result["results"][0]["scores"]["time"] == 1.0
    assert result["results"][0]["scores"]["actor"] == 1.0
    assert result["results"][0]["simulated_statement"]["agent_id"] == 0

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT COUNT(*) FROM scenario_evaluation_run WHERE evaluation_type = ?",
        ("temporal_statement_matching",),
    )
    assert cur.fetchone()[0] == 1
    cur.execute("SELECT COUNT(*) FROM scenario_temporal_statement_matching")
    assert cur.fetchone()[0] == 1
    conn.close()


async def _make_stub_runner(db_path):
    model = ModelFactory.create(
        model_platform=ModelPlatformType.DEFAULT,
        model_type=ModelType.STUB,
    )
    agent_graph = AgentGraph()
    for agent_id, username in enumerate(["kol_aligned", "ordinary_user"]):
        agent = SocialAgent(
            agent_id=agent_id,
            user_info=UserInfo(
                user_name=username,
                name=f"User {agent_id}",
                description="Public health expert",
                profile={
                    "nodes": [],
                    "edges": [],
                    "other_info": {
                        "user_profile": (
                            "Public health expert focused on respiratory risk."
                        )
                    },
                },
                recsys_type="twitter",
            ),
            model=model,
            agent_graph=agent_graph,
            available_actions=[ActionType.CREATE_POST],
        )
        agent_graph.add_agent(agent)

    platform = Platform(
        db_path=str(db_path),
        channel=Channel(),
        recsys_type="random",
    )
    env = OasisEnv(agent_graph=agent_graph, platform=platform)
    config = ScenarioConfig(
        database_path=str(db_path),
        simulation=ScenarioSimulationConfig(
            total_steps=1,
            max_llm_agents_per_step=0,
            random_seed=7,
            start_time="2026-01-01T00:00:00",
        ),
        kol=KOLConfig(ratio=1.0, min_followers=100, max_followers=100),
        events=[
            NodeControlEvent(
                step=0,
                agent_id=0,
                action_type="create_post",
                args={
                    "content": (
                        "Respiratory risk from black rain should guide the "
                        "public health response."
                    )
                },
            )
        ],
    )
    return ScenarioRunner(env=env, config=config)
