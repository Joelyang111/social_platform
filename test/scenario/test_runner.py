import sqlite3
import json

import pytest
from camel.models import ModelFactory
from camel.types import ModelPlatformType, ModelType

from oasis import ActionType, AgentGraph, SocialAgent, UserInfo
from oasis.environment.env import OasisEnv
from oasis.scenario import (
    KOLConfig,
    NodeControlEvent,
    NewsEvent,
    ScenarioAudienceConfig,
    ScenarioConfig,
    ScenarioRunner,
    ScenarioSimulationConfig,
)
from oasis.social_platform.channel import Channel
from oasis.social_platform.platform import Platform


@pytest.mark.asyncio
async def test_runner_executes_news_and_node_control(tmp_path):
    db_path = tmp_path / "scenario.db"
    model = ModelFactory.create(
        model_platform=ModelPlatformType.DEFAULT,
        model_type=ModelType.STUB,
    )
    agent_graph = AgentGraph()
    for agent_id in range(2):
        agent = SocialAgent(
            agent_id=agent_id,
            user_info=UserInfo(
                user_name=f"user_{agent_id}",
                name=f"User {agent_id}",
                description="Scenario test user",
                profile={
                    "nodes": [],
                    "edges": [],
                    "other_info": {
                        "user_profile": "Scenario test user"
                    },
                },
                recsys_type="twitter",
            ),
            model=model,
            agent_graph=agent_graph,
            available_actions=[ActionType.CREATE_POST, ActionType.DO_NOTHING],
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
            total_steps=2,
            max_llm_agents_per_step=0,
            random_seed=7,
        ),
        kol=KOLConfig(ratio=0.5, min_followers=100, max_followers=100),
        events=[
            NewsEvent(step=0, content="News event post."),
            NodeControlEvent(
                step=0,
                agent_id=0,
                action_type="create_post",
                args={"content": "Controlled post."},
            ),
        ],
    )
    runner = ScenarioRunner(env=env, config=config)

    results = await runner.run()
    await runner.close()

    assert len(results) == 2
    assert results[0].metrics["controlled_events"] == 2
    assert results[0].metrics["total_posts"] == 2
    assert results[0].metrics["news_posts"] == 1

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM user")
    assert cur.fetchone()[0] == 3
    cur.execute("SELECT COUNT(*) FROM scenario_event WHERE status = 'executed'")
    assert cur.fetchone()[0] == 2
    cur.execute("SELECT COUNT(*) FROM event_execution_log")
    assert cur.fetchone()[0] == 2
    cur.execute("SELECT COUNT(*) FROM step_metrics")
    assert cur.fetchone()[0] == 2
    conn.close()


@pytest.mark.asyncio
async def test_news_event_is_forced_to_configured_share_of_active_agents(
    tmp_path,
    monkeypatch,
):
    db_path = tmp_path / "scenario.db"
    model = ModelFactory.create(
        model_platform=ModelPlatformType.DEFAULT,
        model_type=ModelType.STUB,
    )
    agent_graph = AgentGraph()
    for agent_id in range(10):
        agent = SocialAgent(
            agent_id=agent_id,
            user_info=UserInfo(
                user_name=f"user_{agent_id}",
                name=f"User {agent_id}",
                description="Scenario test user",
                profile={
                    "nodes": [],
                    "edges": [],
                    "other_info": {
                        "user_profile": "Scenario test user"
                    },
                },
                recsys_type="twitter",
            ),
            model=model,
            agent_graph=agent_graph,
            available_actions=[ActionType.DO_NOTHING],
        )
        agent_graph.add_agent(agent)

    async def fake_perform_action_by_llm(self):
        return {"success": True}

    monkeypatch.setattr(
        SocialAgent,
        "perform_action_by_llm",
        fake_perform_action_by_llm,
    )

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
            max_llm_agents_per_step=10,
            news_exposure_ratio=0.3,
            random_seed=7,
        ),
        events=[NewsEvent(step=0, content="Breaking news.")],
    )
    runner = ScenarioRunner(env=env, config=config)

    results = await runner.run()
    await runner.close()

    assert len(results[0].llm_agent_ids) == 10
    assert results[0].metrics["news_exposed_agents"] == 3

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT post_id FROM post WHERE content = ?", ("Breaking news.",))
    news_post_id = cur.fetchone()[0]
    placeholders = ", ".join("?" for _ in results[0].llm_agent_ids)
    cur.execute(
        f"""
        SELECT COUNT(DISTINCT user_id)
        FROM rec
        WHERE post_id = ?
          AND user_id IN ({placeholders})
        """,
        (news_post_id, *results[0].llm_agent_ids),
    )
    assert cur.fetchone()[0] == 3
    conn.close()


@pytest.mark.asyncio
async def test_from_config_loads_csv_profile_and_samples_kol_roles(tmp_path):
    csv_path = tmp_path / "profiles.csv"
    csv_path.write_text(
        "\n".join([
            "name,username,description,user_char",
            "Ada Reporter,ada_reporter,Transit reporter,Transit policy reporter",
            "Ben Analyst,ben_analyst,City budget analyst,Local budget analyst",
        ]),
        encoding="utf-8",
    )
    db_path = tmp_path / "scenario.db"
    model = ModelFactory.create(
        model_platform=ModelPlatformType.DEFAULT,
        model_type=ModelType.STUB,
    )
    config = ScenarioConfig(
        database_path=str(db_path),
        profile_path=str(csv_path),
        simulation=ScenarioSimulationConfig(
            total_steps=1,
            max_llm_agents_per_step=0,
            llm_concurrency=7,
            random_seed=7,
        ),
        kol=KOLConfig(ratio=0.5, min_followers=100, max_followers=100),
    )

    runner = await ScenarioRunner.from_config(config, model=model)

    assert runner.env.llm_semaphore._value == 7

    await runner.run()
    await runner.close()

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT role, COUNT(*) FROM scenario_agent_profile GROUP BY role")
    role_counts = dict(cur.fetchall())
    assert role_counts == {"kol": 1, "news_source": 1, "ordinary": 1}
    cur.execute("SELECT COUNT(*) FROM user")
    assert cur.fetchone()[0] == 3
    conn.close()


@pytest.mark.asyncio
async def test_from_config_builds_kol_file_and_generated_ordinary_audience(
    tmp_path,
    monkeypatch,
):
    csv_path = tmp_path / "kol_profiles.csv"
    csv_path.write_text(
        "\n".join([
            "name,username,description,user_char",
            "Ada Reporter,ada_reporter,Transit reporter,Transit policy reporter",
            "Ben Analyst,ben_analyst,City budget analyst,Local budget analyst",
            "Cy Creator,cy_creator,Civic creator,Civic technology creator",
        ]),
        encoding="utf-8",
    )
    db_path = tmp_path / "scenario.db"

    def fake_generate_user_data(n, seed=None, max_workers=None):
        return [
            {
                "realname": f"Generated User {index}",
                "username": f"generated_{index}",
                "bio": "Generated ordinary user",
                "persona": "A generated ordinary social media user.",
                "age": 30 + index,
                "gender": "female",
                "mbti": "INTJ",
                "country": "US",
            }
            for index in range(n)
        ]

    monkeypatch.setattr(
        "oasis.scenario.profiles.generate_user_data",
        fake_generate_user_data,
    )
    model = ModelFactory.create(
        model_platform=ModelPlatformType.DEFAULT,
        model_type=ModelType.STUB,
    )
    config = ScenarioConfig(
        database_path=str(db_path),
        profile_path=str(csv_path),
        simulation=ScenarioSimulationConfig(
            total_steps=1,
            max_llm_agents_per_step=0,
            random_seed=7,
        ),
        audience=ScenarioAudienceConfig(
            enabled=True,
            kol_profile_path=str(csv_path),
            kol_count=2,
            ordinary_count=3,
            generated_user_seed=11,
        ),
        kol=KOLConfig(min_followers=100, max_followers=100),
    )

    runner = await ScenarioRunner.from_config(config, model=model)

    await runner.run()
    await runner.close()

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT role, COUNT(*) FROM scenario_agent_profile GROUP BY role")
    role_counts = dict(cur.fetchall())
    assert role_counts == {"kol": 2, "news_source": 1, "ordinary": 3}
    cur.execute("SELECT COUNT(*) FROM user")
    assert cur.fetchone()[0] == 6
    cur.execute("SELECT COUNT(*) FROM user WHERE user_name LIKE 'generated_%'")
    assert cur.fetchone()[0] == 3
    conn.close()


@pytest.mark.asyncio
async def test_from_config_loads_json_profile_path(tmp_path):
    json_path = tmp_path / "profiles.json"
    json_path.write_text(
        json.dumps([
            {
                "realname": "Ada Reporter",
                "username": "ada_reporter",
                "bio": "Transit reporter",
                "persona": "Transit policy reporter",
                "age": 31,
                "gender": "female",
                "mbti": "INTJ",
                "country": "US",
            },
            {
                "realname": "Ben Analyst",
                "username": "ben_analyst",
                "bio": "City budget analyst",
                "persona": "Local budget analyst",
                "age": 35,
                "gender": "male",
                "mbti": "ENTP",
                "country": "UK",
            },
        ]),
        encoding="utf-8",
    )
    db_path = tmp_path / "scenario.db"
    model = ModelFactory.create(
        model_platform=ModelPlatformType.DEFAULT,
        model_type=ModelType.STUB,
    )
    config = ScenarioConfig(
        database_path=str(db_path),
        profile_path=str(json_path),
        simulation=ScenarioSimulationConfig(
            total_steps=1,
            max_llm_agents_per_step=0,
            random_seed=7,
        ),
        kol=KOLConfig(ratio=0.5, min_followers=100, max_followers=100),
    )

    runner = await ScenarioRunner.from_config(config, model=model)

    await runner.run()
    await runner.close()

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM user")
    assert cur.fetchone()[0] == 3
    cur.execute("SELECT user_name FROM user ORDER BY user_id LIMIT 1")
    assert cur.fetchone()[0] == "ada_reporter"
    conn.close()


@pytest.mark.asyncio
async def test_from_config_builds_json_kol_profile_audience(tmp_path, monkeypatch):
    json_path = tmp_path / "kol_profiles.json"
    json_path.write_text(
        json.dumps([
            {
                "realname": "Ada Reporter",
                "username": "ada_reporter",
                "bio": "Transit reporter",
                "persona": "Transit policy reporter",
                "age": 31,
                "gender": "female",
                "mbti": "INTJ",
                "country": "US",
            },
            {
                "realname": "Ben Analyst",
                "username": "ben_analyst",
                "bio": "City budget analyst",
                "persona": "Local budget analyst",
                "age": 35,
                "gender": "male",
                "mbti": "ENTP",
                "country": "UK",
            },
        ]),
        encoding="utf-8",
    )
    db_path = tmp_path / "scenario.db"

    monkeypatch.setattr(
        "oasis.scenario.profiles.generate_user_data",
        lambda n, seed=None, max_workers=None: [],
    )
    model = ModelFactory.create(
        model_platform=ModelPlatformType.DEFAULT,
        model_type=ModelType.STUB,
    )
    config = ScenarioConfig(
        database_path=str(db_path),
        profile_path=str(json_path),
        simulation=ScenarioSimulationConfig(
            total_steps=1,
            max_llm_agents_per_step=0,
            random_seed=7,
        ),
        audience=ScenarioAudienceConfig(
            enabled=True,
            kol_profile_path=str(json_path),
            kol_count=1,
            ordinary_count=0,
        ),
        kol=KOLConfig(min_followers=100, max_followers=100),
    )

    runner = await ScenarioRunner.from_config(config, model=model)

    await runner.run()
    await runner.close()

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT role, COUNT(*) FROM scenario_agent_profile GROUP BY role")
    role_counts = dict(cur.fetchall())
    assert role_counts == {"kol": 1, "news_source": 1}
    cur.execute("SELECT user_name FROM user WHERE user_name != 'news_source'")
    assert cur.fetchone()[0] in {"ada_reporter", "ben_analyst"}
    conn.close()
