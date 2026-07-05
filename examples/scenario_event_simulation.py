import argparse
import asyncio
import os
import sqlite3

from camel.models import ModelFactory
from camel.types import ModelPlatformType, ModelType

from oasis.scenario import (
    KOLConfig,
    NodeControlEvent,
    NewsEvent,
    ScenarioConfig,
    ScenarioRunner,
    ScenarioSimulationConfig,
)


def build_config(args) -> ScenarioConfig:
    return ScenarioConfig(
        name="scenario_event_simulation",
        database_path=args.db_path,
        profile_path=args.profile_path,
        simulation=ScenarioSimulationConfig(
            total_steps=args.steps,
            step_minutes=args.step_minutes,
            start_time=args.start_time,
            max_llm_agents_per_step=args.llm_agents,
            random_seed=args.seed,
        ),
        kol=KOLConfig(
            ratio=args.kol_ratio,
            min_followers=args.kol_min_followers,
            max_followers=args.kol_max_followers,
            active_multiplier=args.kol_active_multiplier,
            exposure_multiplier=args.kol_exposure_multiplier,
            post_tendency=args.kol_post_tendency,
        ),
        events=[
            NewsEvent(
                step=0,
                content=(
                    "News update: a new public incident is drawing attention "
                    "across the platform."
                ),
            ),
            NodeControlEvent(
                step=1,
                agent_id=0,
                action_type="create_post",
                args={
                    "content": (
                        "I am watching this incident closely. The timeline "
                        "and evidence both matter."
                    )
                },
            ),
        ],
    )


def make_model(args):
    if not args.stub_model:
        return None
    return ModelFactory.create(
        model_platform=ModelPlatformType.DEFAULT,
        model_type=ModelType.STUB,
    )


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--profile-path",
        default="data/twitter_dataset/anonymous_topic_200_1h/False_Business_0.csv",
    )
    parser.add_argument("--db-path", default="data/scenario_event_simulation.db")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--step-minutes", type=int, default=10)
    parser.add_argument("--start-time", default="2026-01-01T09:00:00")
    parser.add_argument("--llm-agents", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--kol-ratio", type=float, default=0.15)
    parser.add_argument("--kol-min-followers", type=int, default=10000)
    parser.add_argument("--kol-max-followers", type=int, default=100000)
    parser.add_argument("--kol-active-multiplier", type=float, default=2.0)
    parser.add_argument("--kol-exposure-multiplier", type=float, default=1.5)
    parser.add_argument("--kol-post-tendency", type=float, default=1.5)
    parser.add_argument("--stub-model", action="store_true")
    args = parser.parse_args()

    config = build_config(args)
    model = make_model(args)
    runner = await ScenarioRunner.from_config(config, model=model)
    results = await runner.run()
    await runner.close()

    db_path = os.path.abspath(config.database_path)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    counts = {}
    for table in [
        "user",
        "post",
        "trace",
        "scenario_event",
        "event_execution_log",
        "step_metrics",
    ]:
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        counts[table] = cur.fetchone()[0]
    conn.close()

    print(f"scenario db: {db_path}")
    print(f"table counts: {counts}")
    print("step metrics:")
    for result in results:
        print(result.metrics)


if __name__ == "__main__":
    asyncio.run(main())
