import asyncio
import os
import sqlite3

from camel.models import ModelFactory
from camel.types import ModelPlatformType, ModelType

import oasis
from oasis import ActionType, AgentGraph, ManualAction, SocialAgent, UserInfo


async def main() -> None:
    root_dir = os.path.dirname(os.path.abspath(__file__))
    db_path = os.path.join(root_dir, "oasis", "data", "manual_smoke.db")
    if os.path.exists(db_path):
        os.remove(db_path)

    # StubModel avoids external LLM calls while still satisfying CAMEL ChatAgent.
    model = ModelFactory.create(
        model_platform=ModelPlatformType.DEFAULT,
        model_type=ModelType.STUB,
    )

    agent_graph = AgentGraph()
    available_actions = [
        ActionType.CREATE_POST,
        ActionType.CREATE_COMMENT,
        ActionType.LIKE_POST,
        ActionType.REFRESH,
    ]

    for agent_id, user_name in [(0, "alice"), (1, "bob")]:
        agent = SocialAgent(
            agent_id=agent_id,
            user_info=UserInfo(
                user_name=user_name,
                name=user_name.title(),
                description=f"{user_name} smoke-test agent",
                profile=None,
                recsys_type="reddit",
            ),
            model=model,
            agent_graph=agent_graph,
            available_actions=available_actions,
        )
        agent_graph.add_agent(agent)

    env = oasis.make(
        agent_graph=agent_graph,
        platform=oasis.DefaultPlatformType.REDDIT,
        database_path=db_path,
    )
    await env.reset()
    await env.step({
        env.agent_graph.get_agent(0):
        ManualAction(
            ActionType.CREATE_POST,
            {"content": "Hello OASIS smoke test"},
        )
    })
    await env.step({
        env.agent_graph.get_agent(1): [
            ManualAction(
                ActionType.CREATE_COMMENT,
                {"post_id": 1, "content": "manual comment"},
            ),
            ManualAction(ActionType.LIKE_POST, {"post_id": 1}),
        ]
    })
    await env.close()

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    counts = {}
    for table in ["user", "post", "comment", "like", "trace"]:
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        counts[table] = cur.fetchone()[0]
    conn.close()

    print(f"smoke db: {db_path}")
    print(f"table counts: {counts}")


if __name__ == "__main__":
    asyncio.run(main())
