# =========== Copyright 2023 @ CAMEL-AI.org. All Rights Reserved. ===========
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========== Copyright 2023 @ CAMEL-AI.org. All Rights Reserved. ===========
import asyncio
import os
import sqlite3

import oasis
from oasis import ActionType, LLMAction, ManualAction


async def main():
    available_actions = [
        ActionType.CREATE_COMMENT,
        ActionType.LIKE_POST,
        ActionType.DISLIKE_POST,
        ActionType.REFRESH,
        ActionType.DO_NOTHING,
    ]

    # model=None intentionally exercises OASIS' default local LLM path.
    agent_graph = await oasis.generate_reddit_agent_graph(
        profile_path="./data/reddit/user_data_36.json",
        model=None,
        available_actions=available_actions,
    )

    db_path = "./data/reddit_simulation_local.db"
    os.environ["OASIS_DB_PATH"] = os.path.abspath(db_path)
    if os.path.exists(db_path):
        os.remove(db_path)

    env = oasis.make(
        agent_graph=agent_graph,
        platform=oasis.DefaultPlatformType.REDDIT,
        database_path=db_path,
    )
    await env.reset()

    await env.step({
        env.agent_graph.get_agent(0):
        ManualAction(
            action_type=ActionType.CREATE_POST,
            action_args={
                "content":
                ("Local LLM simulation seed post for the OASIS "
                 "real-profile run.")
            },
        )
    })

    await env.step({
        agent: LLMAction()
        for _, agent in env.agent_graph.get_agents([1, 2])
    })

    await env.close()

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    counts = {}
    for table in ["user", "post", "comment", "like", "dislike", "trace"]:
        cursor.execute(f"SELECT COUNT(*) FROM {table}")
        counts[table] = cursor.fetchone()[0]
    conn.close()
    print(f"local simulation db: {os.path.abspath(db_path)}")
    print(f"table counts: {counts}")


if __name__ == "__main__":
    asyncio.run(main())
