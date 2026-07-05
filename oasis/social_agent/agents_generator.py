# =========== Copyright 2023 @ CAMEL-AI.org. All Rights Reserved. ===========
# Licensed under the Apache License, Version 2.0 (the “License”);
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an “AS IS” BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========== Copyright 2023 @ CAMEL-AI.org. All Rights Reserved. ===========
"""构建 agent 群体的工厂函数。

这个模块是实验数据文件到可运行 SocialAgent 对象之间的桥梁。
它读取 Reddit/Twitter 用户画像数据，创建 UserInfo 和 SocialAgent，
把它们注册到 Platform，并可选地恢复初始关注关系和历史帖子。

这个模块里会同时出现两类 id：

- agent_id: OASIS 运行时 id，由 AgentGraph 和 SocialAgent 使用。
- user_id: 平台/数据库 id，由 sign_up 动作返回。

函数返回的映射表用于连接这两个 id 空间。
"""

from __future__ import annotations

import ast
import asyncio
import json
from typing import List, Optional, Union

import pandas as pd
import tqdm
from camel.memories import MemoryRecord
from camel.messages import BaseMessage
from camel.models import BaseModelBackend, ModelManager
from camel.types import OpenAIBackendRole

from oasis.models import create_default_model
from oasis.social_agent import AgentGraph, SocialAgent
from oasis.social_platform import Channel, Platform
from oasis.social_platform.config import Neo4jConfig, UserInfo
from oasis.social_platform.typing import ActionType


async def generate_agents(
    agent_info_path: str,
    channel: Channel,
    model: Union[BaseModelBackend, List[BaseModelBackend]],
    start_time,
    recsys_type: str = "twitter",
    twitter: Platform = None,
    available_actions: list[ActionType] = None,
    neo4j_config: Neo4jConfig | None = None,
) -> AgentGraph:
    """从 CSV 用户画像文件生成 Twitter 风格 agent。

    这个路径会同时创建运行时 SocialAgent 对象和平台数据库初始行。
    它主要用于旧版 Twitter 模拟，因为对应 CSV 里还保存了历史关注和历史帖子。

    参数：
        agent_info_path (str): agent 信息 CSV 文件路径。
        channel (Channel): agent 与平台通信的通道。
        neo4j_config (Neo4jConfig, optional): Neo4j 图数据库配置。
            默认为 `None`。

    返回：
        AgentGraph: 包含全部生成 SocialAgent 对象的运行时图。
    """
    agent_info = pd.read_csv(agent_info_path)

    agent_graph = (AgentGraph() if neo4j_config is None else AgentGraph(
        backend="neo4j",
        neo4j_config=neo4j_config,
    ))

    # 可替换为普通列表，但这里默认保留 AgentGraph。
    sign_up_list = []
    follow_list = []
    user_update1 = []
    user_update2 = []
    post_list = []

    for agent_id in range(len(agent_info)):
        # UserInfo.profile 是生成 SocialAgent system prompt 的原材料。
        # nodes/edges 字段保留给包含更丰富关系信息的画像格式使用。
        profile = {
            "nodes": [],
            "edges": [],
            "other_info": {},
        }
        profile["other_info"]["user_profile"] = agent_info["user_char"][
            agent_id]

        user_info = UserInfo(
            name=agent_info["username"][agent_id],
            description=agent_info["description"][agent_id],
            profile=profile,
            recsys_type=recsys_type,
        )

        agent = SocialAgent(
            agent_id=agent_id,
            user_info=user_info,
            channel=channel,
            model=model,
            agent_graph=agent_graph,
            available_actions=available_actions,
        )

        agent_graph.add_agent(agent)
        # TODO: 不应长期依赖 following_count 和 followers_count。
        # 关注关系会动态变化，后续应根据图结构实时计算关注数和粉丝数。
        num_followings = 0
        num_followers = 0

        sign_up_list.append((
            agent_id,
            agent_id,
            agent_info["username"][agent_id],
            agent_info["name"][agent_id],
            agent_info["description"][agent_id],
            start_time,
            num_followings,
            num_followers,
        ))

        following_id_list = ast.literal_eval(
            agent_info["following_agentid_list"][agent_id])
        if not isinstance(following_id_list, int):
            if len(following_id_list) != 0:
                for follow_id in following_id_list:
                    follow_list.append((agent_id, follow_id, start_time))
                    user_update1.append((agent_id, ))
                    user_update2.append((follow_id, ))
                    agent_graph.add_edge(agent_id, follow_id)

        previous_posts = ast.literal_eval(
            agent_info["previous_tweets"][agent_id])
        if len(previous_posts) != 0:
            for post in previous_posts:
                post_list.append((agent_id, post, start_time, 0, 0))

    # 批量 SQL 写入比让每个 agent 逐个 sign_up 和发帖快得多，
    # 对较大的 Twitter 数据集尤其重要。
    user_insert_query = (
        "INSERT INTO user (user_id, agent_id, user_name, name, bio, "
        "created_at, num_followings, num_followers) VALUES "
        "(?, ?, ?, ?, ?, ?, ?, ?)")
    twitter.pl_utils._execute_many_db_command(user_insert_query,
                                              sign_up_list,
                                              commit=True)

    follow_insert_query = (
        "INSERT INTO follow (follower_id, followee_id, created_at) "
        "VALUES (?, ?, ?)")
    twitter.pl_utils._execute_many_db_command(follow_insert_query,
                                              follow_list,
                                              commit=True)
    user_update_query1 = (
        "UPDATE user SET num_followings = num_followings + 1 "
        "WHERE user_id = ?")
    twitter.pl_utils._execute_many_db_command(user_update_query1,
                                              user_update1,
                                              commit=True)

    user_update_query2 = ("UPDATE user SET num_followers = num_followers + 1 "
                          "WHERE user_id = ?")
    twitter.pl_utils._execute_many_db_command(user_update_query2,
                                              user_update2,
                                              commit=True)

    # generate_log.info('twitter 关注关系更新完成。')

    post_insert_query = (
        "INSERT INTO post (user_id, content, created_at, num_likes, "
        "num_dislikes) VALUES (?, ?, ?, ?, ?)")
    twitter.pl_utils._execute_many_db_command(post_insert_query,
                                              post_list,
                                              commit=True)

    # generate_log.info('twitter 历史帖子写入完成。')

    return agent_graph


async def generate_agents_100w(
    agent_info_path: str,
    channel: Channel,
    start_time,
    model: Union[BaseModelBackend, List[BaseModelBackend]],
    recsys_type: str = "twitter",
    twitter: Platform = None,
    available_actions: list[ActionType] = None,
) -> List:
    """生成大规模 Twitter 风格 agent 群体，并避免 AgentGraph 开销。

    原论文规模的流程可能创建一百万个 agent。
    在这个规模下维护完整图对象开销很大，所以该函数返回普通 SocialAgent 列表，
    并批量写入初始数据库状态。

    参数：
        agent_info_path (str): agent 信息 CSV 文件路径。
        channel (Channel): agent 与平台通信的通道。

    返回：
        list: 生成的 SocialAgent 对象。
    """
    agent_info = pd.read_csv(agent_info_path)

    # TODO: 百万级 agent 场景下 AgentGraph 太慢，因此这里使用普通列表。
    agent_graph = []
    # agent_graph = (AgentGraph() if neo4j_config is None else AgentGraph(
    #     backend="neo4j",
    #     neo4j_config=neo4j_config,
    # ))

    # 保留原 AgentGraph 构造代码作为参考。
    sign_up_list = []
    follow_list = []
    user_update1 = []
    user_update2 = []
    post_list = []

    # 预先解析字符串字段，加速百万级 agent 生成。
    _ = agent_info["following_agentid_list"].apply(ast.literal_eval)
    previous_tweets_lists = agent_info["previous_tweets"].apply(
        ast.literal_eval)
    previous_tweets_lists = agent_info['previous_tweets'].apply(
        ast.literal_eval)
    following_id_lists = agent_info["following_agentid_list"].apply(
        ast.literal_eval)

    for agent_id in tqdm.tqdm(range(len(agent_info))):
        profile = {
            "nodes": [],
            "edges": [],
            "other_info": {},
        }
        profile["other_info"]["user_profile"] = agent_info["user_char"][
            agent_id]
        # TODO: 如果模拟百万级 agent，可使用下面的活跃阈值。
        # profile['other_info']['active_threshold'] = [0.01] * 24

        user_info = UserInfo(
            name=agent_info["username"][agent_id],
            description=agent_info["description"][agent_id],
            profile=profile,
            recsys_type=recsys_type,
        )

        agent = SocialAgent(
            agent_id=agent_id,
            user_info=user_info,
            channel=channel,
            model=model,
            agent_graph=agent_graph,
            available_actions=available_actions,
        )

        agent_graph.append(agent)
        num_followings = 0
        num_followers = 0
        # print('agent_info["following_count"]', agent_info["following_count"])

        # TODO: 某些数据集不包含这些列，这里补默认值。
        if 'following_count' not in agent_info.columns:
            agent_info['following_count'] = 0
        if 'followers_count' not in agent_info.columns:
            agent_info['followers_count'] = 0

        if not agent_info["following_count"].empty:
            num_followings = agent_info["following_count"][agent_id]
        if not agent_info["followers_count"].empty:
            num_followers = agent_info["followers_count"][agent_id]

        sign_up_list.append((
            agent_id,
            agent_id,
            agent_info["username"][agent_id],
            agent_info["name"][agent_id],
            agent_info["description"][agent_id],
            start_time,
            num_followings,
            num_followers,
        ))

        following_id_list = following_id_lists[agent_id]

        # TODO: 百万级 agent 不能使用 AgentGraph 类维护边，扩展性不够。
        if not isinstance(following_id_list, int):
            if len(following_id_list) != 0:
                for follow_id in following_id_list:
                    follow_list.append((agent_id, follow_id, start_time))
                    user_update1.append((agent_id, ))
                    user_update2.append((follow_id, ))
                    # agent_graph.add_edge(agent_id, follow_id)

        previous_posts = previous_tweets_lists[agent_id]
        if len(previous_posts) != 0:
            for post in previous_posts:
                post_list.append((agent_id, post, start_time, 0, 0))

    # generate_log.info('agent 生成完成。')

    user_insert_query = (
        "INSERT INTO user (user_id, agent_id, user_name, name, bio, "
        "created_at, num_followings, num_followers) VALUES "
        "(?, ?, ?, ?, ?, ?, ?, ?)")
    twitter.pl_utils._execute_many_db_command(user_insert_query,
                                              sign_up_list,
                                              commit=True)

    follow_insert_query = (
        "INSERT INTO follow (follower_id, followee_id, created_at) "
        "VALUES (?, ?, ?)")
    twitter.pl_utils._execute_many_db_command(follow_insert_query,
                                              follow_list,
                                              commit=True)

    if not (agent_info["following_count"].empty
            and agent_info["followers_count"].empty):
        user_update_query1 = (
            "UPDATE user SET num_followings = num_followings + 1 "
            "WHERE user_id = ?")
        twitter.pl_utils._execute_many_db_command(user_update_query1,
                                                  user_update1,
                                                  commit=True)

        user_update_query2 = (
            "UPDATE user SET num_followers = num_followers + 1 "
            "WHERE user_id = ?")
        twitter.pl_utils._execute_many_db_command(user_update_query2,
                                                  user_update2,
                                                  commit=True)

    # generate_log.info('twitter 关注关系更新完成。')

    post_insert_query = (
        "INSERT INTO post (user_id, content, created_at, num_likes, "
        "num_dislikes) VALUES (?, ?, ?, ?, ?)")
    twitter.pl_utils._execute_many_db_command(post_insert_query,
                                              post_list,
                                              commit=True)

    # generate_log.info('twitter 历史帖子写入完成。')

    return agent_graph


async def generate_controllable_agents(
    channel: Channel,
    control_user_num: int,
) -> tuple[AgentGraph, dict]:
    """通过交互输入创建控制 agent，并在 Platform 上注册。"""
    agent_graph = AgentGraph()
    agent_user_id_mapping = {}
    for i in range(control_user_num):
        user_info = UserInfo(
            is_controllable=True,
            profile={"other_info": {
                "user_profile": "None"
            }},
            recsys_type="reddit",
        )
        # 控制 agent 的 id 全都排在 LLM agent 的 id 前面。
        agent = SocialAgent(agent_id=i,
                            user_info=user_info,
                            channel=channel,
                            agent_graph=agent_graph)
        # 将 agent 加入运行时图。
        agent_graph.add_agent(agent)

        username = input(f"Please input username for agent {i}: ")
        name = input(f"Please input name for agent {i}: ")
        bio = input(f"Please input bio for agent {i}: ")

        response = await agent.env.action.sign_up(username, name, bio)
        user_id = response["user_id"]
        agent_user_id_mapping[i] = user_id

    for i in range(control_user_num):
        for j in range(control_user_num):
            agent = agent_graph.get_agent(i)
            # 控制 agent 之间默认互相关注。
            if i != j:
                user_id = agent_user_id_mapping[j]
                await agent.env.action.follow(user_id)
                agent_graph.add_edge(i, j)
    return agent_graph, agent_user_id_mapping


async def gen_control_agents_with_data(
    channel: Channel,
    control_user_num: int,
    models: list[BaseModelBackend] | None = None,
) -> tuple[AgentGraph, dict]:
    """无需交互输入，创建确定性的控制 agent。

    这些 agent 通常用于实验中注入预设帖子、评论、商品、评分或其他种子动作。
    它们会先于普通 LLM agent 创建，因此占用最前面的 agent id。
    """
    agent_graph = AgentGraph()
    agent_user_id_mapping = {}
    for i in range(control_user_num):
        user_info = UserInfo(
            is_controllable=True,
            profile={
                "other_info": {
                    "user_profile": "None",
                    "gender": "None",
                    "mbti": "None",
                    "country": "None",
                    "age": "None",
                }
            },
            recsys_type="reddit",
        )
        # 控制 agent 的 id 会刻意排在普通 LLM agent 之前。
        agent = SocialAgent(
            agent_id=i,
            user_info=user_info,
            channel=channel,
            agent_graph=agent_graph,
            model=models,
            available_actions=None,
        )
        # 将 agent 加入运行时图。
        agent_graph.add_agent(agent)
        user_name = "momo"
        name = "momo"
        bio = "None."
        response = await agent.env.action.sign_up(user_name, name, bio)
        user_id = response["user_id"]
        agent_user_id_mapping[i] = user_id

    return agent_graph, agent_user_id_mapping


async def generate_reddit_agents(
    agent_info_path: str,
    channel: Channel,
    agent_graph: AgentGraph | None = None,
    agent_user_id_mapping: dict[int, int] | None = None,
    follow_post_agent: bool = False,
    mute_post_agent: bool = False,
    model: Optional[Union[BaseModelBackend, List[BaseModelBackend],
                          ModelManager]] = None,
    available_actions: list[ActionType] = None,
) -> AgentGraph:
    """从 JSON 用户画像文件生成 Reddit 风格 LLM agent。

    可以通过 ``agent_graph`` 传入已经存在的控制 agent。
    新的 Reddit agent 会追加在这些控制 agent 后面，并注册到 Platform。
    返回的 ``agent_user_id_mapping`` 让实验代码能在运行时 agent id 和平台
    user_id 之间转换。
    """
    if agent_user_id_mapping is None:
        agent_user_id_mapping = {}
    if agent_graph is None:
        agent_graph = AgentGraph()

    control_user_num = agent_graph.get_num_nodes()

    with open(agent_info_path, "r") as file:
        agent_info = json.load(file)

    async def process_agent(i):
        # 构建 UserInfo.to_reddit_system_message 会使用的画像字段。
        profile = {
            "nodes": [],  # Relationships with other agents
            "edges": [],  # Relationship details
            "other_info": {},
        }
        # 将 JSON 中的画像字段写入 UserInfo.profile。
        profile["other_info"]["user_profile"] = agent_info[i]["persona"]
        profile["other_info"]["mbti"] = agent_info[i]["mbti"]
        profile["other_info"]["gender"] = agent_info[i]["gender"]
        profile["other_info"]["age"] = agent_info[i]["age"]
        profile["other_info"]["country"] = agent_info[i]["country"]

        user_info = UserInfo(
            user_name=agent_info[i]["username"],
            name=agent_info[i].get("realname", agent_info[i]["username"]),
            description=agent_info[i]["bio"],
            profile=profile,
            recsys_type="reddit",
        )

        agent = SocialAgent(
            agent_id=i + control_user_num,
            user_info=user_info,
            channel=channel,
            agent_graph=agent_graph,
            model=model,
            available_actions=available_actions,
        )

        # 先注册运行时对象，再通过 sign_up 动作创建对应的平台用户。
        agent_graph.add_agent(agent)

        # 注册平台用户，并把用户信息写入数据库。
        # print(f"正在注册 agent {agent_info['username'][i]}...")
        response = await agent.env.action.sign_up(agent_info[i]["username"],
                                                  agent_info[i]["realname"],
                                                  agent_info[i]["bio"])
        user_id = response["user_id"]
        agent_user_id_mapping[i + control_user_num] = user_id

        if follow_post_agent:
            # 把强制 follow/mute 关系写入 agent 记忆，
            # 让后续 LLM 决策能感知这个初始关系。
            await agent.env.action.follow(1)
            content = """
{
    "reason": "He is my friend, and I would like to follow him "
              "on social media.",
    "functions": [
        {
            "name": "follow",
            "arguments": {
                "user_id": 1
            }
        }
    ]
}
"""

            agent_msg = BaseMessage.make_assistant_message(
                role_name="Assistant", content=content)
            agent.memory.write_record(
                MemoryRecord(agent_msg, OpenAIBackendRole.ASSISTANT))
        elif mute_post_agent:
            await agent.env.action.mute(1)
            content = """
{
    "reason": "He is my enemy, and I would like to mute him on social media.",
    "functions": [{
        "name": "mute",
        "arguments": {
            "user_id": 1
        }
}
"""
            agent_msg = BaseMessage.make_assistant_message(
                role_name="Assistant", content=content)
            agent.memory.write_record(
                MemoryRecord(agent_msg, OpenAIBackendRole.ASSISTANT))

    tasks = [process_agent(i) for i in range(len(agent_info))]
    await asyncio.gather(*tasks)

    return agent_graph


def connect_platform_channel(
    channel: Channel,
    agent_graph: AgentGraph | None = None,
) -> AgentGraph:
    """把图中已有 agent 全部接到新的平台 Channel 上。"""
    for _, agent in agent_graph.get_agents():
        agent.channel = channel
        agent.env.action.channel = channel
    return agent_graph


async def generate_custom_agents(
    channel: Channel,
    agent_graph: AgentGraph | None = None,
) -> AgentGraph:
    """把用户提供的 SocialAgent 对象注册到当前 Platform。"""
    if agent_graph is None:
        agent_graph = AgentGraph()

    agent_graph = connect_platform_channel(channel=channel,
                                           agent_graph=agent_graph)

    sign_up_tasks = [
        agent.env.action.sign_up(user_name=agent.user_info.user_name,
                                 name=agent.user_info.name,
                                 bio=agent.user_info.description)
        for _, agent in agent_graph.get_agents()
    ]
    await asyncio.gather(*sign_up_tasks)
    return agent_graph


async def generate_reddit_agent_graph(
    profile_path: str,
    model: Optional[Union[BaseModelBackend, List[BaseModelBackend],
                          ModelManager]] = None,
    available_actions: list[ActionType] = None,
) -> AgentGraph:
    """创建 Reddit AgentGraph，但不立即把 agent 注册到 Platform。

    当代码只想先得到运行时图，稍后再通过 ``generate_custom_agents``
    连接并注册到平台时，可以使用这个辅助函数。
    """
    if model is None:
        model = create_default_model()
    agent_graph = AgentGraph()
    with open(profile_path, "r") as file:
        agent_info = json.load(file)

    async def process_agent(i):
        # 根据一条 JSON 画像记录实例化 agent。
        profile = {
            "nodes": [],  # Relationships with other agents
            "edges": [],  # Relationship details
            "other_info": {},
        }
        # 将 JSON 中的画像字段写入 UserInfo.profile。
        profile["other_info"]["user_profile"] = agent_info[i]["persona"]
        profile["other_info"]["mbti"] = agent_info[i]["mbti"]
        profile["other_info"]["gender"] = agent_info[i]["gender"]
        profile["other_info"]["age"] = agent_info[i]["age"]
        profile["other_info"]["country"] = agent_info[i]["country"]

        user_info = UserInfo(
            user_name=agent_info[i]["username"],
            name=agent_info[i].get("realname", agent_info[i]["username"]),
            description=agent_info[i]["bio"],
            profile=profile,
            recsys_type="reddit",
        )

        agent = SocialAgent(
            agent_id=i,
            user_info=user_info,
            agent_graph=agent_graph,
            model=model,
            available_actions=available_actions,
        )

        # 将 agent 加入运行时图。
        agent_graph.add_agent(agent)

    tasks = [process_agent(i) for i in range(len(agent_info))]
    await asyncio.gather(*tasks)
    return agent_graph


async def generate_twitter_agent_graph(
    profile_path: str,
    model: Optional[Union[BaseModelBackend, List[BaseModelBackend],
                          ModelManager]] = None,
    available_actions: list[ActionType] = None,
) -> AgentGraph:
    """仅根据 CSV 用户画像文件创建 Twitter AgentGraph。"""
    if model is None:
        model = create_default_model()
    agent_info = pd.read_csv(profile_path).reset_index(drop=True)

    agent_graph = AgentGraph()

    for agent_id in range(len(agent_info)):
        row = agent_info.iloc[agent_id]
        profile = {
            "nodes": [],
            "edges": [],
            "other_info": {},
        }
        profile["other_info"]["user_profile"] = row["user_char"]

        user_info = UserInfo(
            user_name=row["username"],
            name=row.get("name", row["username"]),
            description=row["description"],
            profile=profile,
            recsys_type='twitter',
        )

        agent = SocialAgent(
            agent_id=agent_id,
            user_info=user_info,
            model=model,
            agent_graph=agent_graph,
            available_actions=available_actions,
        )

        agent_graph.add_agent(agent)
    return agent_graph
