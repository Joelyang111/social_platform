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
"""社交智能体包的对外导出入口。

这个包只暴露上层实验最常用的几个入口：
SocialAgent 表示单个社交用户，AgentGraph 管理用户关系图，
agents_generator 中的函数负责从画像数据批量生成 agent。
"""

from .agent import SocialAgent
from .agent_graph import AgentGraph
from .agents_generator import (generate_agents_100w,
                               generate_reddit_agent_graph,
                               generate_twitter_agent_graph)

__all__ = [
    "SocialAgent", "AgentGraph", "generate_agents_100w",
    "generate_reddit_agent_graph", "generate_twitter_agent_graph"
]
