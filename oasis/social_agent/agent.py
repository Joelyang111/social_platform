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
"""由 LLM 驱动的社交媒体用户智能体。

SocialAgent 是 OASIS 中“会思考的用户”。它继承 CAMEL 的 ChatAgent，
但把 CAMEL 的通用对话能力接到 OASIS 的社交平台工具上：

1. UserInfo 生成 system prompt，约束 agent 的身份、画像和行为风格。
2. SocialEnvironment 负责把平台环境转换成 LLM 可读的文本观察。
3. SocialAction 把发帖、评论、点赞、关注等平台动作包装成工具。
4. ChatAgent 调用模型并选择工具，动作最终通过 Channel 发给 Platform。

这个文件只负责“观察和决策”，不直接修改数据库；数据库状态变化由
social_platform.Platform 消费 Channel 消息后完成。
"""

from __future__ import annotations

import inspect
import logging
import sys
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Union

from camel.agents import ChatAgent
from camel.messages import BaseMessage
from camel.models import BaseModelBackend, ModelManager
from camel.prompts import TextPrompt
from camel.toolkits import FunctionTool
from camel.types import OpenAIBackendRole

from oasis.social_agent.agent_action import SocialAction
from oasis.social_agent.agent_environment import SocialEnvironment
from oasis.models import create_default_model
from oasis.social_platform import Channel
from oasis.social_platform.config import UserInfo
from oasis.social_platform.typing import ActionType

if TYPE_CHECKING:
    from oasis.social_agent import AgentGraph

if "sphinx" not in sys.modules:
    agent_log = logging.getLogger(name="social.agent")
    agent_log.setLevel("DEBUG")

    if not agent_log.handlers:
        now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        file_handler = logging.FileHandler(
            f"./log/social.agent-{str(now)}.log")
        file_handler.setLevel("DEBUG")
        file_handler.setFormatter(
            logging.Formatter(
                "%(levelname)s - %(asctime)s - %(name)s - %(message)s"))
        agent_log.addHandler(file_handler)

ALL_SOCIAL_ACTIONS = [action.value for action in ActionType]


class SocialAgent(ChatAgent):
    r"""基于 CAMEL ChatAgent 实现的社交平台用户。

    每个 agent 持有用户画像、通向平台的 Channel、环境读取器，以及一组可被
    LLM 以工具形式调用的社交动作。模拟中，控制 agent 通常调用
    ``perform_action_by_data``，由 LLM 驱动的普通 agent 通常调用
    ``perform_action_by_llm``。
    """

    def __init__(self,
                 agent_id: int,
                 user_info: UserInfo,
                 user_info_template: TextPrompt | None = None,
                 channel: Channel | None = None,
                 model: Optional[Union[BaseModelBackend,
                                       List[BaseModelBackend],
                                       ModelManager]] = None,
                 agent_graph: "AgentGraph" = None,
                 available_actions: list[ActionType] = None,
                 tools: Optional[List[Union[FunctionTool, Callable]]] = None,
                 max_iteration: int = 1,
                 interview_record: bool = False):
        # 调用方不传模型时，使用 OASIS 配置的默认模型后端。
        # 在当前工作区里，这个默认后端指向本地 Ollama。
        if model is None:
            model = create_default_model()
        self.social_agent_id = agent_id
        self.user_info = user_info
        self.channel = channel or Channel()
        # SocialEnvironment 通过 SocialAction 读取可观察的平台状态。
        # SocialAction 本身只通过 Channel 发送带类型的请求；
        # 真正执行请求并写库的是 Platform。
        self.env = SocialEnvironment(SocialAction(agent_id, self.channel))

        # system message 是 agent 的稳定身份设定。
        # 它由 UserInfo 生成，并作为 CAMEL ChatAgent 的 system prompt。
        if user_info_template is None:
            system_message_content = self.user_info.to_system_message()
        else:
            system_message_content = self.user_info.to_custom_system_message(
                user_info_template)
        system_message = BaseMessage.make_assistant_message(
            role_name="system",
            content=system_message_content,  # system prompt
        )

        # OASIS 把平台操作暴露为 CAMEL FunctionTool。
        # available_actions 可在具体实验中收窄 agent 能调用的动作集合。
        if not available_actions:
            agent_log.info("No available actions defined, using all actions.")
            self.action_tools = self.env.action.get_openai_function_list()
        else:
            all_tools = self.env.action.get_openai_function_list()
            all_possible_actions = [tool.func.__name__ for tool in all_tools]

            for action in available_actions:
                action_name = action.value if isinstance(
                    action, ActionType) else action
                if action_name not in all_possible_actions:
                    agent_log.warning(
                        f"Action {action_name} is not supported. Supported "
                        f"actions are: {', '.join(all_possible_actions)}")
            self.action_tools = [
                tool for tool in all_tools if tool.func.__name__ in [
                    a.value if isinstance(a, ActionType) else a
                    for a in available_actions
                ]
            ]
        all_tools = (tools or []) + (self.action_tools or [])
        # 调用父类后，tool-calling 和记忆管理交给 CAMEL ChatAgent；
        # OASIS 负责准备 prompt 和社交动作工具。
        super().__init__(
            system_message=system_message,
            model=model,
            scheduling_strategy='random_model',
            tools=all_tools,
        )
        self.max_iteration = max_iteration
        self.interview_record = interview_record
        self.agent_graph = agent_graph
        self.test_prompt = (
            "\n"
            "Helen is a successful writer who usually writes popular western "
            "novels. Now, she has an idea for a new novel that could really "
            "make a big impact. If it works out, it could greatly "
            "improve her career. But if it fails, she will have spent "
            "a lot of time and effort for nothing.\n"
            "\n"
            "What do you think Helen should do?")

    async def perform_action_by_llm(self):
        r"""让 LLM 观察平台环境，并选择一个工具动作。

        运行流程：
        1. 将当前平台状态转换成文本观察。
        2. 把观察内容发送给 CAMEL ChatAgent。
        3. CAMEL 调用模型选择一个 FunctionTool。
        4. 被选中的工具通过 Channel 向 Platform 发送动作请求。
        """
        env_prompt = await self.env.to_text_prompt()
        user_msg = BaseMessage.make_user_message(
            role_name="User",
            content=(
                f"Please perform social media actions after observing the "
                f"platform environments. Notice that don't limit your "
                f"actions for example to just like the posts. "
                f"Here is your social media environment: {env_prompt}"))
        try:
            agent_log.info(
                f"Agent {self.social_agent_id} observing environment: "
                f"{env_prompt}")
            response = await self.astep(user_msg)
            for tool_call in response.info['tool_calls']:
                action_name = tool_call.tool_name
                args = tool_call.args
                agent_log.info(f"Agent {self.social_agent_id} performed "
                               f"action: {action_name} with args: {args}")
                if action_name not in ALL_SOCIAL_ACTIONS:
                    agent_log.info(
                        f"Agent {self.social_agent_id} get the result: "
                        f"{tool_call.result}")
                # 百万级 agent 实验中不在这里同步图边，避免图操作成为瓶颈。
                # self.perform_agent_graph_action(action_name, args)

                return response
        except Exception as e:
            agent_log.error(f"Agent {self.social_agent_id} error: {e}")
            return e

    async def perform_test(self):
        """
        对当前 agent 运行一次群体极化测试。

        这个方法绕过常规社交动作选择，直接向模型提一个固定问题。
        模型回答会作为实验分析结果返回，而不是作为平台动作执行。

        待办：按照 ChatAgent 的当前接口重写该函数。
        待办：统一 test 和 interview 两条流程。
        """
        # 用户向 agent 发起测试问题。
        _ = BaseMessage.make_user_message(role_name="User",
                                          content=("You are a twitter user."))
        # 测试问题不写入长期记忆。
        # self.memory.write_record(MemoryRecord(user_msg,
        #                                       OpenAIBackendRole.USER))

        openai_messages, num_tokens = self.memory.get_context()

        openai_messages = ([{
            "role":
            self.system_message.role_name,
            "content":
            self.system_message.content.split("# RESPONSE METHOD")[0],
        }] + openai_messages + [{
            "role": "user",
            "content": self.test_prompt
        }])

        agent_log.info(f"Agent {self.social_agent_id}: {openai_messages}")
        # 注意：这是临时方案。当前 CAMEL 在 stop/astep 后仍可能更新 agent 记忆，
        # 所以这里直接调用模型响应接口来避开常规 astep 流程。
        response = await self._aget_model_response(
            openai_messages=openai_messages, num_tokens=num_tokens)
        content = response.output_messages[0].content
        agent_log.info(
            f"Agent {self.social_agent_id} receive response: {content}")
        return {
            "user_id": self.social_agent_id,
            "prompt": openai_messages,
            "content": content
        }

    async def perform_interview(self, interview_prompt: str):
        """
        向 agent 提一个访谈问题，并通过 Platform 记录结果。

        与 perform_test 不同，这里还会发出 INTERVIEW 动作，
        因此平台和数据库可以把访谈结果纳入模拟记录。
        """
        # 用户向 agent 发起访谈问题。
        user_msg = BaseMessage.make_user_message(
            role_name="User", content=("You are a twitter user."))

        if self.interview_record:
            # 如果开启访谈记录，则把访谈上下文写入记忆。
            self.update_memory(message=user_msg, role=OpenAIBackendRole.SYSTEM)

        openai_messages, num_tokens = self.memory.get_context()

        openai_messages = ([{
            "role":
            self.system_message.role_name,
            "content":
            self.system_message.content.split("# RESPONSE METHOD")[0],
        }] + openai_messages + [{
            "role": "user",
            "content": interview_prompt
        }])

        agent_log.info(f"Agent {self.social_agent_id}: {openai_messages}")
        # 注意：这是临时方案。这里绕开常规 astep，直接请求模型响应。

        response = await self._aget_model_response(
            openai_messages=openai_messages, num_tokens=num_tokens)

        content = response.output_messages[0].content

        if self.interview_record:
            # 如果开启访谈记录，则把模型回答写入记忆。
            self.update_memory(message=response.output_messages[0],
                               role=OpenAIBackendRole.USER)
        agent_log.info(
            f"Agent {self.social_agent_id} receive response: {content}")

        # 通过 Channel 记录完整访谈内容，包括问题和回答。
        interview_data = {"prompt": interview_prompt, "response": content}
        result = await self.env.action.perform_action(
            interview_data, ActionType.INTERVIEW.value)

        # 返回模型回答和平台记录结果的组合信息。
        return {
            "user_id": self.social_agent_id,
            "prompt": openai_messages,
            "content": content,
            "success": result.get("success", False)
        }

    async def perform_action_by_hci(self) -> Any:
        r"""调试辅助方法：手动选择并调用一个动作。"""
        print("Please choose one function to perform:")
        function_list = self.env.action.get_openai_function_list()
        for i in range(len(function_list)):
            agent_log.info(f"Agent {self.social_agent_id} function: "
                           f"{function_list[i].func.__name__}")

        selection = int(input("Enter your choice: "))
        if not 0 <= selection < len(function_list):
            agent_log.error(f"Agent {self.social_agent_id} invalid input.")
            return
        func = function_list[selection].func

        params = inspect.signature(func).parameters
        args = []
        for param in params.values():
            while True:
                try:
                    value = input(f"Enter value for {param.name}: ")
                    args.append(value)
                    break
                except ValueError:
                    agent_log.error("Invalid input, please enter an integer.")

        result = await func(*args)
        return result

    async def perform_action_by_data(self, func_name, *args, **kwargs) -> Any:
        r"""根据实验数据确定性地执行一个社交动作。

        控制 agent 使用这个路径注入预设帖子、评论、点赞或其他动作，
        不需要让 LLM 决策。动作仍然会经过 SocialAction 和 Platform，
        因此数据库副作用与 LLM 生成动作保持一致。
        """
        func_name = func_name.value if isinstance(func_name,
                                                  ActionType) else func_name
        function_list = self.env.action.get_openai_function_list()
        for i in range(len(function_list)):
            if function_list[i].func.__name__ == func_name:
                func = function_list[i].func
                result = await func(*args, **kwargs)
                self.update_memory(message=BaseMessage.make_user_message(
                    role_name=OpenAIBackendRole.SYSTEM,
                    content=f"Agent {self.social_agent_id} performed "
                    f"{func_name} with args: {args} and kwargs: {kwargs}"
                    f"and the result is {result}"),
                                   role=OpenAIBackendRole.SYSTEM)
                agent_log.info(f"Agent {self.social_agent_id}: {result}")
                return result
        raise ValueError(f"Function {func_name} not found in the list.")

    def perform_agent_graph_action(
        self,
        action_name: str,
        arguments: dict[str, Any],
    ):
        r"""根据 follow/unfollow 动作同步 AgentGraph 中的边。
        """
        # 数据库里的 follow 表由 Platform 更新。
        # 这里负责同步可选的内存/Neo4j AgentGraph，方便实验后检查社交边。
        if "unfollow" in action_name:
            followee_id: int | None = arguments.get("followee_id", None)
            if followee_id is None:
                return
            self.agent_graph.remove_edge(self.social_agent_id, followee_id)
            agent_log.info(
                f"Agent {self.social_agent_id} unfollowed Agent {followee_id}")
        elif "follow" in action_name:
            followee_id: int | None = arguments.get("followee_id", None)
            if followee_id is None:
                return
            self.agent_graph.add_edge(self.social_agent_id, followee_id)
            agent_log.info(
                f"Agent {self.social_agent_id} followed Agent {followee_id}")

    def __str__(self) -> str:
        return (f"{self.__class__.__name__}(agent_id={self.social_agent_id}, "
                f"model_type={self.model_type.value})")
