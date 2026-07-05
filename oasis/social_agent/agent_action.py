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
"""可被工具调用的社交动作集合。

SocialAction 是 CAMEL tool-calling 与 OASIS Platform 之间的适配层。
每个公开的 async 方法都代表一种平台能力，例如发帖、评论点赞、关注用户、
购买商品等。

重要边界：这些方法不直接更新 SQLite。它们只打包动作载荷，通过 Channel
发送给 Platform，并等待 Platform 返回执行结果。
"""

from typing import Any

from camel.toolkits import FunctionTool

from oasis.social_platform.channel import Channel
from oasis.social_platform.typing import ActionType


class SocialAction:
    r"""绑定到单个社交 agent 的轻量动作代理。

    ``agent_id`` 标识动作执行者；``channel`` 负责把动作请求送到 Platform。
    """

    def __init__(self, agent_id: int, channel: Channel):
        self.agent_id = agent_id
        self.channel = channel

    def get_openai_function_list(self) -> list[FunctionTool]:
        r"""把 OASIS 平台动作暴露为 CAMEL FunctionTool。

        CAMEL/OpenAI 风格的工具调用依赖函数签名和 docstring。
        这里把方法包装成工具，使 LLM 选择结构化动作，而不是输出自由文本。
        """
        return [
            FunctionTool(func) for func in [
                self.create_post,
                self.like_post,
                self.repost,
                self.quote_post,
                self.unlike_post,
                self.dislike_post,
                self.undo_dislike_post,
                self.search_posts,
                self.search_user,
                self.trend,
                self.refresh,
                self.do_nothing,
                self.create_comment,
                self.like_comment,
                self.dislike_comment,
                self.unlike_comment,
                self.undo_dislike_comment,
                self.follow,
                self.unfollow,
                self.mute,
                self.unmute,
                self.purchase_product,
                self.interview,
                self.report_post,
                self.join_group,
                self.leave_group,
                self.send_to_group,
                self.create_group,
                self.listen_from_group,
            ]
        ]

    async def perform_action(self, message: Any, type: str):
        r"""向 Platform 发送一个带类型的动作请求，并等待执行结果。"""
        message_id = await self.channel.write_to_receive_queue(
            (self.agent_id, message, type))
        response = await self.channel.read_from_send_queue(message_id)
        return response[2]

    async def sign_up(self, user_name: str, name: str, bio: str):
        r"""使用用户名、姓名和简介注册一个新平台用户。

        参数：
            user_name: 新用户的用户名。
            name: 新用户的展示姓名。
            bio: 新用户简介。

        返回：
            dict: 成功时包含 ``success`` 和新建的 ``user_id``。
        """

        # 调试注册动作时，可在这里打印 agent_id、用户名、姓名和简介。
        user_message = (user_name, name, bio)
        return await self.perform_action(user_message, ActionType.SIGNUP.value)

    async def refresh(self):
        r"""刷新推荐流，获取当前 agent 可见的帖子列表。

        返回：
            dict: 成功时包含 ``success`` 和 ``posts``。``posts`` 中每项通常
            包含 post_id、user_id、content、created_at、score/num_likes 等字段。
        """
        return await self.perform_action(None, ActionType.REFRESH.value)

    async def do_nothing(self):
        """不执行任何社交动作。

        返回：
            dict: 通常包含 ``success``，表示平台已记录该空动作。
        """
        return await self.perform_action(None, ActionType.DO_NOTHING.value)

    async def create_post(self, content: str):
        r"""创建一条新帖子。

        参数：
            content: 帖子正文。

        返回：
            dict: 成功时包含 ``success`` 和新建的 ``post_id``。
        """
        return await self.perform_action(content, ActionType.CREATE_POST.value)

    async def repost(self, post_id: int):
        r"""转发指定帖子。

        参数：
            post_id: 要转发的帖子 ID。

        返回：
            dict: 成功时包含 ``success`` 和新建转发帖的 ``post_id``。
        """
        return await self.perform_action(post_id, ActionType.REPOST.value)

    async def quote_post(self, post_id: int, quote_content: str):
        r"""引用指定帖子，并附加引用内容。

        参数：
            post_id: 被引用的帖子 ID。
            quote_content: 引用时附加的评论内容。

        返回：
            dict: 成功时包含 ``success`` 和新建引用帖的 ``post_id``。
        """
        quote_message = (post_id, quote_content)
        return await self.perform_action(quote_message, ActionType.QUOTE_POST)

    async def like_post(self, post_id: int):
        r"""给指定帖子点赞。

        参数：
            post_id: 要点赞的帖子 ID。

        返回：
            dict: 成功时包含 ``success`` 和新建的 ``like_id``。
        """
        return await self.perform_action(post_id, ActionType.LIKE_POST.value)

    async def unlike_post(self, post_id: int):
        """取消对指定帖子的点赞。

        参数：
            post_id: 要取消点赞的帖子 ID。

        返回：
            dict: 成功时包含 ``success`` 和被移除的 ``like_id``。
        """
        return await self.perform_action(post_id, ActionType.UNLIKE_POST.value)

    async def dislike_post(self, post_id: int):
        r"""给指定帖子点踩。

        参数：
            post_id: 要点踩的帖子 ID。

        返回：
            dict: 成功时包含 ``success`` 和新建的 ``dislike_id``。
        """
        return await self.perform_action(post_id,
                                         ActionType.DISLIKE_POST.value)

    async def undo_dislike_post(self, post_id: int):
        """取消对指定帖子的点踩。

        参数：
            post_id: 要取消点踩的帖子 ID。

        返回：
            dict: 成功时包含 ``success`` 和被移除的 ``dislike_id``。
        """
        return await self.perform_action(post_id,
                                         ActionType.UNDO_DISLIKE_POST.value)

    async def search_posts(self, query: str):
        r"""根据查询字符串搜索帖子。

        参数：
            query: 搜索关键词，可匹配帖子内容、帖子 ID 或用户 ID。

        返回：
            dict: 成功时包含 ``success`` 和匹配到的 ``posts`` 列表。
        """
        return await self.perform_action(query, ActionType.SEARCH_POSTS.value)

    async def search_user(self, query: str):
        r"""根据查询字符串搜索用户。

        参数：
            query: 搜索关键词，可匹配用户名、展示姓名、简介或用户 ID。

        返回：
            dict: 成功时包含 ``success`` 和匹配到的 ``users`` 列表。
        """
        return await self.perform_action(query, ActionType.SEARCH_USER.value)

    async def follow(self, followee_id: int):
        r"""关注指定用户。

        参数：
            followee_id: 被关注用户的 user_id。

        返回：
            dict: 成功时包含 ``success`` 和新建的 ``follow_id``。
        """
        return await self.perform_action(followee_id, ActionType.FOLLOW.value)

    async def unfollow(self, followee_id: int):
        r"""取消关注指定用户。

        参数：
            followee_id: 被取消关注用户的 user_id。

        返回：
            dict: 成功时包含 ``success`` 和被移除的 ``follow_id``。
        """
        return await self.perform_action(followee_id,
                                         ActionType.UNFOLLOW.value)

    async def mute(self, mutee_id: int):
        r"""屏蔽指定用户。

        参数：
            mutee_id: 要屏蔽的用户 ID。

        返回：
            dict: 成功时包含 ``success`` 和相关屏蔽记录信息。
        """
        return await self.perform_action(mutee_id, ActionType.MUTE.value)

    async def unmute(self, mutee_id: int):
        r"""取消屏蔽指定用户。

        参数：
            mutee_id: 要取消屏蔽的用户 ID。

        返回：
            dict: 成功时包含 ``success`` 和相关取消屏蔽记录信息。
        """
        return await self.perform_action(mutee_id, ActionType.UNMUTE.value)

    async def trend(self):
        r"""获取当前平台的热门帖子。

        返回：
            dict: 成功时包含 ``success`` 和热门 ``posts`` 列表。
        """
        return await self.perform_action(None, ActionType.TREND.value)

    async def create_comment(self, post_id: int, content: str):
        r"""在指定帖子下创建评论。

        参数：
            post_id: 要评论的帖子 ID。
            content: 评论正文。

        返回：
            dict: 成功时包含 ``success`` 和新建的 ``comment_id``。
        """
        comment_message = (post_id, content)
        return await self.perform_action(comment_message,
                                         ActionType.CREATE_COMMENT.value)

    async def like_comment(self, comment_id: int):
        r"""给指定评论点赞。

        参数：
            comment_id: 要点赞的评论 ID。

        返回：
            dict: 成功时包含 ``success`` 和新建的评论点赞记录 ID。
        """
        return await self.perform_action(comment_id,
                                         ActionType.LIKE_COMMENT.value)

    async def unlike_comment(self, comment_id: int):
        """取消对指定评论的点赞。

        参数：
            comment_id: 要取消点赞的评论 ID。

        返回：
            dict: 成功时包含 ``success`` 和被移除的点赞记录 ID。
        """
        return await self.perform_action(comment_id,
                                         ActionType.UNLIKE_COMMENT.value)

    async def dislike_comment(self, comment_id: int):
        r"""给指定评论点踩。

        参数：
            comment_id: 要点踩的评论 ID。

        返回：
            dict: 成功时包含 ``success`` 和新建的评论点踩记录 ID。
        """
        return await self.perform_action(comment_id,
                                         ActionType.DISLIKE_COMMENT.value)

    async def undo_dislike_comment(self, comment_id: int):
        """取消对指定评论的点踩。

        参数：
            comment_id: 要取消点踩的评论 ID。

        返回：
            dict: 成功时包含 ``success`` 和被移除的点踩记录 ID。
        """
        return await self.perform_action(comment_id,
                                         ActionType.UNDO_DISLIKE_COMMENT.value)

    async def purchase_product(self, product_name: str, purchase_num: int):
        r"""购买指定商品。

        参数：
            product_name: 要购买的商品名。
            purchase_num: 购买数量。

        返回：
            dict: 包含 ``success``，表示购买是否成功。
        """
        purchase_message = (product_name, purchase_num)
        return await self.perform_action(purchase_message,
                                         ActionType.PURCHASE_PRODUCT.value)

    async def interview(self, prompt: str):
        r"""使用指定问题访谈 agent。

        参数：
            prompt: 访谈问题或提示词。

        返回：
            dict: 成功时包含 ``success`` 和用于追踪的 ``interview_id``。
        """
        return await self.perform_action(prompt, ActionType.INTERVIEW.value)

    async def report_post(self, post_id: int, report_reason: str):
        r"""举报指定帖子并给出原因。

        参数：
            post_id: 要举报的帖子 ID。
            report_reason: 举报原因。

        返回：
            dict: 成功时包含 ``success`` 和新建的 ``report_id``。
        """
        report_message = (post_id, report_reason)
        return await self.perform_action(report_message,
                                         ActionType.REPORT_POST.value)

    async def create_group(self, group_name: str):
        r"""在平台上创建新群组。

        参数：
            group_name: 要创建的群组名。

        返回：
            dict: 平台响应，成功时通常包含 ``group_id``。
        """
        return await self.perform_action(group_name,
                                         ActionType.CREATE_GROUP.value)

    async def join_group(self, group_id: int):
        r"""加入指定群组。

        参数：
            group_id: 要加入的群组 ID。

        返回：
            dict: 平台响应，包含 ``success``。
        """
        return await self.perform_action(group_id, ActionType.JOIN_GROUP.value)

    async def leave_group(self, group_id: int):
        r"""离开指定群组。

        参数：
            group_id: 要离开的群组 ID。

        返回：
            dict: 平台响应，包含 ``success``。
        """
        return await self.perform_action(group_id,
                                         ActionType.LEAVE_GROUP.value)

    async def send_to_group(self, group_id: int, message: str):
        r"""向指定群组发送消息。

        参数：
            group_id: 目标群组 ID。
            message: 要发送的消息内容。

        返回：
            dict: 平台响应，成功时通常包含 ``message_id``。
        """
        return await self.perform_action((group_id, message),
                                         ActionType.SEND_TO_GROUP.value)

    async def listen_from_group(self):
        r"""读取当前 agent 可见的群组消息。"""
        return await self.perform_action(self.agent_id,
                                         ActionType.LISTEN_FROM_GROUP.value)
