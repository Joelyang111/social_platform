# OASIS 架构与组件说明

## 1. 总览

OASIS 是一个基于 LLM Agent 的社交平台模拟器。它通过实验脚本读取配置和真实数据，创建一批具有用户画像的 agent，让这些 agent 在模拟的 Reddit/Twitter 类社交平台中浏览、发帖、评论、点赞、转发、关注或保持沉默。所有平台状态和 agent 行为轨迹最终写入 SQLite 数据库。

整体执行链路如下：

```text
实验脚本 / YAML 配置
    ↓
创建 Clock、Channel、Platform、Database、Recommender、AgentGraph
    ↓
控制 agent 注入初始帖子、评论、商品或实验材料
    ↓
普通 agent 刷新推荐流并观察环境
    ↓
LLM 根据用户画像和观察内容选择动作
    ↓
SocialAgent 将动作请求发送到 Channel
    ↓
Platform 消费动作、执行平台规则、更新数据库
    ↓
trace / log / SQLite DB 成为实验结果
```

一句话概括：

```text
Experiment 负责调度，SocialAgent 负责决策，Model 负责推理，
Channel 负责通信，Platform 负责执行，Database 负责保存结果。
```

## 2. 顶层架构分层

OASIS 可以按运行时职责分成以下几层：

```text
Experiment Layer
    负责实验入口、配置读取、数据路径、运行轮数和参数调度

Data Layer
    提供用户画像、初始帖子、评论、商品、实验分组等输入数据

Agent Generation Layer
    把用户画像 JSON 转成 SocialAgent，并注册到 AgentGraph

SocialAgent Layer
    表示一个社交平台用户，负责观察环境并决定行为

Model Layer
    提供 LLM 推理能力，支持 OpenAI、vLLM、Ollama 等兼容模型

Action / Tool Layer
    把 LLM 决策约束成平台可执行动作

Channel Layer
    在 agent 和 platform 之间传递动作请求与响应

Platform Layer
    模拟社交平台服务端，执行动作、维护状态、写入数据库

Recommender Layer
    维护推荐缓存，决定每个 agent 刷新时看到哪些帖子

Clock Layer
    提供模拟时间，将真实运行时间映射成平台时间

Database / Log Layer
    保存用户、帖子、评论、互动和行为轨迹
```

## 3. 核心执行流

普通 Reddit 实验的执行流程如下：

```text
1. 实验脚本读取 YAML 配置
2. 创建 Clock、Channel、Platform
3. 启动 Platform 后台任务
4. 创建 control agent
5. 从 user_data JSON 创建普通 SocialAgent
6. control agent 注入初始帖子或实验材料
7. Platform 更新推荐表
8. 按 activate_prob 随机激活一部分普通 agent
9. 被激活的 agent refresh 并观察推荐流
10. LLM 根据用户画像和推荐内容选择动作
11. agent 通过 Channel 发送动作请求
12. Platform 执行动作并写入 SQLite DB
13. 重复多个 timestep
14. 结束模拟，输出 DB、trace 和 log
```

对应的组件交互可以理解为：

```text
Simulation Script
    ├── 创建 Platform
    ├── 创建 AgentGraph
    ├── 加载用户和帖子数据
    └── 调度 timestep

AgentGraph
    └── 管理多个 SocialAgent

SocialAgent
    ├── 观察 Platform 返回的环境
    ├── 调用 Model 生成动作
    └── 通过 Channel 提交动作

Channel
    └── 转发 agent 请求与 platform 响应

Platform
    ├── 执行动作
    ├── 更新推荐表
    ├── 更新数据库
    └── 记录 trace
```

## 4. Experiment 层

Experiment 层是实验入口，决定“跑什么实验、用什么数据、多少 agent、跑几轮、允许哪些动作”。

典型位置：

```text
oasis/examples/
oasis/examples/experiment/
```

常见运行方式：

```bash
python xxx_simulation.py --config_path xxx.yaml
```

YAML 配置通常分成三部分：

```yaml
data:
  user_path: 用户画像数据路径
  pair_path: 初始帖子或评论数据路径
  db_path: 输出数据库路径

simulation:
  recsys_type: 推荐系统类型
  num_timesteps: 模拟轮数
  round_post_num: 每轮注入多少条帖子
  activate_prob: 每个 agent 被激活的概率
  available_actions: agent 可执行动作列表

inference:
  model_type: LLM 名称
  server_url: 推理服务地址
  is_openai_model: 是否使用 OpenAI 模型
```

主要职责：

```text
读取配置
创建平台组件
加载输入数据
创建 agent
控制 timestep 循环
触发推荐系统更新
触发 agent 行动
结束平台任务
```

Experiment 层不直接实现社交平台规则，也不直接做 LLM 决策。它主要负责把各组件组装起来并按实验逻辑调度。

## 5. Data 层

Data 层提供实验输入。

常见数据包括：

```text
data/reddit/user_data_36.json
data/reddit/counterfactual_36.json
data/reddit/RS-RC-pairs.json
data/emall/product.json
```

用户画像数据通常包含：

```text
user_profile
age
gender
country
mbti
兴趣
职业
背景描述
```

帖子或评论数据通常包含：

```text
title
selftext
body
group
up / down / control 分组
```

电商实验数据通常包含：

```text
product_id
product_name
description
price
```

这些数据不会自己驱动模拟。它们由 Experiment 层读取，再交给 agent 生成器或 control agent 使用。

## 6. Agent 生成层

Agent 生成层负责把输入数据转换为可运行的 SocialAgent。

典型接口：

```python
gen_control_agents_with_data(...)
generate_reddit_agents(...)
generate_twitter_agents(...)
```

主要职责：

```text
读取用户画像 JSON
解析用户 profile、mbti、age、gender、country 等字段
创建 SocialAgent 实例
给每个 agent 分配 user_id
把 agent 注册到 AgentGraph
建立 agent_id 和平台 user_id 的映射
```

这里会创建两类 agent：

```text
control agent
    实验操控用户，用于确定性地注入帖子、评论、商品或初始互动。

普通 agent
    模拟真实用户，由 LLM 根据画像和环境决定行为。
```

control agent 通常不依赖 LLM 决策，而是通过 `perform_action_by_data(...)` 执行预设动作。普通 agent 通常通过 `perform_action_by_llm()` 执行动作。

## 7. SocialAgent 层

SocialAgent 是 OASIS 里的用户智能体。一个 SocialAgent 对应社交平台中的一个用户。

它的输入包括：

```text
用户画像
可用动作列表
当前推荐流
搜索结果
群组消息
LLM model
平台返回的观察结果
```

它的输出是一个平台动作，例如：

```text
create_comment
like_post
dislike_comment
follow
mute
repost
quote_post
refresh
do_nothing
```

核心接口有两个：

```python
perform_action_by_data(...)
```

用于确定性执行动作，常见于 control agent。例如：

```python
await agent.perform_action_by_data(
    "create_post",
    content="This is an initial post."
)
```

```python
perform_action_by_llm()
```

用于让普通 agent 自动决策。它会先观察环境，再调用 LLM 选择工具动作。例如：

```python
await agent.perform_action_by_llm()
```

SocialAgent 不直接修改数据库。它只负责生成动作请求，并通过 Channel 提交给 Platform。

## 8. Model 层

Model 层给 SocialAgent 提供 LLM 推理能力。

OASIS 原始代码主要面向 OpenAI 或 vLLM。当前本地化版本加入了默认本地 LLM 接口：

```python
oasis.create_default_model()
```

默认配置逻辑：

```text
model platform: Ollama / OpenAI-compatible endpoint
model type: qwen2.5:14b
base url: http://localhost:11434/v1
temperature: 0
```

可通过环境变量覆盖：

```bash
export OASIS_MODEL_PLATFORM=OLLAMA
export OASIS_MODEL_TYPE=qwen2.5:14b
export OASIS_MODEL_BASE_URL=http://localhost:11434/v1
```

Model 层的边界很清楚：

```text
它只负责推理，不知道数据库结构。
它只返回模型响应，不直接执行平台动作。
它由 SocialAgent 调用，并通过 tool/action 机制约束输出。
```

## 9. Action / Tool 层

Action / Tool 层定义 agent 能做什么。它把 LLM 的自然语言意图约束成平台能识别的动作和参数。

常见 Reddit 动作：

```text
create_post
create_comment
like_post
dislike_post
like_comment
dislike_comment
repost
quote_post
follow
mute
search_posts
search_user
trend
refresh
do_nothing
```

典型调用方式：

```python
await agent.perform_action_by_data(
    "create_comment",
    post_id=3,
    content="I agree with this point."
)
```

```python
await agent.perform_action_by_data(
    "like_post",
    post_id=1
)
```

LLM 自动决策时，SocialAgent 会把可用 action 注册为工具，模型选择某个工具并生成参数，然后由 SocialAgent 转成平台请求。

这一层的作用是：

```text
限制 agent 行为边界
约束 LLM 输出格式
把自然语言决策转换成结构化动作
避免 LLM 直接操作数据库
```

## 10. Channel 层

Channel 是 agent 和 platform 之间的异步消息通道。

可以理解为：

```text
Agent
    ↓ 发送动作请求
Channel
    ↓ 转交请求
Platform
    ↓ 返回执行结果
Channel
    ↓ 转回响应
Agent
```

Channel 的价值是解耦：

```text
SocialAgent 不需要知道 Platform 如何执行动作。
Platform 不需要直接调用某个 agent。
所有动作都通过统一通道传递。
```

核心接口概念：

```python
channel.write_to_receive_queue(...)
channel.read_from_receive_queue(...)
channel.write_to_send_queue(...)
channel.read_from_send_queue(...)
```

实际使用时，SocialAgent 会把动作请求写入 Channel，Platform 的后台任务持续监听 Channel 并处理请求。

## 11. Platform 层

Platform 是 OASIS 的社交平台内核，相当于服务端。

创建方式通常类似：

```python
infra = Platform(
    db_path,
    channel,
    clock,
    start_time,
    recsys_type="reddit",
    allow_self_rating=False,
    show_score=True,
    max_rec_post_len=50,
    refresh_rec_post_count=5,
)
```

启动方式：

```python
platform_task = asyncio.create_task(infra.running())
```

主要职责：

```text
创建用户
创建帖子
创建评论
点赞和点踩
关注和屏蔽
转发和引用帖子
搜索帖子和用户
刷新推荐流
更新推荐缓存
记录 trace
写入 SQLite 数据库
```

Platform 是唯一真正改变平台状态的组件。agent 只能提出动作请求，最终是否成功、如何写库、如何更新推荐，都由 Platform 决定。

## 12. Recommender 层

Recommender 层负责决定每个 agent 能看到什么内容。

典型流程：

```text
Platform 中已有帖子、评论和互动
    ↓
update_rec_table()
    ↓
为用户生成推荐缓存
    ↓
agent 执行 refresh
    ↓
agent 看到推荐流
    ↓
LLM 根据推荐流决定动作
```

常见配置参数：

```yaml
recsys_type: reddit
max_rec_post_len: 50
refresh_rec_post_count: 5
show_score: true
allow_self_rating: false
```

推荐系统不负责 LLM 决策。它只影响 agent 的观察内容，因此间接影响 agent 后续行为。

## 13. Clock 层

Clock 层负责模拟时间。

典型创建方式：

```python
clock = Clock(k=clock_factor)
```

`clock_factor` 用来控制模拟时间相对真实时间的流速。Platform 写入数据库时，会使用 Clock 生成 `created_at`。

它的作用是：

```text
让模拟时间和真实运行时间分离
保证帖子、评论、trace 有模拟时间戳
支持多 timestep 实验中的时间推进
```

## 14. Database / Log 层

OASIS 的核心输出是 SQLite `.db` 文件。

常见数据库表：

```text
user
    用户和 agent 信息

post
    帖子、转发、quote post

comment
    评论

like
    点赞记录

dislike
    点踩记录

follow
    关注关系

mute
    屏蔽关系

trace
    agent 行为轨迹

rec_*
    推荐缓存和推荐结果

product
    电商实验中的商品信息
```

其中最重要的是 `trace` 表。它记录每个 agent 在什么时间执行了什么动作：

```text
user_id
created_at
action
info
```

例如：

```text
user_id = 27
action = create_comment
info = {"post_id": 3, "content": "..."}
```

运行日志通常写入：

```text
log/social-*.log
```

部分实验还会额外输出：

```text
exp_info.json
```

但默认最重要的产物仍然是 `.db`。

## 15. 组件边界总结

下面是各组件的职责边界：

```text
Experiment
    负责配置和调度，不负责平台规则。

Data
    负责提供输入数据，不负责执行模拟。

Agent Generator
    负责创建 agent，不负责 agent 后续行为。

SocialAgent
    负责观察和决策，不直接改数据库。

Model
    负责 LLM 推理，不知道平台数据库结构。

Action / Tool
    负责定义可执行动作和参数格式。

Channel
    负责传递动作请求和响应。

Platform
    负责执行动作、维护状态、写数据库。

Recommender
    负责生成推荐流，不负责 agent 怎么反应。

Clock
    负责模拟时间，不负责业务逻辑。

Database / Log
    负责保存结果，不负责决策。
```

## 16. 推荐读代码顺序

如果要解释或阅读 OASIS 架构，不建议从所有文件逐个看。推荐按这条主线：

```text
examples/experiment/.../xxx_simulation.py
    ↓
oasis/social_agent/agents_generator.py
    ↓
oasis/social_agent/agent.py
    ↓
oasis/social_platform/channel.py
    ↓
oasis/social_platform/platform.py
    ↓
oasis/social_platform/typing.py
    ↓
SQLite 数据库表和 trace 输出
```

这条线对应完整运行路径：

```text
实验配置
    ↓
agent 创建
    ↓
agent 观察环境
    ↓
LLM 选择动作
    ↓
Channel 转发请求
    ↓
Platform 执行动作
    ↓
Database 保存结果
```

掌握这条主线后，其他模块基本都可以归入三个问题：

```text
agent 看到了什么？
agent 能做什么？
platform 如何记录这些行为？
```

## 17. 本地 LLM 运行时的组件关系

当前本地 LLM 版本中，默认运行关系如下：

```text
SocialAgent
    ↓
oasis.create_default_model()
    ↓
CAMEL ModelFactory
    ↓
Ollama OpenAI-compatible API
    ↓
qwen2.5:14b
```

也就是说，OASIS 上层组件不需要关心模型具体来自哪里。只要返回的是 CAMEL 兼容的 model 对象，SocialAgent 就能用它进行 tool-calling 决策。

本地运行常用命令示例：

```bash
cd /home/yangj/超大规模传播平台/oasis

export OASIS_MODEL_TYPE=qwen2.5:14b
export OASIS_MODEL_BASE_URL=http://localhost:11434/v1

.venv/bin/python examples/reddit_simulation_local.py
```

结果会写入脚本指定的 SQLite 数据库，并可从 `post`、`comment`、`like`、`dislike`、`trace` 等表中分析模拟行为。

