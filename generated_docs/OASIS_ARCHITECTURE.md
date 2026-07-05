# OASIS 代码架构梳理

## 本地安装状态

- 论文已下载到 `papers/`：
  - `OASIS_Open_Agent_Social_Interaction_Simulations_with_One_Million_Agents_arXiv_2411.11581.pdf`
  - `Modeling_Earth_Scale_Human_Like_Societies_with_One_Billion_Agents_arXiv_2506.12078.pdf`
- 源码在 `oasis/`，基础提交：`064a332`，当前已加入本地 LLM 默认运行改造。
- 虚拟环境在 `oasis/.venv/`，Python 3.11，`camel-oasis==0.2.5` editable。
- Torch 使用 CPU 版 `2.11.0+cpu`，避免无关 CUDA 依赖。
- 默认 LLM 现在是本地 Ollama：`qwen2.5:14b`，OpenAI API key 不再是默认必需项。

常用命令：

```bash
cd /home/yangj/超大规模传播平台
source oasis/.venv/bin/activate
python oasis_manual_smoke.py
cd oasis && python examples/reddit_simulation_local.py
```

本地 LLM 默认配置：

```bash
export OASIS_MODEL_PLATFORM=ollama
export OASIS_MODEL_TYPE=qwen2.5:14b
export OASIS_MODEL_BASE_URL=http://localhost:11434/v1
export OASIS_MODEL_MAX_TOKENS=2048
```

这些变量都是可选的；不设置时 OASIS 会自动按上面的默认值创建本地模型。

已验证：

- `python oasis_manual_smoke.py`：无真实 LLM 的通道/数据库 smoke test 通过。
- `python examples/reddit_simulation_local.py`：使用 `data/reddit/user_data_36.json` 真实画像、Ollama `qwen2.5:14b`、2 个 LLM agent 跑通；最新结果为 `user=36`、`post=1`、`comment=2`、`trace=41`。

## 顶层分层

OASIS 主要分为六层：

1. `oasis.models`：模型入口层，默认创建本地 OpenAI-compatible LLM，目前默认 Ollama。
2. `oasis.environment`：仿真调度层，负责 `reset`、`step`、`close` 生命周期。
3. `oasis.social_agent`：agent 层，包装 CAMEL `ChatAgent`，维护 agent 图和可执行动作工具。
4. `oasis.social_platform`：平台层，提供 Twitter/Reddit 风格平台状态、SQLite 数据库、推荐系统和动作处理。
5. `oasis.clock`：仿真时间层，用于把真实时间映射到平台时间或 time step。
6. `examples/`、`data/`、`generator/`、`visualization/`、`test/`：实验入口、样例数据、用户生成、结果分析和测试。

公开 API 从 `oasis/__init__.py` 导出：

- `oasis.create_default_model(...)`
- `oasis.make(...)`
- `AgentGraph`
- `SocialAgent`
- `UserInfo`
- `ActionType`
- `DefaultPlatformType`
- `ManualAction`
- `LLMAction`
- `generate_reddit_agent_graph(...)`
- `generate_twitter_agent_graph(...)`
- `print_db_contents(...)`

## 核心执行流

```mermaid
flowchart TD
    A["examples or user script"] --> B["model=None or oasis.create_default_model()"]
    B --> C["Ollama/vLLM/LMStudio/OpenAI-compatible backend"]
    A --> D["AgentGraph + SocialAgent"]
    C --> D
    D --> E["oasis.make(...) -> OasisEnv"]
    E --> F["env.reset()"]
    F --> G["Platform.running() background task"]
    F --> H["generate_custom_agents(): sign_up agents"]
    E --> I["env.step(actions)"]
    I --> J["Platform.update_rec_table()"]
    I --> K["ManualAction or LLMAction"]
    K --> L["SocialAgent.perform_action_by_data() / perform_action_by_llm()"]
    L --> M["SocialEnvironment.to_text_prompt()"]
    L --> N["SocialAction tool method"]
    N --> O["Channel receive_queue"]
    O --> P["Platform.<action>()"]
    P --> Q["PlatformUtils + SQLite tables"]
    Q --> R["Channel send_dict response"]
    E --> S["env.close(): EXIT action, close db"]
```

## 项目结构与接口树

说明：下面覆盖源码、配置、schema、示例、测试、数据和资产。`.git/`、`.venv/`、`__pycache__/`、`log/` 属于运行/环境产物，不作为项目接口展开。

```text
超大规模传播平台/
├── OASIS_ARCHITECTURE.md
│   组件：本文件。作用：OASIS 架构、接口和本地 LLM 验证说明。接口：Markdown 文档。
├── Oasis_Architecture.md
│   组件：兼容文件名入口。作用：指向同一份架构说明。接口：Markdown 文档。
├── oasis_manual_smoke.py
│   组件：本地 smoke test。作用：使用 CAMEL StubModel 验证环境、Channel、SQLite 写入。接口：`python oasis_manual_smoke.py`。
├── papers/
│   ├── OASIS_...2411.11581.pdf
│   │   组件：OASIS 论文。作用：百万 agent 社交仿真方法来源。接口：PDF。
│   └── Modeling_Earth_Scale_...2506.12078.pdf
│       组件：Earth-scale society 论文。作用：十亿 agent 社会建模参考。接口：PDF。
└── oasis/
    ├── README.md
    │   组件：项目说明。作用：安装、Quick Start、论文/数据链接。接口：Markdown。
    ├── pyproject.toml
    │   组件：Python 包配置。作用：声明 `camel-oasis==0.2.5`、依赖、Python `>=3.10,<3.12`。接口：Poetry build metadata。
    ├── poetry.lock
    │   组件：锁文件。作用：固定 Poetry 解析依赖。接口：Poetry。
    ├── LICENSE
    │   组件：许可证。作用：Apache 2.0 授权。接口：文本。
    ├── CONTRIBUTING.md
    │   组件：贡献指南。作用：贡献流程说明。接口：Markdown。
    ├── deploy.py
    │   组件：发布脚本。作用：部署/发布辅助。接口：命令行 Python。
    ├── .gitignore
    │   组件：Git 忽略规则。作用：排除缓存、环境、产物。接口：Git。
    ├── .pre-commit-config.yaml
    │   组件：pre-commit 配置。作用：代码格式/检查钩子。接口：pre-commit。
    ├── .container/
    │   ├── .env.example
    │   │   组件：容器环境示例。作用：给 Docker compose 提供环境变量模板。接口：env 文件。
    │   ├── Dockerfile
    │   │   组件：容器镜像定义。作用：构建 OASIS 运行镜像。接口：Docker。
    │   ├── docker-compose.yaml
    │   │   组件：编排配置。作用：启动容器环境。接口：Docker Compose。
    │   └── README.md
    │       组件：容器说明。作用：介绍容器启动方式。接口：Markdown。
    ├── .github/
    │   ├── ISSUE_TEMPLATE/
    │   │   ├── bug_report.yml
    │   │   ├── discussions.yml
    │   │   ├── feature_request.yml
    │   │   └── questions.yml
    │   │       组件：GitHub issue 模板。作用：规范问题/讨论/需求提交。接口：GitHub Forms。
    │   ├── PULL_REQUEST_TEMPLATE.md
    │   │   组件：PR 模板。作用：规范合并请求说明。接口：GitHub Markdown。
    │   └── workflows/python-app.yml
    │       组件：CI 工作流。作用：Python 检查/测试。接口：GitHub Actions。
    ├── assets/
    │   ├── banner.png, intro.png, intro-new-logo.png, logo.jpg
    │   │   组件：品牌/首页图片。作用：README 和文档展示。接口：图片资源。
    │   ├── demo_preview.png, long_demo_preview.png, oasis_introduction.mp4
    │   │   组件：演示素材。作用：项目演示。接口：图片/视频资源。
    │   ├── research_simulation.png, interaction.png, content_creation.png, prediction.png, tutorial.png
    │   │   组件：功能说明图。作用：展示研究、交互、内容创作、预测、教程。接口：图片资源。
    │   └── camel_wechat.png, wechat.JPG, wechatgroup.png, star.gif, starhistory.png
    │       组件：社区/徽章素材。作用：社区入口和 star 展示。接口：图片资源。
    ├── data/
    │   ├── emall/product.json
    │   │   组件：电商商品数据。作用：`purchase_product` 示例数据。接口：JSON。
    │   ├── reddit/user_data_36.json
    │   │   组件：Reddit 真实画像样例。作用：`generate_reddit_agent_graph` 输入。接口：JSON list，字段含 `username`、`bio`、`persona`、`mbti`、`gender`、`age`、`country`。
    │   ├── reddit/counterfactual_36.json
    │   │   组件：Reddit 反事实画像样例。作用：反事实实验输入。接口：JSON。
    │   ├── twitter_dataset/all_topics.csv
    │   │   组件：话题索引数据。作用：Twitter 实验主题输入。接口：CSV。
    │   ├── twitter_dataset/anonymous_topic_200_1h/False_Business_0.csv
    │   │   组件：Twitter 用户/传播样例。作用：`generate_twitter_agent_graph` 输入。接口：CSV，字段含 `username`、`description`、`user_char`、关注和历史推文列。
    │   ├── twitter_dataset/group_polarization/197_baoshou.csv, 197_progressive.csv
    │   │   组件：群体极化数据。作用：极化实验输入。接口：CSV。
    │   ├── twitter_dataset/real_world_prop_data/**.pkl
    │   │   组件：真实传播统计。作用：与仿真结果对齐分析。接口：pickle，按 `depth`、`max_breadth`、`scale` 组织。
    │   ├── manual_smoke.db
    │   │   组件：smoke test 产物。作用：验证手动动作链路。接口：SQLite。
    │   └── reddit_simulation_local.db
    │       组件：本地 LLM 验证产物。作用：真实画像 local LLM 仿真结果。接口：SQLite。
    ├── docs/
    │   ├── docs.json
    │   │   组件：Mintlify 导航配置。作用：组织文档站。接口：Mintlify JSON。
    │   ├── README.md, introduction.mdx, overview.mdx, development.mdx, quickstart.mdx
    │   │   组件：文档首页/快速开始/开发文档。作用：用户入口。接口：MDX/Markdown。
    │   ├── api-reference/introduction.mdx, api-reference/openapi.json, api-reference/endpoint/{create,delete,get,webhook}.mdx
    │   │   组件：API 文档占位/示例。作用：Mintlify API reference。接口：OpenAPI JSON + MDX。
    │   ├── cookbooks/*.mdx
    │   │   组件：食谱文档。作用：自定义 prompt、Reddit/Twitter、搜索、sympy、误报、访谈教程。接口：MDX。
    │   ├── essentials/*.mdx, snippets/snippet-intro.mdx
    │   │   组件：Mintlify starter 文档。作用：站点组件/复用片段说明。接口：MDX。
    │   ├── key_modules/{actions,agent_graph,environments,models,platform,recommendation_system,social_agent,toolkits}.mdx
    │   │   组件：关键模块文档。作用：解释动作、图、环境、模型、平台、推荐、agent、工具。接口：MDX。
    │   ├── simulation/{simulation,simulation_settings}.mdx
    │   │   组件：仿真配置文档。作用：说明参数和运行设置。接口：MDX。
    │   ├── user_generation/generation.mdx, visualization/visualization.mdx
    │   │   组件：用户生成和可视化文档。作用：实验数据生成/结果展示教程。接口：MDX。
    │   ├── images/*.png
    │   │   组件：文档图片。作用：文档页面展示。接口：图片资源。
    │   ├── logo/{normal_logo.svg,white_logo.svg}
    │   │   组件：文档 logo。作用：站点品牌。接口：SVG。
    │   └── favicon.svg
    │       组件：站点图标。作用：浏览器图标。接口：SVG。
    ├── examples/
    │   ├── __init__.py
    │   │   组件：示例包标记。作用：允许作为 Python 包导入。接口：无。
    │   ├── quick_start.py
    │   │   组件：快速开始示例。作用：两 agent Reddit 仿真，默认本地 LLM。接口：`async main()`。
    │   ├── reddit_simulation_local.py
    │   │   组件：本地 LLM 真实数据示例。作用：用 `user_data_36.json` + Ollama 跑 LLMAction。接口：`async main()`。
    │   ├── reddit_simulation_openai.py, twitter_simulation_openai.py, twitter_simulation_vllm.py
    │   │   组件：平台仿真示例。作用：OpenAI/vLLM 路径演示。接口：`async main()`。
    │   ├── custom_platform_simulation.py, custom_prompt_simulation.py, different_model_simulation.py
    │   │   组件：扩展示例。作用：自定义平台、自定义 prompt、多模型。接口：`async main()`。
    │   ├── group_chat_simulation.py, group_chat_simulation_oai.py
    │   │   组件：群聊示例。作用：测试 group action。接口：`async main()`。
    │   ├── search_tools_simulation.py, sympy_tools_simulation.py
    │   │   组件：工具增强示例。作用：搜索和数学工具接入 agent。接口：`async main()`。
    │   ├── twitter_interview.py, twitter_misinforeport.py
    │   │   组件：访谈/举报示例。作用：interview 和 report action 演示。接口：`async main()`。
    │   └── experiment/
    │       ├── README.md, __init__.py, utils.py, user_generation_visualization.md
    │       │   组件：实验说明和工具。作用：读取配置、支撑实验和可视化。接口：工具函数/Markdown。
    │       ├── reddit_emall_demo/{emall.yaml,emall_simulation.py}
    │       │   组件：Reddit 电商实验。作用：商品购买/推荐场景。接口：YAML 配置 + `main`。
    │       ├── reddit_gpt_example/{gpt_example.yaml,reddit_simulation_gpt.py}
    │       │   组件：Reddit GPT 实验。作用：按 YAML 创建模型和仿真。接口：CLI args + YAML。
    │       ├── reddit_simulation_align_with_human/*.yaml, reddit_simulation_align_with_human.py
    │       │   组件：人类对齐实验。作用：按主题配置运行 Reddit 仿真。接口：YAML `model_type`/agent/step 配置 + Python 入口。
    │       ├── reddit_simulation_counterfactual/*.yaml, reddit_simulation_counterfactual.py
    │       │   组件：反事实实验。作用：control/up/down 多规模实验。接口：YAML 配置 + Python 入口。
    │       ├── twitter_gpt_example/{gpt_example.yaml,twitter_simulation.py}
    │       │   组件：Twitter GPT 实验。作用：GPT 路径仿真。接口：YAML + CLI。
    │       ├── twitter_gpt_example_openai_embedding/{gpt_example.yaml,twitter_simulation.py}
    │       │   组件：OpenAI embedding 推荐实验。作用：TWHIN/OpenAI embedding 路径。接口：YAML + CLI。
    │       ├── twitter_simulation_1M_agents/{twitter_1m.yaml,twitter_simulation_1m.py}
    │       │   组件：百万 agent 实验。作用：使用 `generate_agents_100w` 和 vLLM。接口：YAML + CLI。
    │       └── twitter_simulation/align_with_real_world/
    │           ├── twitter_simulation_large.py
    │           │   组件：大规模真实世界对齐入口。作用：按多 YAML 运行 Twitter 仿真。接口：CLI + YAML。
    │           ├── run/sub_1.sh ... sub_6.sh
    │           │   组件：批处理脚本。作用：分片运行多组配置。接口：Shell。
    │           └── yaml_200/sub1..sub6/*.yaml
    │               组件：200 个真实世界对齐配置。作用：每个文件描述一个话题/真假/模型服务组合。接口：YAML，字段含 `model_type`、server、数据路径、实验参数。
    ├── generator/
    │   ├── reddit/user_generate.py
    │   │   组件：Reddit 用户生成器。作用：生成用户画像数据。接口：Python 脚本。
    │   └── twitter/
    │       ├── __init__.py
    │       ├── ba.py
    │       │   组件：网络生成。作用：BA 图/关注网络辅助。接口：Python 函数。
    │       ├── gen.py
    │       │   组件：Twitter 数据生成。作用：生成用户/推文输入。接口：Python 脚本。
    │       ├── network.py
    │       │   组件：网络处理。作用：关注图生成/转换。接口：Python 函数。
    │       ├── rag.py
    │       │   组件：RAG 辅助。作用：调用 embedding/OpenAI 生成画像内容。接口：Python 函数，依赖 `OPENAI_API_KEY`。
    │       └── requirement.txt
    │           组件：生成器依赖。作用：声明 generator 额外依赖。接口：pip requirements。
    ├── licenses/
    │   ├── license_template.txt
    │   │   组件：许可证头模板。作用：批量写入源码头。接口：文本模板。
    │   └── update_license.py
    │       组件：许可证更新脚本。作用：扫描并更新文件头。接口：命令行 Python。
    ├── oasis/
    │   ├── __init__.py
    │   │   组件：公共 API 聚合。作用：导出 `make`、`Platform`、`ActionType`、`ManualAction`、`LLMAction`、`AgentGraph`、`SocialAgent`、`UserInfo`、`create_default_model`、agent graph 生成器。接口：包级 import。
    │   ├── models.py
    │   │   组件：默认模型工厂。作用：本地 LLM 优先创建，默认 Ollama `qwen2.5:14b`。接口：`create_default_model(model_platform=None, model_type=None, url=None, model_config_dict=None, timeout=None)`。
    │   ├── clock/
    │   │   ├── __init__.py
    │   │   │   组件：clock 包标记。作用：包导入。接口：无。
    │   │   └── clock.py
    │   │       组件：仿真时钟。作用：时间倍率和 step 计数。接口：`Clock(k=1)`、`time_transfer(now_time,start_time)`、`get_time_step()`。
    │   ├── environment/
    │   │   ├── __init__.py
    │   │   │   组件：environment 包标记。作用：包导入。接口：无。
    │   │   ├── make.py
    │   │   │   组件：环境工厂。作用：创建 `OasisEnv`。接口：`make(*args, **kwargs)`。
    │   │   ├── env.py
    │   │   │   组件：仿真调度器。作用：平台启动、推荐刷新、动作并发执行、关闭。接口：`OasisEnv(agent_graph, platform, database_path=None, semaphore=128)`、`reset()`、`step(actions)`、`close()`。
    │   │   └── env_action.py
    │   │       组件：环境动作数据类。作用：区分手动动作和 LLM 动作。接口：`ManualAction(action_type, action_args)`、`LLMAction()`。
    │   ├── social_agent/
    │   │   ├── __init__.py
    │   │   │   组件：agent API 聚合。作用：导出 `SocialAgent`、`AgentGraph`、`generate_agents_100w`、Reddit/Twitter graph 生成器。接口：包级 import。
    │   │   ├── agent.py
    │   │   │   组件：社交 agent。作用：继承 CAMEL `ChatAgent`，把用户画像变成 system prompt，把社交动作注册为 tool；`model=None` 时默认本地 LLM。接口：`SocialAgent(...)`、`perform_action_by_llm()`、`perform_action_by_data(func_name, **kwargs)`、`perform_interview(prompt)`、`perform_test()`、`perform_action_by_hci()`、`perform_agent_graph_action(action_name,args)`。
    │   │   ├── agent_action.py
    │   │   │   组件：agent 侧动作代理。作用：把 tool 调用转换成 Channel 消息。接口：`get_openai_function_list()`、`perform_action(message,type)`、`sign_up`、`refresh`、`do_nothing`、`create_post`、`repost`、`quote_post`、`like_post`、`unlike_post`、`dislike_post`、`undo_dislike_post`、`search_posts`、`search_user`、`follow`、`unfollow`、`mute`、`unmute`、`trend`、`create_comment`、`like_comment`、`unlike_comment`、`dislike_comment`、`undo_dislike_comment`、`purchase_product`、`interview`、`report_post`、`create_group`、`join_group`、`leave_group`、`send_to_group`、`listen_from_group`。
    │   │   ├── agent_environment.py
    │   │   │   组件：agent 观察环境。作用：读取 refresh/follower/group 信息并拼成 LLM prompt。接口：`SocialEnvironment(action)`、`get_posts_env()`、`get_followers_env()`、`get_follows_env()`、`get_group_env()`、`to_text_prompt(include_posts=True, include_followers=True, include_follows=True)`。
    │   │   ├── agent_graph.py
    │   │   │   组件：agent 社交图。作用：管理 agent 节点和 follow 边，支持 igraph/Neo4j。接口：`AgentGraph(backend='igraph', neo4j_config=None)`、`reset`、`add_agent`、`remove_agent`、`add_edge`、`remove_edge`、`get_agent`、`get_agents`、`get_edges`、`get_num_nodes`、`get_num_edges`、`visualize`、`close`；`Neo4jHandler` 提供 Neo4j CRUD。
    │   │   └── agents_generator.py
    │   │       组件：agent 批量生成。作用：从 CSV/JSON/profile 创建 agent、注册用户、初始化关注/历史内容。接口：`generate_agents`、`generate_agents_100w`、`generate_controllable_agents`、`gen_control_agents_with_data`、`generate_reddit_agents`、`connect_platform_channel`、`generate_custom_agents`、`generate_reddit_agent_graph`、`generate_twitter_agent_graph`。
    │   ├── social_platform/
    │   │   ├── __init__.py
    │   │   │   组件：平台 API 聚合。作用：导出 `Channel`、`Platform`。接口：包级 import。
    │   │   ├── channel.py
    │   │   │   组件：异步消息总线。作用：agent 与平台之间请求/响应关联。接口：`AsyncSafeDict.put/get/pop/keys`、`Channel.receive_from()`、`send_to(message)`、`write_to_receive_queue(action_info)`、`read_from_send_queue(message_id)`。
    │   │   ├── database.py
    │   │   │   组件：SQLite 初始化和读取。作用：创建数据库、加载 schema、读取表/推荐矩阵。接口：`get_db_path()`、`get_schema_dir_path()`、`create_db(db_path=None)`、`print_db_tables_summary()`、`fetch_table_from_db(cursor, table_name)`、`fetch_rec_table_as_matrix(cursor)`、`insert_matrix_into_rec_table(cursor,matrix)`。
    │   │   ├── platform.py
    │   │   │   组件：社交平台状态机。作用：消费 Channel 动作、操作 SQLite、记录 trace、更新推荐。接口：`Platform(...)`、`running()`、`run()`、`sign_up`、`sign_up_product`、`purchase_product`、`refresh`、`update_rec_table`、`create_post`、`repost`、`quote_post`、`like_post`、`unlike_post`、`dislike_post`、`undo_dislike_post`、`search_posts`、`search_user`、`follow`、`unfollow`、`mute`、`unmute`、`trend`、`create_comment`、`like_comment`、`unlike_comment`、`dislike_comment`、`undo_dislike_comment`、`do_nothing`、`interview`、`report_post`、`send_to_group`、`create_group`、`join_group`、`leave_group`、`listen_from_group`。
    │   │   ├── platform_utils.py
    │   │   │   组件：平台数据库工具。作用：SQL 执行、用户检查、post/comment 格式化、trace 记录、自评检查。接口：`PlatformUtils(...)`、`_execute_db_command`、`_execute_many_db_command`、`_check_agent_userid`、`_add_comments_to_posts`、`_record_trace`、`_check_self_post_rating`、`_check_self_comment_rating`、`_get_post_type`。
    │   │   ├── process_recsys_posts.py
    │   │   │   组件：推荐向量处理。作用：TWHIN/OpenAI embedding 批量生成 post 向量。接口：`process_batch`、`generate_post_vector`、`generate_post_vector_openai`。
    │   │   ├── recsys.py
    │   │   │   组件：推荐系统。作用：random、Reddit hot score、Twitter embedding/TWHIN 个性化推荐。接口：`get_recsys_model`、`reset_globals`、`rec_sys_random`、`calculate_hot_score`、`rec_sys_reddit`、`rec_sys_personalized`、`rec_sys_personalized_twh`、`rec_sys_personalized_with_trace`、相似度/过滤辅助函数。
    │   │   ├── typing.py
    │   │   │   组件：协议枚举。作用：定义跨层动作和平台类型。接口：`ActionType`，`RecsysType`，`DefaultPlatformType`，`ActionType.get_default_twitter_actions()`，`ActionType.get_default_reddit_actions()`。
    │   │   ├── config/
    │   │   │   ├── __init__.py
    │   │   │   │   组件：配置 API 聚合。作用：导出 `UserInfo`、`Neo4jConfig`。接口：包级 import。
    │   │   │   ├── user.py
    │   │   │   │   组件：用户画像配置。作用：渲染 Twitter/Reddit system prompt。接口：`UserInfo`、`to_custom_system_message`、`to_system_message`、`to_twitter_system_message`、`to_reddit_system_message`。
    │   │   │   └── neo4j.py
    │   │   │       组件：Neo4j 配置。作用：Graph 后端连接参数。接口：`Neo4jConfig(uri,username,password)`、`is_valid()`。
    │   │   └── schema/
    │   │       ├── user.sql
    │   │       │   组件：用户表。作用：用户/agent 映射、profile 文字和计数。接口：`user(user_id, agent_id, user_name, name, bio, created_at, num_followings, num_followers)`。
    │   │       ├── post.sql
    │   │       │   组件：帖子表。作用：原帖/转发/引用、计数和举报数。接口：`post(post_id,user_id,original_post_id,content,quote_content,created_at,num_likes,num_dislikes,num_shares,num_reports)`。
    │   │       ├── comment.sql
    │   │       │   组件：评论表。作用：post 评论和评论评分。接口：`comment(comment_id,post_id,user_id,content,created_at,num_likes,num_dislikes)`。
    │   │       ├── follow.sql, mute.sql
    │   │       │   组件：用户关系表。作用：关注和屏蔽关系。接口：`follow(follower_id,followee_id)`、`mute(muter_id,mutee_id)`。
    │   │       ├── like.sql, dislike.sql, comment_like.sql, comment_dislike.sql
    │   │       │   组件：互动表。作用：帖子/评论赞踩记录。接口：`*_id,user_id,post_id/comment_id,created_at`。
    │   │       ├── report.sql
    │   │       │   组件：举报表。作用：记录 post 举报原因。接口：`report(user_id,post_id,report_reason,created_at)`。
    │   │       ├── rec.sql
    │   │       │   组件：推荐缓存表。作用：每个用户的候选 post。接口：`rec(user_id,post_id)`。
    │   │       ├── trace.sql
    │   │       │   组件：行为日志表。作用：所有动作分析入口。接口：`trace(user_id,created_at,action,info)`。
    │   │       ├── product.sql
    │   │       │   组件：商品表。作用：电商 demo 销量。接口：`product(product_id,product_name,sales)`。
    │   │       └── chat_group.sql, group_member.sql, group_message.sql
    │   │           组件：群聊表。作用：群组、成员、群消息。接口：`chat_group`、`group_members`、`group_messages`。
    │   └── testing/
    │       ├── __init__.py
    │       │   组件：testing 包标记。作用：包导入。接口：无。
    │       └── show_db.py
    │           组件：数据库查看工具。作用：打印 SQLite 表内容到日志/终端。接口：`print_db_contents(db_file)`。
    ├── test/
    │   ├── conftest.py
    │   │   组件：pytest 配置。作用：共享 fixture/路径。接口：pytest。
    │   ├── agent/*.py
    │   │   组件：agent 单元测试。作用：动作 docstring、自定义 prompt、agent 生成、图、工具、interview、多 agent 动作。接口：pytest tests。
    │   ├── infra/database/*.py
    │   │   组件：数据库集成测试。作用：comment/post/user/refresh/search/trend/group/product/report 等平台动作验证。接口：pytest tests。
    │   ├── infra/recsys/*.py
    │   │   组件：推荐系统测试。作用：推荐更新和 Reddit 推荐验证。接口：pytest tests。
    │   └── test_data/user_all_id_time.csv
    │       组件：测试数据。作用：测试用户输入。接口：CSV。
    └── visualization/
        ├── dynamic_follow_network/code/{vis_neo4j_reddit.py,vis_neo4j_twitter.py}
        │   组件：动态图可视化。作用：Neo4j follow 网络展示。接口：Python 脚本。
        ├── reddit_simulation_align_with_human/
        │   ├── code/{__init__.py,analysis_all.py,analysis_score.py}
        │   │   组件：对齐分析脚本。作用：分析 Reddit human-alignment 实验。接口：Python 脚本。
        │   └── experiment_results/{business_3600.json,score_business_3600.png}
        │       组件：结果样例。作用：分析输入/图像输出。接口：JSON/PNG。
        ├── reddit_simulation_counterfactual/
        │   ├── code/analysis_couterfact.py
        │   │   组件：反事实分析。作用：分析 counterfactual 实验结果。接口：Python 脚本。
        │   └── result/example.png
        │       组件：图像结果。作用：展示分析结果。接口：PNG。
        └── twitter_simulation/
            ├── align_with_real_world/code/{graph.py,graph_utils.py,result_ana_mean.py,result_ana_mse.py}
            │   组件：Twitter 真实世界对齐分析。作用：图生成、均值/MSE 统计。接口：Python 脚本。
            └── group_polarization/group_polarization_eval.py
                组件：群体极化评估。作用：极化实验指标计算。接口：Python 脚本。
```

## 动作接口速查

`ManualAction.action_args` 与 `SocialAction`/`Platform` 同名方法对应：

- `CREATE_POST`: `{"content": str}`
- `REPOST`: `{"post_id": int}`
- `QUOTE_POST`: `{"post_id": int, "quote_content": str}`
- `LIKE_POST` / `UNLIKE_POST` / `DISLIKE_POST` / `UNDO_DISLIKE_POST`: `{"post_id": int}`
- `CREATE_COMMENT`: `{"post_id": int, "content": str}`
- `LIKE_COMMENT` / `UNLIKE_COMMENT` / `DISLIKE_COMMENT` / `UNDO_DISLIKE_COMMENT`: `{"comment_id": int}`
- `SEARCH_POSTS` / `SEARCH_USER`: `{"query": str}`
- `FOLLOW` / `UNFOLLOW`: `{"followee_id": int}`
- `MUTE` / `UNMUTE`: `{"mutee_id": int}`
- `TREND` / `REFRESH` / `DO_NOTHING`: `{}`
- `PURCHASE_PRODUCT`: `{"product_name": str, "purchase_num": int}`
- `INTERVIEW`: `{"prompt": str}`
- `REPORT_POST`: `{"post_id": int, "report_reason": str}`
- `CREATE_GROUP`: `{"group_name": str}`
- `JOIN_GROUP` / `LEAVE_GROUP`: `{"group_id": int}`
- `SEND_TO_GROUP`: `{"group_id": int, "message": str}`
- `LISTEN_FROM_GROUP`: `{}`

## 本地 LLM 改造点

- 新增 `oasis/models.py`：统一创建默认模型，默认值为 Ollama `qwen2.5:14b`。
- 修改 `oasis/social_agent/agent.py`：`SocialAgent(model=None)` 不再触发 CAMEL 默认 OpenAI，而是调用 `create_default_model()`。
- 修改 `oasis/social_agent/agents_generator.py`：Reddit/Twitter graph 生成器在 `model=None` 时只创建一次默认本地模型并复用。
- 修改 `oasis/__init__.py`：导出 `create_default_model`。
- 修改 `examples/quick_start.py`：Quick Start 默认使用本地模型。
- 新增 `examples/reddit_simulation_local.py`：真实 profile + 本地 LLM 的验证入口。

## 注意点

- 本地 LLM 必须支持 OpenAI-compatible chat completions 和 tool calling。已验证 `qwen2.5:14b` 可以触发 CAMEL tool call；`qwen3:0.6b` 在简单测试中只返回文本，没有触发工具调用。
- `DefaultPlatformType.REDDIT` 默认使用 Reddit hot score 推荐，较轻量；`TWITTER`/`TWHIN` 相关推荐会加载 embedding 模型。
- SQLite schema 中 `like.sql`、`dislike.sql`、`rec.sql` 仍引用 `tweet(post_id)`，而实际内容表叫 `post`；默认 SQLite foreign key 未开启，所以现有测试和 smoke test 可运行，如果启用外键约束需要修正。
- `AgentGraph` 的 igraph 后端适合本地中小规模；百万级路径中 `generate_agents_100w` 避免维护完整图结构，使用 list 和批量 SQL。
