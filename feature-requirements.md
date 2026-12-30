# Job Searching Agent — Feature Requirements

基于 `~/.claude/plans/snug-toasting-lollipop.md` + 对面试题加分项的缺口分析，拆解成细粒度 Ralph 循环任务。每个任务都有明确的 verified-by 命令作为完成标准。

## 核心目标

构建一个基于 PydanticAI 的 Agent 求职助手，接收用户自然语言 query（如 `"AI Engineer 校招"` / `"数据科学 实习"`），自动规划、搜索、解析、去重、筛选，输出 ≥50 条结构化岗位到 `output/jobs.json` + `output/jobs.csv`，并生成本地 HTML 运行报告。

**部署目标：本地 only**（Vercel Serverless 不支持 Playwright / 60s 执行上限与 Agent 循环冲突）。交付 zip，评委本地 `uv run` 启动。

## 技术栈

- Python 3.11+ (uv 管理)
- PydanticAI（默认 `deepseek:deepseek-chat`，支持 openai/anthropic/qwen/glm/kimi）
- httpx + selectolax（快车道）/ Crawl4AI（主力）/ Firecrawl（兜底）
- SQLite (WAL mode) —— 去重 + tool_calls 日志 + run_id 分区
- Langfuse（OpenTelemetry 云端 trace）
- Rich + Jinja2（本地错误日志 + HTML 报告）

## Panel Review 架构决议（2026-04-13，Round 1 + Round 2）

共 **25 个任务**（原 24 + Task 6.5 guardrails）。

**Round 1 决议**：
1. 部署目标钉死本地 only —— 不写部署脚本
2. `core.run_search` = async generator —— 统一 CLI + 未来 FastAPI 的调用形态
3. EventBus + RunEvent 契约 day 1 定义 —— 4 个默认 sinks (Jsonl/Rich/SQLite/Langfuse)
4. 保留全任务 + 新增 Task 6.5 guardrails

**Round 2 决议**：

5. **两层流式职责**：PydanticAI `Agent.run_stream()` 只在 orchestrator 内部消费（LLM token / raw tool call）；外层 `run_search` 只 yield **语义级 RunEvent**。tools 在 try/except 里 emit 到 EventBus，`run_search` 通过 `EventBus.subscribe_as_queue() -> asyncio.Queue[RunEvent]` 抽取事件后再 yield 给 CLI/FastAPI。两层解耦避免双流 deadlock
6. **SQLiteSink lazy init**：`SQLiteSink.__init__` 不碰 DB，首次 `emit` 时 check + create schema。避开 Task 4 ↔ Task 5 循环依赖
7. **LLM 预算本地 token counter**：`src/agent/pricing.py` 维护 model → {input_price, output_price} 表。guardrails 从 PydanticAI `RunResult.usage()` 读 token 数后本地累加（Langfuse cost 异步延迟，不适合实时 cap）
8. **Langfuse 降级为可选**：`LangfuseSink` 检查 env var 缺失时退化 no-op + 打印 warning。`config.yaml.observability.langfuse_enabled: false` 默认关
9. **Unit vs Eval 两段测试**：涉及真 LLM 的任务（10/11/12/14）单测用 PydanticAI `TestModel` / `FunctionModel` mock，跑 `pytest -m "not eval"`；真 LLM 评估集放 `tests/eval/`，手动 `pytest -m eval` 触发
10. **E2E `--fixtures` 模式**：Task 18 默认跑离线 HTML 快照（`tests/fixtures/`），`--live` flag 才打真站点。Ralph loop 每次跑 fixtures 模式
11. **`run_id` owner 钉死在 CLI 层**：`run.py` 生成 uuid，作为参数传给 `run_search(query, config, run_id)`
12. **`DoneEventPayload` 显式类型**：`done` 事件的 payload 不能是裸 dict，必须是 `DoneEventPayload` Pydantic model（定义在 Task 2）
13. **jobs 表加 `run_status` 列**：`running / completed / failed`，CLI 启动时先修复上次崩溃留下的 `running` → `failed`
14. **API key 职责划分**：`config.yaml` 可 commit，**只写 env var name**，不含任何密钥。`.env` 仅本地，加 `.gitignore`。README 显著注明

**Round 3 决议（Ralph loop 可运行性）**：

15. **Task 18 双 mock 模式**：默认 `--fixtures --mock-llm` 完全离线（TestModel + 本地 HTML），Ralph loop 每次迭代跑这个。`--fixtures`（真 LLM）是 pre-commit sanity。`--live`（真 LLM + 真网络）是交付前 smoke，手动触发
16. **Adapter 任务必须同时产出 fixtures**：Task 9 / 19-22 每个 adapter task 的验收标准都包含 `test -s tests/fixtures/<site>/*.html`。adapter 实现时一次性抓取真站点保存快照 —— 解决"Task 18 需要 fixtures 但没任务产生它们"的鸡生蛋
17. **`--fixtures` / `--mock-llm` 依赖注入路径**：CLI flag 写入 `Config.runtime.fixtures_dir: Path | None` 和 `Config.runtime.mock_llm: bool`。Task 3 Config 加 `runtime` section。Task 8 BaseAdapter 构造函数接收 `config: Config`，`fetch_detail` / `search` 里检查 `runtime.fixtures_dir` 切换为读文件
18. **EventBus seq 计数器用 `itertools.count()`**：CPython GIL 下 `next()` 原子，无需 `asyncio.Lock`。Task 4 验收断言"并发 emit 的 seq 严格单调递增"
19. **新增 Task 23.5 真 LLM eval gate**：交付前必须手动跑 `pytest -m eval`，验证 classifier 准确率 / query_expander 扩展度 / orchestrator 无 deadlock。**此门不过不允许进 Task 24 和交付**。unit tests 全部 mock，eval gate 是唯一真 LLM 回归

## 任务清单（细粒度）

### Phase 1：脚手架 & 基础设施

- [ ] Task 1: 初始化 uv 项目 + pyproject.toml + 目录结构 + `.env.example`（含 `# 本文件不 commit，复制为 .env 填值` 注释）+ `.gitignore`（含 `.env`）+ Crawl4AI playwright chromium 下载脚本 — verified by: `test -f pyproject.toml && test -d src/agent && test -d src/adapters && test -d src/crawlers && test -f .env.example && grep -q '.env' .gitignore && uv sync && uv run crawl4ai-setup --help`
- [ ] Task 2: `src/models.py` —— JobStub / JobDetail / ClassifiedJob / SkillPortrait / RunReport / **RunEvent** / **DoneEventPayload**（含 run_id, total_jobs, by_source, keywords_used, duration_seconds, jobs: list[ClassifiedJob]）Pydantic 模型 — verified by: `uv run pytest tests/test_models.py -v`（必须断言 RunEvent 能构造所有 type 变体 + DoneEventPayload 可从 dict round-trip）
- [ ] Task 3: `src/config.py` —— 读 config.yaml + `build_model(model_str)` 工厂（支持 deepseek/openai/anthropic/qwen/glm/kimi 前缀分发）+ 含 `limits` / `features` / `observability.langfuse_enabled` (默认 false) section + **`runtime` section**（`fixtures_dir: Path | None`、`mock_llm: bool`，由 CLI flag 注入，非 yaml 字段）+ config.yaml 头部注释禁止写密钥 — verified by: `uv run pytest tests/test_config.py -v`（必须断言 `runtime.fixtures_dir` 可设置 + `build_model` 在 `mock_llm=True` 时返回 PydanticAI `TestModel`）
- [ ] Task 4: `src/observability.py` —— **EventBus**（pub/sub，`_seq_counter = itertools.count()` 保证并发安全）+ **`subscribe_as_queue() -> asyncio.Queue[RunEvent]`**（供 `run_search` 消费）+ 4 个默认 sinks（JsonlFileSink / RichConsoleSink / **SQLiteSink with lazy init**（首次 emit 时才 create schema）/ **LangfuseSink with env-var fallback to no-op**）+ `render_report(run_id)` 桩 — verified by: `uv run pytest tests/test_observability.py -v`（必须断言：`subscribe()` 动态挂载、`emit()` 广播到所有 sinks、`subscribe_as_queue()` 可被 `async for` 消费、Langfuse env var 缺失时降级 no-op 不报错、**并发 emit 的 seq 严格单调递增**）
- [ ] Task 5: `src/storage.py` —— SQLite schema（jobs + tool_calls + keywords_used，均含 `run_id TEXT NOT NULL`；jobs 表加 `run_status TEXT CHECK (run_status IN ('running','completed','failed'))`）+ `PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000;` + CLI 启动修复 orphan `running` → `failed` 的 helper + dedupe by unique_hash + JSON/CSV 导出（tech_tags 用 `|` 分隔） — verified by: `uv run pytest tests/test_storage.py -v`（必须断言 WAL mode 已启用 + run_id 过滤查询 + orphan 修复逻辑）

### Phase 2：抓取与礼貌策略

- [ ] Task 6: `src/crawlers/politeness.py` —— 全局 asyncio.Semaphore + per-domain 延时 + UA pool — verified by: `uv run pytest tests/test_politeness.py -v`
- [ ] Task 6.5: `src/agent/guardrails.py` + `src/agent/pricing.py` —— `pricing.py` 维护 model → {input_usd_per_token, output_usd_per_token} 表（deepseek/openai/anthropic/qwen/glm/kimi 主流型号）；`guardrails.py` 从 PydanticAI `RunResult.usage()` 读 token 数本地累加（不依赖 Langfuse 异步 cost），超过 `config.limits.max_llm_usd` emit `budget_warning` 事件后优雅退出；empty-state early abort（第 2 轮后 classified rate <10% emit `early_abort` 退出）；dry-run 模式开关 — verified by: `uv run pytest tests/test_guardrails.py tests/test_pricing.py -v`（必须断言 budget exhausted、empty-state abort、dry-run 三种触发路径 + pricing 表覆盖默认 LLM）
- [ ] Task 7: `src/crawlers/stack.py` —— httpx → Crawl4AI → Firecrawl 三层 fallback，所有异常经 EventBus emit `error` event；支持 `render=False` 总开关对应 `--no-render` CLI flag — verified by: `uv run pytest tests/test_crawler_stack.py -v`
- [ ] Task 8: `src/adapters/base.py` —— SiteAdapter Protocol + BaseAdapter（构造函数接收 `config: Config` + URL 去重 set + 熔断计数器 + `fetch()` 统一入口：若 `config.runtime.fixtures_dir` 非空则读 `fixtures_dir/<site>/<filename>.html`，否则走 crawler stack） — verified by: `uv run pytest tests/test_adapter_base.py -v`（必须断言 fixtures 模式下 `fetch()` 只读文件不碰网络）

### Phase 3：第一个 adapter 打通全链路

- [ ] Task 9: `src/adapters/fiveone_job.py` —— 51job 搜索 JSON API + 列表解析 + 详情抓取；**实现时抓取真站点一次，保存 fixtures 到 `tests/fixtures/fiveone_job/`（≥3 个列表页 + ≥5 个详情页 HTML/JSON）**；adapter 在 fixtures 模式下从这些文件读取 — verified by: `uv run pytest tests/test_adapter_51job.py -v && test -s tests/fixtures/fiveone_job/search_page_1.json && test $(ls tests/fixtures/fiveone_job/detail_*.html | wc -l) -ge 5`

### Phase 4：Sub-agents

- [ ] Task 10: `src/agent/classifier.py` —— LLM 判断 is_ai_engineer + is_new_grad_or_intern + tech_tags + SkillPortrait（core_skills / nice_to_have / domain / years_hint） + reason — verified by: `uv run pytest tests/test_classifier.py -m "not eval" -v`（用 PydanticAI `TestModel`/`FunctionModel` mock LLM，仅测代码路径）；真 LLM 评估集 `tests/eval/test_classifier_eval.py`（≥5 个黄金样本 ≥80% 准确率），手动 `pytest -m eval` 触发
- [ ] Task 11: `src/agent/query_expander.py` —— user query → 5~8 个中英文同义关键词 — verified by: `uv run pytest tests/test_query_expander.py -m "not eval" -v`（`TestModel` mock，断言解析逻辑）；真 LLM 评估集 `tests/eval/test_query_expander_eval.py` 断言 "AI Engineer" 扩展出 ≥5 个变体
- [ ] Task 12: `src/agent/self_review.py` —— 入库后的最终自我审阅，返回要剔除的 job id 列表 — verified by: `uv run pytest tests/test_self_review.py -m "not eval" -v`（`TestModel` mock）

### Phase 5：Orchestrator 主 Agent

- [ ] Task 13: `src/agent/tools.py` —— 6 个工具（search_jobs / fetch_detail / classify_and_extract / store_job / get_progress / expand_query）统一 try/except + 每次调用 EventBus emit `tool_call_start` / `tool_call_end`（SQLiteSink + LangfuseSink 自动吃下）+ 失败 emit `error` — verified by: `uv run pytest tests/test_agent_tools.py -v`
- [ ] Task 14: `src/agent/orchestrator.py` —— PydanticAI Agent（**内部**使用 `Agent.run_stream()` 消费 LLM 原始流）+ system prompt + 关键词去重 state + 站点熔断 + MAX_ITERATIONS 防死循环 + guardrails hooks（每次 LLM 返回后本地累加 token，触发 budget/empty-state 时信号退出） — verified by: `uv run pytest tests/test_orchestrator.py -m "not eval" -v`（`TestModel` mock）
- [ ] Task 15: `src/core.py` —— `run_search(query: str, config: Config, run_id: str) -> AsyncIterator[RunEvent]` async generator；`run_id` 由 CLI 传入；内部通过 `EventBus.subscribe_as_queue()` 订阅所有 tool/error/progress 事件，orchestrator 跑完后 emit `done`（payload = `DoneEventPayload`），generator yield 出去 — verified by: `uv run pytest tests/test_core.py -v`（用 `TestModel` + 假 adapter 跑完整链路，必须断言生成器 yield 了 `run_start` → 若干 `tool_call_*` → `done`，且 `done.payload` 可反序列化回 `DoneEventPayload`）

### Phase 6：报告与 CLI

- [ ] Task 16: `src/report_template.html` + `observability.render_report(run_id)` —— Jinja2 HTML 报告（摘要卡 + tool timeline + errors by site + keyword 扩展历史，按 run_id 过滤 SQLite） — verified by: `uv run pytest tests/test_report.py -v`
- [ ] Task 17: `run.py` —— CLI 入口：`--query` 必填、`--dry-run`（只跑 query_expander 输出关键词预览）、`--no-render`（跳过 Crawl4AI/Firecrawl 纯 httpx）、`--fixtures`（走 tests/fixtures 离线数据，跳过真网络）、在顶层 `uuid4().hex` 生成 `run_id` 传入 `run_search`、循环消费 `async for ev in run_search(...)`、找到 `done` 事件后从 `DoneEventPayload.jobs` 写 JSON/CSV、全站熔断时 Rich 失败面板（列出可能原因 + 修复建议）、完成后自动 `webbrowser.open` 报告 — verified by: `uv run python run.py --help && uv run python run.py --query test --dry-run --fixtures`

### Phase 7：端到端冒烟

- [ ] Task 18: 端到端冒烟 —— **三档模式**：(1) 默认 `--fixtures --mock-llm` 完全离线（爬虫读 fixtures + LLM 用 TestModel 返回固定 ClassifiedJob），Ralph 每次跑这个，<10 秒 < $0；(2) `--fixtures` 真 LLM + 离线爬虫，pre-commit sanity；(3) `--live` 真 LLM + 真网络，交付前手动触发。期望 ≥50 条、≥2 源、所有必填字段齐全 + `output/jobs.json` 可被 `jq` 解析 — verified by: `uv run python run.py --query "AI Engineer 校招" --fixtures --mock-llm && python scripts/verify_output.py`

### Phase 8：补齐 adapters

- [ ] Task 19: `src/adapters/shixiseng.py` + 产出 `tests/fixtures/shixiseng/` (≥3 列表页 + ≥5 详情页) — verified by: `uv run pytest tests/test_adapter_shixiseng.py -v && test $(ls tests/fixtures/shixiseng/*.html | wc -l) -ge 8`
- [ ] Task 20: `src/adapters/nowcoder.py` + 产出 `tests/fixtures/nowcoder/` — verified by: `uv run pytest tests/test_adapter_nowcoder.py -v && test $(ls tests/fixtures/nowcoder/*.html | wc -l) -ge 8`
- [ ] Task 21: `src/adapters/lagou.py`（走 Crawl4AI）+ 产出 `tests/fixtures/lagou/` — verified by: `uv run pytest tests/test_adapter_lagou.py -v && test $(ls tests/fixtures/lagou/*.html | wc -l) -ge 8`

### Phase 9：加分项

- [ ] Task 22: `src/adapters/bigtech.py` —— 字节/阿里/腾讯官网 careers API（默认启用，体现多源策略）+ 产出 `tests/fixtures/bigtech/` (每家 ≥3 个 JSON 响应) — verified by: `uv run pytest tests/test_adapter_bigtech.py -v && test -d tests/fixtures/bigtech`

### Phase 10：文档与交付

- [ ] Task 23: `README.md` —— 架构图、首次安装步骤（含 `crawl4ai-setup` 下载 Chromium 5-10 分钟警告）、运行命令（`--fixtures` / `--mock-llm` / `--dry-run` / `--no-render` 四种模式说明）、API key 配置（至少需要一个 LLM key：DeepSeek 推荐 / OpenAI gpt-4o-mini 备选 / Ollama 本地、`.env` 不 commit、config.yaml 不含密钥、Langfuse 可选）、面试 5 个追问的 FAQ、DeepSeek tool-use fallback 到 gpt-4o-mini 的说明、交付前刷新 fixtures 的说明、crash 不可 resume 的说明 — verified by: `test -s README.md && grep -q "Langfuse" README.md && grep -q "FAQ" README.md && grep -q "crawl4ai-setup" README.md && grep -q "fixtures" README.md && grep -q "DeepSeek" README.md`
- [ ] Task 23.5: **真 LLM eval gate** —— 在 `tests/eval/` 下的评估集全绿：classifier 黄金样本准确率 ≥80%、query_expander "AI Engineer" 扩展出 ≥5 个变体、self_review 剔除率 <20%、orchestrator 10 次短 run 无 deadlock。**此门不过不允许进 Task 24 + 交付**。unit tests 全部 mock，这是唯一的真 LLM 回归门 — verified by: `uv run pytest tests/eval/ -m eval -v`
- [ ] Task 24: 多 provider 切换冒烟 —— 改 config.yaml 为 `openai:gpt-4o-mini` 再跑一次 `run.py --query "算法工程师 实习" --live` — verified by: `uv run python run.py --query "算法工程师 实习" --live && test $(jq 'length' output/jobs.json) -ge 50`

## 完成标准

所有 26 个任务（24 + Task 6.5 + Task 23.5）标记 `[x]`，且：
- `uv run pytest tests/ -v` 全绿
- `uv run python run.py --query "AI Engineer 校招"` 输出 ≥50 条去重岗位
- `output/jobs.json` / `output/jobs.csv` / `output/report.html` 三个文件齐全
- `logs/errors.jsonl` 可被 `jq` 解析
- Langfuse dashboard 能看到完整 trace
- README 覆盖面试 5 个追问
