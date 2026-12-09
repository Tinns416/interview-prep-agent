# 求职 / 面试准备 Agent（Job Interview Prep Agent）

[![CI](https://github.com/langchain-ai/langgraph-fullstack-python/actions/workflows/unit-tests.yml/badge.svg)](https://github.com/langchain-ai/langgraph-fullstack-python/actions/workflows/unit-tests.yml)
[![Integration Tests](https://github.com/langchain-ai/langgraph-fullstack-python/actions/workflows/integration-tests.yml/badge.svg)](https://github.com/langchain-ai/langgraph-fullstack-python/actions/workflows/integration-tests.yml)
[![Open in - LangGraph Studio](https://img.shields.io/badge/Open_in-LangGraph_Studio-00324d.svg?logo=data:image/svg%2bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI4NS4zMzMiIGhlaWdodD0iODUuMzMzIiB2ZXJzaW9uPSIxLjAiIHZpZXdCb3g9IjAgMCA2NCA2NCI+PHBhdGggZD0iTTEzIDcuOGMtNi4zIDMuMS03LjEgNi4zLTYuOCAyNS43LjQgMjQuNi4zIDI0LjUgMjUuOSAyNC41QzU3LjUgNTggNTggNTcuNSA1OCAzMi4zIDU4IDcuMyA1Ni43IDYgMzIgNmMtMTIuOCAwLTE2LjEuMy0xOSAxLjhtMzcuNiAxNi42YzIuOCAyLjggMy40IDQuMiAzLjQgNy42cy0uNiA0LjgtMy40IDcuNkw0Ny4yIDQzSDE2LjhsLTMuNC0zLjRjLTQuOC00LjgtNC44LTEwLjQgMC0xNS4ybDMuNC0zLjRoMzAuNHoiLz48cGF0aCBkPSJNMTguOSAyNS42Yy0xLjEgMS4zLTEgMS43LjQgMi41LjkuNiAxLjcgMS44IDEuNyAyLjcgMCAxIC43IDIuOCAxLjYgNC4xIDEuNCAxLjkgMS40IDIuNS4zIDMuMi0xIC42LS42LjkgMS40LjkgMS41IDAgMi43LS41IDIuNy0xIDAtLjYgMS4xLS44IDIuNi0uNGwyLjYuNy0xLjgtMi45Yy01LjktOS4zLTkuNC0xMi4zLTExLjUtOS44TTM5IDI2YzAgMS4xLS45IDIuNS0yIDMuMi0yLjQgMS41LTIuNiAzLjQtLjUgNC4yLjguMyAyIDEuNyAyLjUgMy4xLjYgMS41IDEuNCAyLjMgMiAyIDEuNS0uOSAxLjItMy41LS40LTMuNS0yLjEgMC0yLjgtMi44LS44LTMuMyAxLjYtLjQgMS42LS41IDAtLjYtMS4xLS4xLTEuNS0uNi0xLjItMS42LjctMS43IDMuMy0yLjEgMy41LS41LjEuNS4yIDEuNi4zIDIuMiAwIC43LjkgMS40IDEuOSAxLjYgMi4xLjQgMi4zLTIuMy4yLTMuMi0uOC0uMy0yLTEuNy0yLjUtMy4xLTEuMS0zLTMtMy4zLTMtLjUiLz48L3N2Zz4=)](https://langgraph-studio.vercel.app/templates/open?githubUrl=https://github.com/langchain-ai/langgraph-fullstack-python)

一个面向技术求职者的「求职 / 面试准备 Agent」：上传简历与 JD 后，系统自动完成 **JD 解析 → 岗位匹配分析 → 个性化出题 → 模拟面试 → 评估报告** 的完整闭环。基于 LangGraph 的 Supervisor-Worker 多智能体架构 + RAG 知识库 + FastHTML Web UI，单进程即可部署，支持多用户账号隔离与 SSE 流式对话。

## Key Features

- 🎯 **面试准备闭环** - JD 解析（结构化 JSON 落库）→ 匹配分析报告 → 基于 JD+简历+知识库出题（8-12 题）→ 多轮模拟面试 → 评估报告
- 📚 **RAG 知识库** - BAAI/bge-small-zh-v1.5 中文向量化 + Chroma 持久化，按 Markdown 标题结构化分块，检索按 user_id 强制隔离；`data/kb/` 内置 4 篇面试知识种子文档
- 🤖 **Supervisor-5 Worker 架构** - Supervisor 意图路由，Worker 各司其职：jd_parser / match / question_gen / interview / evaluator，另有 web_worker 联网检索与 memory_node 长期记忆
- 🔐 **多用户与权限** - SQLite（WAL）业务库 + PBKDF2 密码哈希 + itsdangerous 签名 Cookie 会话，全部业务数据按 user_id 应用层隔离
- ⚡ **SSE 流式响应** - FastHTML + Server-Sent Events 实时输出，长对话窗口化控制上下文成本
- ✋ **HITL 人工审批** - LangGraph `interrupt` 机制：生成评估报告等关键动作前暂停等待用户批准（`Command(resume=...)` 恢复）
- 📊 **可观测看板** - 节点级追踪（latency / 状态 / 错误摘要）、token 用量与成本估算、RAG 命中数落 run_logs，Web 端可视化
- 🧪 **evals 评测** - `evals/golden.jsonl` 黄金测试集 + `evals/run_eval.py` 批量回归评估，改 prompt / 换模型后防退化

## How It Works

### 架构总览

```
浏览器 (FastHTML UI, SSE)
   │  登录/会话 (auth.py: 签名 Cookie)
   ▼
app.py ──── HTTP 路由 / 文件上传 / HITL 审批交互
   │  invoke (contextvar 注入 current_user_id / current_run_id)
   ▼
graph.py ── Supervisor 路由
   ├─ jd_parser ─┐
   ├─ match      │
   ├─ question_gen ├── tools.py（parse_and_save_jd / rag_search /
   ├─ interview    │   save_questions / save_report …全部经 db.py 落库）
   ├─ evaluator ───┘   ← interrupt HITL 审批点
   ├─ web_worker（Tavily 联网）
   └─ memory_node（remember/forget 长期记忆）
   │
   ├─ rag.py ── bge-small-zh 向量化 + Chroma（data/chroma）
   ├─ db.py ── SQLite（data/app.db，WAL + 外键，user_id 隔离）
   └─ observability.py ── tracked 装饰器 → run_logs → 看板
```

### 各模块文件职责

| 文件 | 职责 |
|---|---|
| `src/react_agent/db.py` | SQLite 数据层：用户、简历、职位、文档索引、面试会话/问题、报告、运行日志；所有查询强制携带 user_id |
| `src/react_agent/auth.py` | langgraph 层宽松 Auth + FastHTML 层账号体系：PBKDF2 密码、SESSION_SECRET 签名 Cookie 会话 |
| `src/react_agent/rag.py` | RAG 管线：解析（md/pdf/txt）→ 按标题分块 → BGE 向量化 → Chroma 持久化检索（cosine，query 端加指令前缀） |
| `src/react_agent/observability.py` | contextvar 运行上下文、节点级 tracked 追踪装饰器、token/成本估算 |
| `src/react_agent/graph.py` | Supervisor-Worker 状态图：意图路由、各 Worker 节点、上下文工程（窗口化、孤儿 tool_call 清洗）、HITL interrupt |
| `src/react_agent/tools.py` | 工具集：长期记忆、Tavily 联网搜索、领域工具（JD 落库、RAG 检索、出题/会话/报告持久化） |
| `src/react_agent/app.py` | FastHTML Web 应用：聊天 UI、SSE 流式、登录注册、简历/知识库上传、面试看板与可观测页面 |
| `evals/` | 黄金测试集（golden.jsonl）与批量评估脚本（run_eval.py） |

### HTTP Configuration

The magic happens in `langgraph.json`, where we configure both the agent and HTTP routes:

```json
{
  "dependencies": ["."],
  "graphs": {
    "agent": "./src/react_agent/graph.py:graph"
  },
  "http": {
    "app": "./src/react_agent/app.py:app"
  }
}
```

This configuration:
1. Defines the agent graph in `graph.py`
2. Sets up HTTP routes through FastHTML in `app.py`

### FastHTML UI

The UI is built using FastHTML, a lightweight server-side component framework. Key features:

- 聊天界面（DaisyUI 组件）+ SSE 流式输出
- 登录注册、简历/JD/知识库文档上传
- 面试会话、评估报告与可观测看板页面

### LangGraph Agent

The agent uses a Supervisor-Worker multi-agent graph:

- Supervisor 按意图路由到 5 个专职 Worker（JD 解析 / 匹配 / 出题 / 模拟面试 / 评估）
- 默认经 OpenAI 兼容接口调用 DeepSeek（`MODEL_NAME` / `OPENAI_BASE_URL` 可切换）
- Checkpointer 维护会话状态，`interrupt` 实现 HITL 审批，工具经 `tools.py` 扩展

## Getting Started

Install the dependencies:

```bash
pip install uv
uv sync --dev 
```

配置环境变量：复制 `.env.example` 为 `.env`，填入 `OPENAI_API_KEY`（DeepSeek key）、`TAVILY_API_KEY`（可选，联网搜索）、`SESSION_SECRET`（会话签名，生产必配）。国内网络首次运行建议保留 `HF_ENDPOINT=https://hf-mirror.com` 以加速 bge-small-zh 模型下载。

Then run the local server:
```bash
uv run langgraph dev --no-browser
```

Visit `http://localhost:2024` to register an account and start your interview prep!

## Customization

### Modify the Agent

Edit `src/react_agent/graph.py` to:
- Change the system prompt / Supervisor 路由规则
- Add custom tools
- Modify the agent's behavior

### Customize the UI

Edit `src/react_agent/app.py` to:
- Update the chat interface
- Add new components
- Modify styling

### 扩充知识库

把中文 Markdown / PDF / TXT 放入 `data/kb/`（或通过页面上传），RAG 会按标题分块向量化入库；`data/kb/` 已内置 Python 后端、系统设计、LLM/Agent、行为面 4 篇种子文档。

## Next Steps

- 接入更多模型 provider 与 reranker 提升检索质量
- 将 SQLite 迁移到 Postgres 以支撑多实例部署
- 丰富 evals 黄金集，把评估接入 CI
- Deploy to production using LangGraph Platform

For more examples and detailed documentation:
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph)
- [FastHTML Documentation](https://fasthtml.readme.io)
- [DaisyUI Components](https://daisyui.com/components)


<!--
Configuration auto-generated by `langgraph template lock`. DO NOT EDIT MANUALLY.
{
  "config_schemas": {
    "agent": {
      "type": "object",
      "properties": {
        "model": {
          "type": "string",
          "default": "anthropic/claude-3-5-sonnet-20240620",
          "description": "The name of the language model to use for the agent's main interactions. Should be in the form: provider/model-name.",
          "environment": [
            {
              "value": "anthropic/claude-1.2",
              "variables": "ANTHROPIC_API_KEY"
            },
            {
              "value": "anthropic/claude-2.0",
              "variables": "ANTHROPIC_API_KEY"
            },
            {
              "value": "anthropic/claude-2.1",
              "variables": "ANTHROPIC_API_KEY"
            },
            {
              "value": "anthropic/claude-3-5-sonnet-20240620",
              "variables": "ANTHROPIC_API_KEY"
            },
            {
              "value": "anthropic/claude-3-haiku-20240307",
              "variables": "ANTHROPIC_API_KEY"
            },
            {
              "value": "anthropic/claude-3-opus-20240229",
              "variables": "ANTHROPIC_API_KEY"
            },
            {
              "value": "anthropic/claude-3-sonnet-20240229",
              "variables": "ANTHROPIC_API_KEY"
            },
            {
              "value": "anthropic/claude-instant-1.2",
              "variables": "ANTHROPIC_API_KEY"
            },
            {
              "value": "openai/gpt-3.5-turbo",
              "variables": "OPENAI_API_KEY"
            },
            {
              "value": "openai/gpt-3.5-turbo-0125",
              "variables": "OPENAI_API_KEY"
            },
            {
              "value": "openai/gpt-3.5-turbo-0301",
              "variables": "OPENAI_API_KEY"
            },
            {
              "value": "openai/gpt-3.5-turbo-0613",
              "variables": "OPENAI_API_KEY"
            },
            {
              "value": "openai/gpt-3.5-turbo-1106",
              "variables": "OPENAI_API_KEY"
            },
            {
              "value": "openai/gpt-3.5-turbo-16k",
              "variables": "OPENAI_API_KEY"
            },
            {
              "value": "openai/gpt-3.5-turbo-16k-0613",
              "variables": "OPENAI_API_KEY"
            },
            {
              "value": "openai/gpt-4",
              "variables": "OPENAI_API_KEY"
            },
            {
              "value": "openai/gpt-4-0125-preview",
              "variables": "OPENAI_API_KEY"
            },
            {
              "value": "openai/gpt-4-0314",
              "variables": "OPENAI_API_KEY"
            },
            {
              "value": "openai/gpt-4-0613",
              "variables": "OPENAI_API_KEY"
            },
            {
              "value": "openai/gpt-4-1106-preview",
              "variables": "OPENAI_API_KEY"
            },
            {
              "value": "openai/gpt-4-32k",
              "variables": "OPENAI_API_KEY"
            },
            {
              "value": "openai/gpt-4-32k-0314",
              "variables": "OPENAI_API_KEY"
            },
            {
              "value": "openai/gpt-4-32k-0613",
              "variables": "OPENAI_API_KEY"
            },
            {
              "value": "openai/gpt-4-turbo",
              "variables": "OPENAI_API_KEY"
            },
            {
              "value": "openai/gpt-4-turbo-preview",
              "variables": "OPENAI_API_KEY"
            },
            {
              "value": "openai/gpt-4-vision-preview",
              "variables": "OPENAI_API_KEY"
            },
            {
              "value": "openai/gpt-4o",
              "variables": "OPENAI_API_KEY"
            },
            {
              "value": "openai/gpt-4o-mini",
              "variables": "OPENAI_API_KEY"
            }
          ]
        }
      },
      "environment": [
        "TAVILY_API_KEY"
      ]
    }
  }
}
-->