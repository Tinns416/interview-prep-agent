"""运行可观测性：contextvar 运行上下文 + 节点级追踪装饰器 + 成本估算。

设计说明：
- current_user_id / current_run_id 用 contextvar 承载：graph 节点在 invoke 前
  set，工具函数（tools.py）内部 get，避免把 user_id 显式穿透到每个 @tool 签名。
- record_usage() 允许节点内部把「本步实际 tokens / RAG 命中数」写入 contextvar，
  tracked 装饰器在节点返回时读取并落 run_logs；装饰器自身也会从返回值消息里
  粗略估算 tokens（中文按 len(text)//2 近似），节点显式上报的数字优先。
- 成本按 deepseek-chat 牌价估算：输入 2 元/百万 token、输出 8 元/百万 token，
  常量为模块级，可按牌价调整。
- tracked 装饰器：计 latency、异常记 status="error"（错误摘要）后**重新抛出**，
  正常记 status="ok"。日志写入失败绝不影响节点本身。
"""

import functools
import time
from contextvars import ContextVar

from react_agent import db

# ------------------------- 运行上下文 -------------------------

current_user_id: ContextVar[str] = ContextVar("current_user_id", default="guest")
current_run_id: ContextVar[str] = ContextVar("current_run_id", default="")

# ------------------------- 成本常量（deepseek-chat，元/百万 token） -------------------------

COST_PER_MILLION_INPUT = 2.0
COST_PER_MILLION_OUTPUT = 8.0

# 节点内部通过 record_usage 上报的本步用量
_usage: ContextVar[dict | None] = ContextVar("usage", default=None)


def record_usage(tokens_in: int | None = None, tokens_out: int | None = None,
                 rag_hits: int | None = None) -> None:
    """节点/工具内部上报本步用量，tracked 装饰器读取后合并落库。

    多次调用为累加语义（rag_hits 亦累加）。
    """
    usage = dict(_usage.get() or {})
    if tokens_in is not None:
        usage["tokens_in"] = usage.get("tokens_in", 0) + tokens_in
    if tokens_out is not None:
        usage["tokens_out"] = usage.get("tokens_out", 0) + tokens_out
    if rag_hits is not None:
        usage["rag_hits"] = usage.get("rag_hits", 0) + rag_hits
    _usage.set(usage)


def estimate_messages_tokens(messages) -> tuple[int, int]:
    """从消息列表估算 (tokens_in, tokens_out)：in=全部输入消息长度，
    out=最后一条 AIMessage 长度。供 tracked 装饰器兜底使用。"""
    from langchain_core.messages import AIMessage  # 延迟导入，保持模块可独立编译

    in_chars = 0
    out_chars = 0
    for m in messages:
        content = getattr(m, "content", None)
        if content is None and isinstance(m, dict):
            content = m.get("content") or ""
        text = content if isinstance(content, str) else str(content or "")
        if isinstance(m, AIMessage) and m is messages[-1]:
            out_chars += len(text)
        else:
            in_chars += len(text)
    return in_chars // 2, out_chars // 2


def log_run(agent: str, model: str, tools: str, latency_ms: int,
            tokens_in: int, tokens_out: int, status: str,
            rag_hits: int, error: str = "") -> None:
    """写一条 run_logs：cost 按 deepseek-chat 牌价估算。"""
    cost = (tokens_in / 1_000_000) * COST_PER_MILLION_INPUT + (
        tokens_out / 1_000_000
    ) * COST_PER_MILLION_OUTPUT
    try:
        db.save_run_log(
            current_user_id.get(),
            run_id=current_run_id.get() or None,
            agent=agent,
            model=model,
            tools=tools,
            latency_ms=int(latency_ms),
            tokens_in=int(tokens_in),
            tokens_out=int(tokens_out),
            cost=round(cost, 6),
            status=status,
            rag_hits=int(rag_hits or 0),
            error=(error or "")[:500],
        )
    except Exception:  # noqa: BLE001 - 观测失败绝不影响业务
        pass


def tracked(agent_name: str, model: str = "", tools: str = ""):
    """节点函数装饰器：计 latency、估算 tokens、捕获异常并重新抛出。

    被装饰函数签名保持 (state) -> dict 不变；返回值里的 "messages" 用于
    兜底估算 tokens_in/tokens_out；节点内部若调用过 record_usage()，
    上报数字优先。
    """

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(state, *args, **kwargs):
            _usage.set(None)  # 每步重置用量
            start = time.monotonic()
            try:
                result = fn(state, *args, **kwargs)
            except Exception as e:  # noqa: BLE001 - 记录后重新抛出
                latency = int((time.monotonic() - start) * 1000)
                usage = _usage.get() or {}
                # langgraph 的 interrupt() 靠抛 GraphInterrupt 挂起流程，属正常控制流
                try:
                    from langgraph.errors import GraphInterrupt

                    is_interrupt = isinstance(e, GraphInterrupt)
                except Exception:  # noqa: BLE001
                    is_interrupt = False
                log_run(
                    agent=agent_name,
                    model=model,
                    tools=tools,
                    latency_ms=latency,
                    tokens_in=usage.get("tokens_in", 0),
                    tokens_out=usage.get("tokens_out", 0),
                    status="interrupted" if is_interrupt else "error",
                    rag_hits=usage.get("rag_hits", 0),
                    error="" if is_interrupt else f"{type(e).__name__}: {e}",
                )
                raise
            latency = int((time.monotonic() - start) * 1000)
            usage = _usage.get() or {}
            tokens_in = usage.get("tokens_in")
            tokens_out = usage.get("tokens_out")
            if tokens_in is None or tokens_out is None:
                est_in, est_out = estimate_messages_tokens(
                    (result or {}).get("messages", [])
                )
                tokens_in = tokens_in if tokens_in is not None else est_in
                tokens_out = tokens_out if tokens_out is not None else est_out
            log_run(
                agent=agent_name,
                model=model,
                tools=tools,
                latency_ms=latency,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                status="ok",
                rag_hits=usage.get("rag_hits", 0),
            )
            return result

        return wrapper

    return decorator
