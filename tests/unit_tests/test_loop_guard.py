"""回归测试：supervisor↔worker 死循环防护。

复现场景：用户在系统中没有任何已确认职位/简历时发起业务请求（如
"开始模拟面试流程"），主管路由到匹配工作员 → 匹配工作员返回
"缺少前置条件" → 主管必须立即结束本轮，而不是把同一任务反复派给
匹配工作员、不断重复同一句话。

修复前：
- 匹配工作员缺失前置条件时返回裸 AIMessage（无 call_* ToolMessage 哨兵）；
- should_continue 只检查 msgs[-2] 是否为 ToolMessage，但 _worker_result
  会先追加 ToolMessage 再追加 AIMessage，[-2] 实际是 AIMessage，守卫失效；
- 结果：主管无限次调用 call_match，模型输出反复重复。

修复后：
- 所有工作员错误分支都走 _worker_result 回填 call_* ToolMessage；
- supervisor 节点检测到工作员完成后直接结束、不再调用模型；
- should_continue 改为扫描最后一条用户消息之后是否存在 call_* ToolMessage。
"""

import importlib

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from react_agent import db

# 注意：react_agent/__init__.py 执行了 `from react_agent.graph import graph`，
# 会把包属性 graph 覆盖为编译对象，因此必须经 importlib 取真实模块。
g_module = importlib.import_module("react_agent.graph")


class _StubModel:
    """始终返回 call_match 工具调用的桩模型。

    若防循环守卫失效，主管会无限次调用 call_match，run 将永不结束；
    修复后必须且仅执行一次。
    """

    def invoke(self, messages):
        return AIMessage(
            content="我要调用匹配分析工具。",
            tool_calls=[
                {
                    "name": "call_match",
                    "args": {"query": "开始模拟面试流程"},
                    "id": "loop-guard-tc-1",
                    "type": "tool_call",
                }
            ],
        )


def test_supervisor_match_loop_terminates(monkeypatch):
    """无职位/简历时发起业务请求，必须且仅执行一次 match，随后结束。"""
    db.init_db()
    user_id = "loop-guard-user"
    monkeypatch.setattr(g_module, "_get_model", lambda *a, **k: _StubModel())

    result = g_module.graph.invoke(
        {
            "messages": [HumanMessage(content="开始模拟面试流程")],
            "user_id": user_id,
            "needs_approval": False,
            "rejected_tool_call_ids": [],
        },
        # 防御性上限：若防循环失效，会立刻抛 GraphRecursionError 而非无限挂起
        config={"recursion_limit": 20},
    )
    msgs = result["messages"]
    ai_routing_calls = [
        m
        for m in msgs
        if getattr(m, "type", "") == "ai" and getattr(m, "tool_calls", None)
    ]
    tool_names = [str(getattr(m, "name", "")) for m in msgs if isinstance(m, ToolMessage)]

    # 核心断言：整轮只出现一次路由调用、一次 call_match 回填
    assert len(ai_routing_calls) == 1
    assert tool_names.count("call_match") == 1

    # 最后一条消息是匹配工作员面向用户的"缺少前置条件"回复
    last = msgs[-1]
    assert isinstance(last, AIMessage)
    assert "职位和简历" in str(last.content)
    assert not getattr(last, "tool_calls", None)
