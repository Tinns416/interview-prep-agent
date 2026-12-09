"""求职/面试准备 Agent 的 HITL（人机协同）审批流测试。

覆盖两处人工卡点之一——评估报告生成前的 interrupt 审批：
- 未批准（reject）时不生成报告；
- 批准（approve）后基于面试记录生成报告并落库。

沿用 LangGraph interrupt + Command(resume=...) 机制，payload 结构与前端
审批弹窗兼容（type / question / tool_calls[].name / tool_calls[].args）。
"""

from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from react_agent import db
from react_agent.graph import AgentState, evaluator_node


def _seed_interview(user_id: str) -> int:
    """直接写库造一段已完成的面试记录，返回 session_id。"""
    db.init_db()
    session_id = db.insert(
        "interview_sessions",
        user_id=user_id,
        job_id=None,
        resume_id=None,
        status="active",
        started_at="2026-01-01T00:00:00",
    )
    db.insert(
        "interview_questions",
        user_id=user_id,
        session_id=session_id,
        category="技术深挖",
        question="介绍一下你对 RAG 的理解。",
        focus="检索增强原理",
        reference="向量检索 + 上下文注入",
    )
    db.insert(
        "interview_messages",
        session_id=session_id,
        role="assistant",
        content="请介绍一下你对 RAG 的理解。",
    )
    db.insert(
        "interview_messages",
        session_id=session_id,
        role="user",
        content="RAG 就是检索增强生成，先检索再让模型基于证据回答。",
    )
    return session_id


def _state(user_id: str, session_id: int) -> AgentState:
    return {
        "messages": [],
        "needs_approval": False,
        "rejected_tool_call_ids": [],
        "user_id": user_id,
        "active_session_id": session_id,
        "active_job_id": None,
        "active_resume_id": None,
    }


def test_should_continue_ends_without_tool_calls():
    """主管无路由调用时应直接结束（闲聊直答路径）。"""
    from langgraph.graph import END

    from react_agent.graph import should_continue

    state = {"messages": [SimpleNamespace(type="ai", content="你好", tool_calls=[])]}
    assert should_continue(state) == END


def _cleanup(user_id: str):
    conn = db.get_conn()
    with conn:
        conn.execute(
            "DELETE FROM interview_messages WHERE session_id IN "
            "(SELECT id FROM interview_sessions WHERE user_id=?)",
            (user_id,),
        )
        conn.execute("DELETE FROM interview_questions WHERE user_id=?", (user_id,))
        conn.execute("DELETE FROM reports WHERE user_id=?", (user_id,))
        conn.execute("DELETE FROM interview_sessions WHERE user_id=?", (user_id,))


def test_evaluator_interrupts_for_approval():
    """evaluator 节点必须先 interrupt 请求人工批准，payload 结构兼容前端。"""
    user_id = "hitl-eval-user"
    _cleanup(user_id)
    session_id = _seed_interview(user_id)

    # 单独构造 evaluator 子图，避免牵入 supervisor 的真实 LLM 调用
    from langgraph.graph import END, START, StateGraph

    test_graph = StateGraph(AgentState)
    test_graph.add_node("evaluator", evaluator_node)
    test_graph.add_edge(START, "evaluator")
    test_graph.add_edge("evaluator", END)
    app = test_graph.compile(checkpointer=MemorySaver())

    config = {"configurable": {"thread_id": "hitl-eval-1"}}
    result = app.invoke(_state(user_id, session_id), config)

    assert "__interrupt__" in result
    payload = result["__interrupt__"][0].value
    assert payload["type"] == "sensitive_tool_approval"
    assert "评估报告" in payload["question"]
    assert payload["tool_calls"][0]["name"] == "generate_report"
    assert payload["tool_calls"][0]["args"]["session_id"] == session_id


@pytest.mark.parametrize("decision,expected_report", [("reject", False), ("approve", True)])
def test_evaluator_resume_respects_decision(monkeypatch, decision, expected_report):
    """reject 不产出报告；approve 才生成并落库（LLM 调用打桩，避免网络依赖）。"""
    user_id = f"hitl-{decision}-user"
    _cleanup(user_id)
    session_id = _seed_interview(user_id)

    # 打桩 evaluator 内部使用的模型：返回固定评分 JSON
    fake_response = SimpleNamespace(
        content=(
            '{"per_question":[{"question":"RAG","score":80,'
            '"completeness":"完整","accuracy":"准确","structure":"清晰"}],'
            '"total_score":80,"strengths":["表达清晰"],"improvements":["深入原理"],'
            '"study_plan":["读 RAG 论文"]}'
        )
    )
    fake_model = SimpleNamespace(invoke=lambda messages: fake_response)
    import importlib

    graph_module = importlib.import_module("react_agent.graph")
    monkeypatch.setattr(graph_module, "_get_model", lambda key, tools, temperature=0: fake_model)

    from langgraph.graph import END, START, StateGraph

    test_graph = StateGraph(AgentState)
    test_graph.add_node("evaluator", evaluator_node)
    test_graph.add_edge(START, "evaluator")
    test_graph.add_edge("evaluator", END)
    app = test_graph.compile(checkpointer=MemorySaver())

    config = {"configurable": {"thread_id": f"hitl-{decision}"}}
    app.invoke(_state(user_id, session_id), config)  # 触发 interrupt
    result = app.invoke(Command(resume=decision), config)

    reports = db.list_reports(user_id)
    assert bool(reports) == expected_report
