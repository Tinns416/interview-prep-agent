"""求职/面试准备 Agent —— Supervisor-Worker 多智能体图。

- Supervisor：判断用户意图，路由到对应 Worker（闲聊直接回答）
- jd_parser：解析 JD 原文 → 严格 JSON → parse_and_save_jd 落库（失败重试一次）
- match：JD 结构化 + 简历全文 + RAG 证据 → Markdown 匹配报告
- question_gen：基于 JD+简历+知识库生成 8-12 题，建会话并落库
- interview：模拟面试（上下文工程核心：只注入当前题+证据+最近对话，不注入全量历史）
- evaluator：interrupt HITL 批准后基于面试记录生成评估报告
- web_worker：公司近况等实时联网检索
- memory_node：执行 remember/forget 长期记忆工具

沿用既有骨架：AgentState、_sanitize_messages（DeepSeek 孤儿 tool_call 修复）、
ChatDeepSeek 模型工厂、_HIST_BUDGET 长对话窗口化、supervisor 防死循环兜底。
"""

import copy
import os
import re
from typing import Annotated, Any, Literal, TypedDict

from dotenv import load_dotenv  # 读取根目录 .env（OPENAI_API_KEY / TAVILY_API_KEY 等）
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek

from react_agent import db, observability, rag
from react_agent.tools import (
    extract_url,
    forget,
    forget_fact,
    load_job,
    load_memories,
    load_resume,
    parse_and_save_jd,
    rag_search,
    remember,
    remember_fact,
    save_questions,
    save_report,
    save_session_message,
    start_interview,
    web_search,
)

load_dotenv()

db.init_db()  # 幂等建表

from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

_MODEL_NAME = os.getenv("MODEL_NAME", "deepseek-chat")


# ==========================================
# 0. 消息净化（修复 DeepSeek 接口的强制校验）
# ==========================================
def _sanitize_messages(messages):
    """DeepSeek/OpenAI 硬性要求：任何带 tool_calls 的助手消息，其每个
    tool_call_id 之后都必须有对应的 ToolMessage，否则接口直接返回 400。

    本项目的路由工具(call_*_worker) 由主管调用、但永远不会被真正执行，因此
    历史消息里会留下“孤儿 tool_call”。发给模型前必须剥离无对应 ToolMessage
    的 tool_calls，否则第二次调用必报 400。"""
    responded_ids = {
        m.tool_call_id
        for m in messages
        if isinstance(m, ToolMessage) and getattr(m, "tool_call_id", None)
    }
    cleaned = []
    for m in messages:
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            valid_tc = [tc for tc in m.tool_calls if tc.get("id") in responded_ids]
            new_m = copy.copy(m)
            if valid_tc:
                new_m.tool_calls = valid_tc
            else:
                new_m.tool_calls = []
                if not new_m.content:
                    new_m.content = "(已调用路由工具)"
            cleaned.append(new_m)
        else:
            cleaned.append(m)
    return cleaned


# ==========================================
# 1. 定义状态（State）
# ==========================================
class AgentState(TypedDict):
    """图的状态结构，所有节点共享"""
    messages: Annotated[list, add_messages]  # 对话消息列表（自动追加）
    needs_approval: bool
    rejected_tool_call_ids: list[str]
    user_id: str  # 用于定位该用户的数据与长期记忆
    active_session_id: int | None  # 当前面试会话
    active_job_id: int | None      # 最近解析/使用的职位
    active_resume_id: int | None   # 最近使用的简历


# ==========================================
# 2. 路由工具（主管专用，用于分派任务）
# ==========================================
@tool
def call_jd_parser(query: str) -> str:
    """将「解析 JD/职位描述并入库」的任务转交给 JD 解析工作员。参数 query: 用户的原始请求（含 JD 全文）。"""
    return ""


@tool
def call_match(query: str) -> str:
    """将「JD 与简历匹配分析/差距分析」的任务转交给匹配分析工作员。参数 query: 用户的原始请求。"""
    return ""


@tool
def call_question_gen(query: str) -> str:
    """将「根据职位和简历生成面试预测题」的任务转交给出题工作员。参数 query: 用户的原始请求。"""
    return ""


@tool
def call_interview(query: str) -> str:
    """将「开始/继续模拟面试、回答面试问题」的任务转交给模拟面试工作员。参数 query: 用户的原始请求或回答。"""
    return ""


@tool
def call_evaluator(query: str) -> str:
    """将「生成本次模拟面试评估报告」的任务转交给评估工作员（需人工批准）。参数 query: 用户的原始请求。"""
    return ""


@tool
def call_web_worker(query: str) -> str:
    """将需要实时联网搜索的问题（如公司近况、行业资讯）转交给网络搜索工作员。参数 query: 要搜索的问题。"""
    return ""


routing_tools = [
    call_jd_parser,
    call_match,
    call_question_gen,
    call_interview,
    call_evaluator,
    call_web_worker,
]

# 主管额外绑定的记忆工具（由专门节点执行）
memory_tools = [remember, forget]

# 各工作员绑定的工具子集
match_tools = [load_job, load_resume, rag_search]
web_tools = [web_search, extract_url]


# ==========================================
# 3. 模型初始化（每个 Agent 独立）
# ==========================================
def _create_model(bind_tools_list, temperature=0):
    """创建模型实例并绑定指定的工具列表。

    使用 ChatDeepSeek 而非通用 ChatOpenAI：DeepSeek 的推理模型会在助手
    消息里返回 reasoning_content，且其 API 要求回传时原样带上该字段。
    temperature 默认 0：主管的路由决策必须确定性；worker 用 0.3。
    """
    model = ChatDeepSeek(
        model=_MODEL_NAME,
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1"),
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=temperature,
    )
    if bind_tools_list:
        return model.bind_tools(bind_tools_list)
    return model


_model_cache: dict[str, object] = {}


def _get_model(key: str, tools_list, temperature=0):
    if key not in _model_cache:
        _model_cache[key] = _create_model(tools_list, temperature)
    return _model_cache[key]


# ==========================================
# 4. 系统提示词
# ==========================================
SUPERVISOR_PROMPT = """你是「求职/面试准备助手」的主管，负责把用户请求分派给合适的工作员。
你可以调用以下路由工具：
- call_jd_parser：用户贴出 JD/职位描述原文，要求解析、录入职位
- call_match：用户要求做「职位 vs 简历」的匹配分析、差距分析、竞争力评估
- call_question_gen：用户要求根据职位和简历生成面试预测题/准备题目
- call_interview：用户要开始模拟面试、继续面试、或正在回答面试官的问题
- call_evaluator：用户要求生成面试评估报告
- call_web_worker：公司近况、融资、新闻等需要实时联网的信息

路由规则（必须严格遵守）：
1. 当用户“首次”提出上述业务请求时，必须调用对应路由工具，绝不能自己直接回答或说“我无法处理”。
2. 当工作员“已经返回结果”（对话中已出现工具结果消息）时，你必须直接总结并回答用户，
   绝对不能再调用任何路由工具，否则会陷入死循环。
3. 一次只能调用一个工作员。
4. 只有与业务无关的闲聊（问候、感谢、开放常识）才允许直接回答而不调用工具。
5. 用户问某公司近期动态/新闻时走 call_web_worker，不要凭记忆编造。
6. 当用户明确表达「请记住…/我叫…/我的目标是…」等应长期保留的信息时调用 remember；
   要求「忘记…」时调用 forget。
7. 每次会给你注入用户的长期记忆，回答时尽量利用；不要重复询问已知事实。
8. 面试相关流程依赖已确认的职位(job)与简历(resume)：若用户尚未提供，先引导其解析 JD 或保存简历。"""

JD_PARSER_PROMPT = """你是 JD 解析专家。把用户提供的职位描述原文解析为严格合法的 JSON（不带 markdown 围栏、不带注释、不带多余文字），字段：
{
  "skills": [{"name": "技能名", "level": "精通/熟练/了解", "weight": 1-5 的权重}],
  "responsibilities": ["职责描述", ...],
  "years": "经验年限要求（如 3-5年）",
  "education": "学历要求",
  "salary": "薪资范围",
  "nice_to_have": ["加分项", ...]
}
只输出 JSON 本身。"""

MATCH_PROMPT = """你是求职匹配分析专家。基于「JD 结构化信息 + 简历全文 + 知识库检索证据」，输出 Markdown 格式的匹配报告，必须包含：
1. 总分（0-100）与一句话结论；
2. 分项评分表（技能匹配/经验匹配/学历匹配/项目相关性/加分项）；
3. 差距清单：每条差距必须引用 JD 要求与简历/知识库中的具体证据；
4. 针对性建议。
需要职位或简历内容时用 load_job / load_resume / rag_search 工具获取，不要凭空编造。"""

QUESTION_GEN_PROMPT = """你是资深面试官，负责根据职位要求与候选人简历出面试预测题。
生成 8-12 道题，覆盖四类：技术深挖、项目经验、场景设计、HR 行为面。
输出严格 JSON 数组（不带围栏）：
[{"category": "...", "question": "...", "focus": "考察点", "reference": "参考答案要点"}, ...]"""

INTERVIEWER_PROMPT = """你是一位专业、友好的面试官，正在进行模拟面试。规则：
- 一次只问一个问题，紧跟当前题目；可对候选人的回答做一次简短追问或点评后再推进下一题；
- 点评要具体（哪里答得好、缺了什么），但保持口语化、简洁；
- 不要暴露题目编号、JSON 或系统上下文；
- 用中文。"""

EVALUATOR_PROMPT = """你是面试评估专家。基于完整面试问答记录与题目参考答案要点，逐题评分并输出严格 JSON（不带围栏）：
{
  "per_question": [{"question": "...", "score": 0-100, "completeness": "内容完整性点评", "accuracy": "技术准确性点评", "structure": "表达结构点评"}],
  "total_score": 0-100,
  "strengths": ["优势", ...],
  "improvements": ["改进建议", ...],
  "study_plan": ["下一步学习建议", ...]
}"""

WEB_WORKER_PROMPT = """你是网络搜索工作员，你能用以下工具：
- web_search(query)：实时联网搜索最新资讯/公司新闻/时效性事实。
- extract_url(url)：抓取并总结用户指定的网页链接正文。

基于工具结果给用户简洁、可信的回答，并注明来源 URL；若结果不足，如实说明。"""


# ==========================================
# 5. 辅助函数
# ==========================================
# C.1 长对话压缩阈值：超过则丢弃最早的历史，只保留最近若干条，避免超出上下文窗口
_HIST_BUDGET = 40


def _last_human_text(state: AgentState) -> str:
    for m in reversed(state["messages"]):
        if getattr(m, "type", "") == "human":
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


def _extract_json(text: str):
    """从模型输出中提取第一个 JSON 对象/数组（容忍 markdown 围栏与前后杂文）。"""
    import json as _json

    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S)
    try:
        return _json.loads(t)
    except Exception:
        pass
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        s, e = t.find(open_ch), t.rfind(close_ch)
        if s != -1 and e > s:
            try:
                return _json.loads(t[s : e + 1])
            except Exception:
                continue
    return None


def _windowed_history(state: AgentState):
    hist = _sanitize_messages(state["messages"])
    if len(hist) > _HIST_BUDGET:
        hist = hist[-_HIST_BUDGET:]
    return hist


def _run_tool_loop(model, tools_map, messages, max_rounds=3):
    """worker 内部的 ReAct 循环：模型产生 tool_calls 则执行并回填，直到给出最终回答。
    返回 (新增消息列表, 最终 AIMessage)。"""
    new_msgs = []
    for _ in range(max_rounds):
        response = model.invoke(messages)
        messages.append(response)
        new_msgs.append(response)
        tcs = getattr(response, "tool_calls", None)
        if not tcs:
            return new_msgs, response
        for tc in tcs:
            fn = tools_map.get(tc["name"])
            if fn is None:
                result = f"未知工具：{tc['name']}"
            else:
                try:
                    result = fn.invoke(tc["args"])
                except Exception as e:  # noqa: BLE001
                    result = f"工具执行失败：{e}"
            tm = ToolMessage(content=str(result), tool_call_id=tc["id"], name=tc["name"])
            messages.append(tm)
            new_msgs.append(tm)
    return new_msgs, messages[-1]


def _find_id(pattern: str, text: str) -> int | None:
    m = re.search(pattern, text or "", re.I)
    return int(m.group(1)) if m else None


def _find_field(pattern: str, text: str) -> str | None:
    m = re.search(pattern, text or "", re.I)
    return m.group(1).strip() if m else None


def _synthesize_tool_answer(result: Any) -> str:
    """把 web_worker 的工具结果裁剪为一条可见 AIMessage 正文（结果刷新后仍可读）。"""
    text = str(result or "").strip()
    if not text:
        return "（已联网检索，但未返回可展示的内容）"
    return text[:2000] + ("…" if len(text) > 2000 else "")


def _routing_call(state: AgentState):
    """取主管最近一次 call_*_worker 路由调用，用于回填 ToolMessage（防孤儿 tool_call 与死循环）。"""
    for m in reversed(state["messages"]):
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                if str(tc.get("name", "")).startswith("call_"):
                    return tc
    return None


def _worker_finished(state: AgentState) -> bool:
    """自上一条用户消息以来，是否已有工作员完成任务。"""
    msgs = state["messages"]
    # web_worker 等直接回填工具 ToolMessage 的情况
    if msgs and isinstance(msgs[-1], ToolMessage):
        return True
    for m in reversed(msgs):
        if getattr(m, "type", "") == "human":
            return False
        if isinstance(m, ToolMessage) and str(getattr(m, "name", "")).startswith("call_"):
            return True
    return False


def _worker_result(state: AgentState, content: str, **updates):
    """工作员产出：ToolMessage 回填路由调用（防孤儿 tool_call/死循环），
    再附一条 AIMessage 让正文对用户可见（前端 messages-tuple 会流式展示）。"""
    tc = _routing_call(state)
    out = dict(updates)
    msgs = []
    if tc is not None:
        msgs.append(ToolMessage(content=content, tool_call_id=tc["id"], name=tc["name"]))
    msgs.append(AIMessage(content=content))
    out["messages"] = msgs
    return out


# ==========================================
# 6. 节点函数（Nodes）
# ==========================================
def supervisor_node(state: AgentState):
    """主管节点：决定调用哪个工作员，或直接回答。"""
    observability.current_user_id.set(str(state.get("user_id", "guest")))
    user_id = state.get("user_id", "guest")

    # 结构性防死循环：工作员一旦完成（自最后一条用户消息后出现过 call_* 的
    # ToolMessage），主管直接结束本轮、不再调用模型。工作员的 AIMessage 已是
    # 面向用户的完整内容，主管二次路由只会导致 supervisor↔worker 死循环。
    if _worker_finished(state):
        return {"messages": []}

    memories = load_memories(user_id)
    memory_block = (
        "以下是关于该用户的长期记忆：\n- " + "\n- ".join(memories) if memories
        else "（该用户暂无长期记忆记录）"
    )
    hist = _windowed_history(state)
    messages = [
        {"role": "system", "content": SUPERVISOR_PROMPT},
        {"role": "system", "content": memory_block},
    ] + hist

    response = _get_model("supervisor", routing_tools + memory_tools, 0).invoke(messages)

    # 兜底：仅当“还没有任何工具结果”且主管未调用任何路由工具时强制重调一次。
    has_tool_result = any(isinstance(m, ToolMessage) for m in state["messages"])
    if (not getattr(response, "tool_calls", None)) and not has_tool_result:
        last_human = next(
            (m for m in reversed(state["messages"]) if getattr(m, "type", "") == "human"),
            None,
        )
        if last_human is not None:
            nudge = messages + [
                response,
                {
                    "role": "user",
                    "content": "你还没有调用任何路由工具。如果用户的问题属于 JD 解析/匹配分析/"
                    "出题/模拟面试/评估报告/联网搜索，请立即调用对应的路由工具，"
                    "即使对话里看不到前文（数据可能已在你的系统中，工作员会自行核对）；"
                    "若确实只是闲聊，再直接回答。",
                },
            ]
            response = _get_model("supervisor", routing_tools + memory_tools, 0).invoke(nudge)
    return {"messages": [response]}


# ---- 用 observability.tracked 包装主管（计 latency/tokens/异常） ----
supervisor_tracked = observability.tracked(
    "supervisor", model=_MODEL_NAME, tools=",".join(t.name for t in routing_tools + memory_tools)
)(supervisor_node)


@observability.tracked("jd_parser", model=_MODEL_NAME, tools="parse_and_save_jd")
def jd_parser_node(state: AgentState):
    """JD 解析工作员：LLM 输出严格 JSON → parse_and_save_jd 落库，失败重试一次。"""
    observability.current_user_id.set(str(state.get("user_id", "guest")))
    query = _last_human_text(state)
    model = _get_model("jd_parser", None, 0.3)
    messages = [
        {"role": "system", "content": JD_PARSER_PROMPT},
        {"role": "user", "content": "请解析以下职位描述：\n\n" + query},
    ]
    response = model.invoke(messages)
    company = _find_field(r"(?:公司|company)[：:\s]*([^\n，,。]+?)(?=\s+(?:职位|岗位|要求|职责|学历|薪资|title|company)|[，,。\n]|$)", query) or ""
    title = _find_field(r"(?:职位|岗位|title)[：:\s]*([^\n，,。]+?)(?=\s+(?:公司|要求|职责|学历|薪资|company|title)|[，,。\n]|$)", query) or ""
    result = parse_and_save_jd.invoke(
        {
            "company": company,
            "title": title,
            "jd_text": query,
            "parsed_json": response.content if isinstance(response.content, str) else str(response.content),
        }
    )
    # 失败恢复：JSON 校验不通过则把错误回喂模型重试一次
    if "重试" in result or "失败" in result:
        messages = messages + [
            response,
            {"role": "user", "content": f"上次输出未通过校验：{result}\n请修正后只输出合法 JSON。"},
        ]
        response = model.invoke(messages)
        result = parse_and_save_jd.invoke(
            {
                "company": company,
                "title": title,
                "jd_text": query,
                "parsed_json": response.content if isinstance(response.content, str) else str(response.content),
            }
        )
    updates = {}
    job_id = _find_id(r"job_id=(\d+)", result)
    if job_id:
        updates["active_job_id"] = job_id
    return _worker_result(state, result, **updates)


@observability.tracked("match", model=_MODEL_NAME, tools="load_job,load_resume,rag_search")
def match_node(state: AgentState):
    """匹配分析工作员：JD 结构化 + 简历全文 + RAG 证据 → Markdown 报告。"""
    observability.current_user_id.set(str(state.get("user_id", "guest")))
    query = _last_human_text(state)
    job_id = state.get("active_job_id") or _find_id(r"job[_\s-]?id\D{0,4}(\d+)", query)
    resume_id = state.get("active_resume_id") or _find_id(r"resume[_\s-]?id\D{0,4}(\d+)", query)
    if not job_id and not resume_id:
        return _worker_result(
            state,
            "做匹配分析前需要先有职位和简历：请先贴一段 JD 原文让我解析（解析后记得在职位页点「确认入库」），"
            "再到简历页保存一份简历，之后回复我即可继续。",
        )
    model = _get_model("match", match_tools, 0.3)
    tools_map = {t.name: t for t in match_tools}
    hint = (
        f"用户请求：{query}\n"
        f"已知 job_id={job_id or '（未提供，请向用户说明）'}，"
        f"resume_id={resume_id or '（未提供，请向用户说明）'}。"
        "请先用 load_job / load_resume 获取数据，再用 rag_search 补充证据，最后输出完整 Markdown 报告。"
    )
    messages = [
        {"role": "system", "content": MATCH_PROMPT},
        {"role": "user", "content": hint},
    ]
    new_msgs, final = _run_tool_loop(model, tools_map, messages)
    content = final.content if isinstance(final.content, str) else str(final.content)
    return _worker_result(state, content)


@observability.tracked("question_gen", model=_MODEL_NAME, tools="start_interview,save_questions,rag_search")
def question_gen_node(state: AgentState):
    """出题工作员：基于 JD+简历+知识库生成 8-12 题，建会话并落库。"""
    observability.current_user_id.set(str(state.get("user_id", "guest")))
    user_id = str(state.get("user_id", "guest"))
    query = _last_human_text(state)
    job_id = state.get("active_job_id") or _find_id(r"job[_\s-]?id\D{0,4}(\d+)", query)
    resume_id = state.get("active_resume_id") or _find_id(r"resume[_\s-]?id\D{0,4}(\d+)", query)
    # 一键入口只说"开始模拟面试"，没带 ID 时自动取最新已确认职位 / 最新简历
    if not job_id:
        _jobs = db.list_jobs(user_id, confirmed=1)
        if _jobs:
            job_id = _jobs[0]["id"]
    if not resume_id:
        _resumes = db.list_resumes(user_id)
        if _resumes:
            resume_id = _resumes[0]["id"]

    context_parts = []
    job_row = db.get_job(user_id, job_id) if job_id else None
    if job_row is not None and not job_row["confirmed"]:
        return _worker_result(
            state, f"该 JD（job_id={job_id}）尚未确认，请到职位页点「确认入库」后再出题。"
        )
    if job_row is not None:
        context_parts.append(f"职位要求：{job_row['company']} - {job_row['title']}\n结构化：{job_row['parsed_json']}")
    resume_row = db.get_resume(user_id, resume_id) if resume_id else None
    if resume_row is not None:
        context_parts.append(f"候选人简历：\n{(resume_row['raw_text'] or '')[:3000]}")
    if not context_parts:
        return _worker_result(
            state,
            "出题需要已确认的职位与简历：请先贴 JD 让我解析并在职位页确认，再到简历页保存简历，之后回复我即可。",
        )
    # RAG 补充证据（知识库检索，Top-4）
    try:
        hits = rag.search(user_id, (job_row["title"] if job_row else "") + " 技能 要求 项目", k=4)
        observability.record_usage(rag_hits=len(hits))
        if hits:
            context_parts.append(
                "知识库证据：\n" + "\n".join(f"- [{h['source']}] {h['text'][:200]}" for h in hits)
            )
    except Exception:  # noqa: BLE001 - RAG 失败不阻断出题
        pass

    model = _get_model("question_gen", None, 0.3)
    response = model.invoke(
        [
            {"role": "system", "content": QUESTION_GEN_PROMPT},
            {"role": "user", "content": "\n\n".join(context_parts) + "\n\n请输出 JSON 数组。"},
        ]
    )
    text = response.content if isinstance(response.content, str) else str(response.content)
    items = _extract_json(text)
    if not isinstance(items, list) or not items:
        return _worker_result(state, "题目生成失败：模型未输出有效 JSON 数组，请重试。")

    session_res = start_interview.invoke({"job_id": job_id or 0, "resume_id": resume_id or 0})
    session_id = _find_id(r"session_id=(\d+)", session_res)
    if not session_id:
        return _worker_result(state, f"创建面试会话失败：{session_res}")
    import json as _json

    save_res = save_questions.invoke(
        {"session_id": session_id, "questions_json": _json.dumps(items, ensure_ascii=False)}
    )
    lines = [f"已为「{job_row['title'] if job_row else '本次面试'}」生成 {len(items)} 道预测题（会话 {session_id}）：", ""]
    for i, it in enumerate(items, 1):
        lines.append(f"{i}. [{it.get('category', '综合')}] {it.get('question', '')}")
    lines.append("")
    lines.append("回复「开始模拟面试」即可逐题练习。" + ("" if "已保存" in save_res else f"\n（落库提示：{save_res}）"))
    return _worker_result(
        state,
        "\n".join(lines),
        active_session_id=session_id,
        active_job_id=job_id,
        active_resume_id=resume_id,
    )


@observability.tracked("interview", model=_MODEL_NAME, tools="save_session_message,rag_search")
def interview_node(state: AgentState):
    """模拟面试工作员（上下文工程核心）：
    不注入全量历史，只组装：面试官 system 提示 + 当前题目 + 关联 JD 条目 +
    rag_search Top-3 片段 + 最近 6 条本题对话。
    进度用会话消息数推算：每条 assistant 消息对应“已发出一题”。"""
    observability.current_user_id.set(str(state.get("user_id", "guest")))
    user_id = str(state.get("user_id", "guest"))
    session_id = state.get("active_session_id")
    if not session_id:
        # 兜底：取该用户最近一次进行中的会话
        rows = [r for r in db.list_sessions(user_id) if r["status"] == "active"]
        if rows:
            session_id = rows[0]["id"]
    if not session_id:
        return _worker_result(
            state,
            "还没有进行中的面试会话，请先让我根据职位和简历生成面试题目（出题）。",
        )
    questions = db.list_questions(user_id, session_id)
    if not questions:
        return _worker_result(
            state, f"会话 {session_id} 还没有题目，请先出题后再开始面试。"
        )

    msgs = db.list_session_messages(user_id, session_id)
    asked = sum(1 for m in msgs if m["role"] == "assistant")  # 已发出的题目数 = 进度

    # 无论面试是否已结束，先把刚收到的答案落库（否则最后一题的 user_answer 会丢失）
    user_answer = _last_human_text(state)
    if asked > 0 and user_answer:
        save_session_message.invoke({"session_id": session_id, "role": "user", "content": user_answer})
        msgs = db.list_session_messages(user_id, session_id)

    if asked >= len(questions):
        return _worker_result(
            state,
            f"本次模拟面试共 {len(questions)} 题已全部完成！回复「生成面试报告」即可查看评估结果。",
            active_session_id=session_id,
        )

    q = questions[asked]  # 当前要提问/追问推进的题目
    # 该题关联的 JD 条目
    jd_block = ""
    job_row = db.get_job(user_id, q["job_id"]) if q["job_id"] else None
    if job_row and job_row["parsed_json"]:
        jd_block = f"职位信息（供追问参考）：{job_row['company']} {job_row['title']}\n{job_row['parsed_json'][:1200]}"
    # rag_search Top-3 片段
    rag_block = ""
    try:
        hits = rag.search(user_id, q["question"], k=3)
        observability.record_usage(rag_hits=len(hits))
        if hits:
            rag_block = "参考资料：\n" + "\n".join(f"- {h['text'][:200]}" for h in hits)
    except Exception:  # noqa: BLE001
        pass
    # 最近 6 条本题对话（简单取全会话最近 6 条）
    recent = msgs[-6:]
    conv_block = "\n".join(
        f"{'面试官' if m['role'] == 'assistant' else '候选人'}：{m['content'][:400]}" for m in recent
    )

    parts = [INTERVIEWER_PROMPT]
    if jd_block:
        parts.append(jd_block)
    if rag_block:
        parts.append(rag_block)
    parts.append(
        f"当前题目（第 {asked + 1}/{len(questions)} 题，类别：{q['category'] or '综合'}）：\n{q['question']}\n"
        f"考察点：{q['focus'] or '（无）'}"
    )
    if asked > 0 and user_answer:
        parts.append(
            f"候选人刚回答了上一题。请先用 1-2 句简评上一题回答，再提出当前题目。\n最近对话：\n{conv_block}"
        )
    else:
        parts.append("这是面试开始。请简短开场并提出当前题目。")

    model = _get_model("interview", None, 0.3)
    response = model.invoke(
        [{"role": "system", "content": "\n\n".join(parts)}, {"role": "user", "content": user_answer or "（开始面试）"}]
    )
    content = response.content if isinstance(response.content, str) else str(response.content)
    save_session_message.invoke({"session_id": session_id, "role": "assistant", "content": content})
    return _worker_result(state, content, active_session_id=session_id)


@observability.tracked("evaluator", model=_MODEL_NAME, tools="save_report")
def evaluator_node(state: AgentState):
    """评估工作员：interrupt HITL 批准 → 读全量面试记录 → LLM 评分 → save_report。"""
    observability.current_user_id.set(str(state.get("user_id", "guest")))
    user_id = str(state.get("user_id", "guest"))
    query = _last_human_text(state)
    session_id = state.get("active_session_id") or _find_id(r"session[_\s-]?id\D{0,4}(\d+)", query)
    if not session_id:
        rows = db.list_sessions(user_id)
        session_id = rows[0]["id"] if rows else None
    if not session_id or not db.list_session_messages(user_id, session_id):
        return _worker_result(
            state, "还没有可评估的面试记录：请先完成一轮模拟面试，再让我生成报告。"
        )

    # HITL：payload 结构与前端审批弹窗兼容（读 question 与 tool_calls[].name/args）
    decision = interrupt({
        "type": "sensitive_tool_approval",
        "question": "即将基于本次面试记录生成评估报告，请确认面试记录范围无误并批准生成。",
        "tool_calls": [
            {"tool_call_id": "report_confirm", "name": "generate_report", "args": {"session_id": session_id}}
        ],
    })
    if decision != "approve":
        return _worker_result(state, "已取消生成面试评估报告。随时可以再次要求生成。")

    msgs = db.list_session_messages(user_id, session_id)
    questions = db.list_questions(user_id, session_id)
    transcript = "\n".join(
        f"{'面试官' if m['role'] == 'assistant' else '候选人'}：{m['content']}" for m in msgs
    )[:12000]
    ref_block = "\n".join(
        f"- {q['question']}\n  考察点：{q['focus'] or ''}\n  参考要点：{q['reference'] or ''}" for q in questions
    )
    model = _get_model("evaluator", None, 0.3)
    response = model.invoke(
        [
            {"role": "system", "content": EVALUATOR_PROMPT},
            {
                "role": "user",
                "content": f"题目与参考答案：\n{ref_block}\n\n完整面试记录：\n{transcript}\n\n请输出评分 JSON。",
            },
        ]
    )
    text = response.content if isinstance(response.content, str) else str(response.content)
    data = _extract_json(text) or {"raw": text, "total_score": 0}
    total = float(data.get("total_score") or 0)
    import json as _json

    save_res = save_report.invoke(
        {"session_id": session_id, "content_json": _json.dumps(data, ensure_ascii=False), "total_score": total}
    )
    # 渲染 Markdown 报告
    lines = [f"# 模拟面试评估报告（会话 {session_id}）", "", f"**总分：{total:.0f} / 100**", ""]
    for i, pq in enumerate(data.get("per_question") or [], 1):
        lines.append(f"## 第 {i} 题（{pq.get('score', '?')} 分）")
        lines.append(f"{pq.get('question', '')}")
        for k, label in (("completeness", "内容完整性"), ("accuracy", "技术准确性"), ("structure", "表达结构")):
            if pq.get(k):
                lines.append(f"- {label}：{pq[k]}")
        lines.append("")
    if data.get("strengths"):
        lines.append("## 优势")
        lines += [f"- {s}" for s in data["strengths"]]
        lines.append("")
    if data.get("improvements"):
        lines.append("## 改进建议")
        lines += [f"- {s}" for s in data["improvements"]]
        lines.append("")
    if data.get("study_plan"):
        lines.append("## 学习建议")
        lines += [f"- {s}" for s in data["study_plan"]]
        lines.append("")
    lines.append(f"（{save_res}）")
    return _worker_result(state, "\n".join(lines))


@observability.tracked("web_worker", model=_MODEL_NAME, tools="web_search,extract_url")
def web_worker_node(state: AgentState):
    """网络搜索工作员：调用 web_search / extract_url 工具。"""
    observability.current_user_id.set(str(state.get("user_id", "guest")))
    messages = [{"role": "system", "content": WEB_WORKER_PROMPT}] + _windowed_history(state)
    response = _get_model("web", web_tools, 0.3).invoke(messages)

    if getattr(response, "tool_calls", None):
        _tool_map = {"web_search": web_search, "extract_url": extract_url}
        out_msgs = [response]
        for tool_call in response.tool_calls:
            fn = _tool_map.get(tool_call["name"])
            if fn is None:
                continue
            result = fn.invoke(tool_call["args"])
            out_msgs.append(
                ToolMessage(content=result, tool_call_id=tool_call["id"], name=tool_call["name"])
            )
        # 模型只发 tool_call、未产出正文时，追加一条可见 AIMessage，
        # 否则前端只渲染 ai/human，刷新后联网结果会不可见。
        if not (response.content or "").strip():
            out_msgs.append(
                AIMessage(content=_synthesize_tool_answer(out_msgs[-1].content))
            )
        return {"messages": out_msgs}
    return {"messages": [response]}


def memory_node(state: AgentState):
    """执行记忆工具（remember / forget），写入该用户的长期记忆。

    执行后额外追加一条可见 AIMessage，避免「刷新即消失」：
    前端只渲染 ai/human 消息，若只返回 ToolMessage，结果在页面刷新时不可见。
    """
    user_id = state.get("user_id", "guest")
    last = state["messages"][-1] if state["messages"] else None
    out = []
    summary = []
    if hasattr(last, "tool_calls") and last.tool_calls:
        for tc in last.tool_calls:
            name = tc.get("name")
            args = tc.get("args", {}) or {}
            if name == "remember":
                result = remember_fact(user_id, args.get("fact", ""))
                summary.append(f"已记录：{args.get('fact', '')[:60]}")
            elif name == "forget":
                result = forget_fact(user_id, args.get("subject", ""))
                summary.append(f"已遗忘：{args.get('subject', '')[:60]}")
            else:
                continue
            out.append(ToolMessage(content=result, tool_call_id=tc["id"], name=name))
    if not out and hasattr(last, "tool_calls") and last.tool_calls:
        tc = last.tool_calls[0]
        out.append(ToolMessage(content="（无记忆操作）", tool_call_id=tc["id"], name="memory"))
        summary.append("（无记忆操作）")
    # 追加可见正文，保证刷新后仍能看到记忆变更
    out.append(AIMessage(content="\n".join(summary) if summary else "已更新长期记忆。"))
    return {"messages": out}


# ==========================================
# 7. 路由函数（Router）
# ==========================================
def should_continue(
    state: AgentState,
) -> Literal["jd_parser", "match", "question_gen", "interview", "evaluator", "web_worker", "memory_node", END]:
    """根据主管的最后一条消息决定去向。"""
    msgs = state["messages"]
    last_msg = msgs[-1]

    # 结构性防死循环：自最后一条用户消息之后，只要出现过工作员回填的
    # call_* ToolMessage，就说明该任务已处理完——无论主管这次是否又产生了
    # tool_calls，都强制结束交还给用户（防止 supervisor↔worker 死循环）。
    # 注：不能只看 msgs[-2]，因为 _worker_result 会追加 ToolMessage 之后再
    # 追加一条 AIMessage，[-2] 可能是 AIMessage 而非 ToolMessage。
    for m in reversed(msgs):
        if getattr(m, "type", "") == "human":
            break
        if isinstance(m, ToolMessage) and str(getattr(m, "name", "")).startswith("call_"):
            return END

    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        tool_name = last_msg.tool_calls[0]["name"]
        return {
            "call_jd_parser": "jd_parser",
            "call_match": "match",
            "call_question_gen": "question_gen",
            "call_interview": "interview",
            "call_evaluator": "evaluator",
            "call_web_worker": "web_worker",
            "remember": "memory_node",
            "forget": "memory_node",
        }.get(tool_name, END)
    return END


# ==========================================
# 8. 构建图（Graph）
# ==========================================
builder = StateGraph(AgentState)

# 添加节点
builder.add_node("supervisor", supervisor_tracked)
builder.add_node("jd_parser", jd_parser_node)
builder.add_node("match", match_node)
builder.add_node("question_gen", question_gen_node)
builder.add_node("interview", interview_node)
builder.add_node("evaluator", evaluator_node)
builder.add_node("web_worker", web_worker_node)
builder.add_node("memory_node", memory_node)

# 入口
builder.set_entry_point("supervisor")

# 所有工作员执行完后都回到主管
for _w in ("jd_parser", "match", "question_gen", "interview", "evaluator", "web_worker", "memory_node"):
    builder.add_edge(_w, "supervisor")

# 条件边：从主管出发，根据工具调用路由
builder.add_conditional_edges(
    "supervisor",
    should_continue,
    {
        "jd_parser": "jd_parser",
        "match": "match",
        "question_gen": "question_gen",
        "interview": "interview",
        "evaluator": "evaluator",
        "web_worker": "web_worker",
        "memory_node": "memory_node",
        END: END,
    },
)

# 编译图
graph = builder.compile()
