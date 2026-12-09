"""Agent 工具集：长期记忆、联网搜索 + 求职面试领域工具。

- 记忆类（remember/forget 及底层函数）：**Redis 存储 + 分布式锁**（多实例安全）。
  改造前：本地 .memories/{user}.json + 进程内 threading.RLock。
    问题：多实例部署下 ① RLock 跨不了进程，两个实例会同时读改写同一用户记忆
          ② 记忆文件在各实例本地磁盘，根本不共享 → 丢数据。
  改造后：记忆存 Redis LIST（多实例共享），并发保护用 Redis 分布式锁。
    本地文件保留为降级备份（Redis 挂了仍能读写）。
- web_search / extract_url：Tavily 实时联网（需 TAVILY_API_KEY，缺失友好降级）；
- 领域工具（rag_search / save_resume / parse_and_save_jd / load_job / load_resume /
  save_questions / start_interview / save_session_message / end_interview /
  save_report）：全部经 db.py 落库（按 current_user_id 隔离），RAG 走 rag.py。
  工具内部 try/except 返回人类可读错误串，绝不向图抛异常。

user_id 通过 observability.current_user_id contextvar 传递：graph 节点在
invoke 前 set，工具内部 get。
"""

import json
import os
import tempfile
import threading

from langchain_core.tools import tool

from react_agent import db, observability, rag, redis_client
from react_agent.lock import RedisLock

# 降级用的进程内锁：仅在 Redis 不可用时启用
_mem_lock = threading.RLock()


# ------------------------- 长期记忆（Redis 存储 + 本地备份） -------------------------
_MEM_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    ".memories",
)


def _mem_path(user_id: str) -> str:
    return os.path.join(_MEM_DIR, f"{user_id}.json")


def _mem_redis_key(user_id: str) -> str:
    return redis_client.key("memory", str(user_id))


def _mem_lock_name(user_id: str) -> str:
    """记忆锁名：按用户粒度加锁，不同用户互不阻塞。"""
    return f"mem:{user_id}"


def _load_from_file(user_id: str) -> list[str]:
    """降级路径：从本地文件读记忆。"""
    try:
        with open(_mem_path(user_id), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def load_memories(user_id: str) -> list[str]:
    """读取某用户的长期记忆列表。

    优先读 Redis（多实例共享）；Redis 不可用时回退本地文件。
    平滑迁移：Redis 中无数据但本地文件有时，自动导入一次。
    """
    client = redis_client.get_client()
    if client is None:
        return _load_from_file(user_id)
    try:
        key = _mem_redis_key(user_id)
        if client.exists(key) == 0:
            legacy = _load_from_file(user_id)
            if legacy:
                client.rpush(key, *legacy)  # 一次性迁移历史记忆
                return legacy
            return []
        return list(client.lrange(key, 0, -1))
    except Exception:
        return _load_from_file(user_id)


def save_memories(user_id: str, facts: list[str]) -> None:
    """全量保存记忆列表。

    注意：本函数不加锁，调用方（remember_fact/forget_fact）必须已持有分布式锁。
    用 pipeline 保证「清空 + 重写」作为一个事务执行，避免并发读到空列表。
    """
    client = redis_client.get_client()
    if client is not None:
        try:
            key = _mem_redis_key(user_id)
            pipe = client.pipeline()
            pipe.delete(key)
            if facts:
                pipe.rpush(key, *facts)
            pipe.execute()
        except Exception:
            pass

    # 本地文件备份（Redis 挂掉后还能读回）
    try:
        path = _mem_path(user_id)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = json.dumps(facts, ensure_ascii=False, indent=2).encode("utf-8")
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except Exception:
            try:
                os.remove(tmp)
            except OSError:
                pass
    except Exception:
        pass


def _acquire_mem_lock(user_id: str):
    """获取记忆锁。返回 (锁对象或 None, 是否已获取)。

    Redis 可用 → Redis 分布式锁（跨实例互斥，带看门狗续期）
    Redis 不可用 → 进程内 RLock（降级，只在单实例内互斥）
    """
    if redis_client.get_client() is not None:
        lock = RedisLock(_mem_lock_name(user_id), ttl_ms=10_000,
                         wait_timeout=5.0, auto_renew=True)
        return lock, lock.acquire()
    return None, _mem_lock.acquire()


def _release_mem_lock(lock, acquired: bool) -> None:
    if lock is None:
        if acquired:
            try:
                _mem_lock.release()
            except RuntimeError:
                pass
        return
    if acquired:
        try:
            lock.release()
        except Exception:
            pass


def remember_fact(user_id: str, fact: str) -> str:
    """为指定用户记录一条长期记忆（分布式锁保护，多实例安全）。"""
    lock, acquired = _acquire_mem_lock(user_id)
    if not acquired:
        return "记忆正被其他请求修改，请稍后重试。"
    try:
        facts = load_memories(user_id)
        fact = " ".join((fact or "").split())
        if not fact:
            return "没有可记住的内容。"
        if fact not in facts:
            facts.append(fact)
            save_memories(user_id, facts)
            return f"已记住：{fact}"
        return f"这条已经记住了：{fact}"
    finally:
        _release_mem_lock(lock, acquired)


def forget_fact(user_id: str, subject: str) -> str:
    """为指定用户删除一条长期记忆（分布式锁保护，多实例安全）。"""
    lock, acquired = _acquire_mem_lock(user_id)
    if not acquired:
        return "记忆正被其他请求修改，请稍后重试。"
    try:
        facts = load_memories(user_id)
        remaining = [f for f in facts if subject not in f]
        if len(remaining) == len(facts):
            return f"没有找到包含「{subject}」的记忆。"
        save_memories(user_id, remaining)
        return f"已遗忘与「{subject}」相关的记忆。"
    finally:
        _release_mem_lock(lock, acquired)


@tool
def remember(fact: str) -> str:
    """记录一条关于用户的长期记忆，未来会话都能记得。

    当用户明确要求「记住…」，或表达出值得长期记住的个人信息/偏好时使用。
    参数 fact: 要记住的事实（简洁的一句话）。
    """
    # 该工具仅用于向模型暴露调用方式；真实落库由 graph 的 memory_node 以用户标识执行
    return remember_fact("guest", fact)


@tool
def forget(subject: str) -> str:
    """删除一条已记录的长期记忆。参数 subject: 想要遗忘的记忆关键词或原句。"""
    return forget_fact("guest", subject)


# ------------------------- 联网搜索（Tavily） -------------------------

def _tavily_client():
    """按需构造 Tavily 客户端；未配置 key 时返回 None 而非抛异常。"""
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        return None
    from tavily import (  # 延迟导入，避免无 key 时启动即报错
        TavilyClient,
    )

    return TavilyClient(api_key=key)


@tool
def web_search(query: str) -> str:
    """实时联网搜索。当用户询问最新资讯、新闻话题、时效性事实、需要访问互联网信息时使用。

    参数 query: 要去搜索的关键词或问题（中英文均可）。
    """
    client = _tavily_client()
    if client is None:
        return "（未配置网络搜索）请先设置环境变量 TAVILY_API_KEY，再使用联网搜索功能。"
    try:
        result = client.search(query=query, max_results=5, search_depth="basic")
        results = result.get("results", [])
        if not results:
            return "没有搜索到与「%s」相关的内容。" % query
        lines = [f"关于「{query}」的搜索结果：", ""]
        for r in results[:5]:
            title = (r.get("title") or "").strip()
            url = (r.get("url") or "").strip()
            content = " ".join((r.get("content") or "").split())
            snippet = content[:300]
            lines.append(f"- {title}")
            lines.append(f"  来源:{url}")
            if snippet:
                lines.append(f"  {snippet}")
            lines.append("")
        return "\n".join(lines).strip()
    except Exception as e:  # noqa: BLE001 - 返回给模型而非中断
        return f"搜索失败：{str(e)}"


@tool
def extract_url(url: str) -> str:
    """抓取并总结一个网页 URL 的正文内容（Tavily extract）。

    当用户贴出一个链接、要求「总结/摘要这个页面」「这个链接讲了什么」时使用。
    Tavily extract 会返回为 AI 清洗过的页面正文片段。
    """
    client = _tavily_client()
    if client is None:
        return "（未配置网络搜索）请先设置环境变量 TAVILY_API_KEY，再使用链接摘要功能。"
    try:
        result = client.extract(urls=[url])
        cleaned = (result.get("results") or [])
        if not cleaned:
            errors = "；".join(
                (e.get("error") or "") for e in (result.get("failed_results") or [])
            )
            return f"未能抓取 {url}" + (f"（原因：{errors}）" if errors else "")
        raw = cleaned[0].get("raw_content") or ""
        text = " ".join(raw.split())
        if not text:
            return f"页面 {url} 没有可提取的正文。"
        # 截断，避免把过大正文塞进上下文
        budget = 4000
        snippet = text if len(text) <= budget else text[:budget] + "\n…（已截断）"
        return f"「{url}」网页正文摘要（截取前 {budget} 字）：\n{snippet}"
    except Exception as e:  # noqa: BLE001
        return f"链接摘要失败：{str(e)}"


# ------------------------- 领域工具：RAG 检索 -------------------------

@tool
def rag_search(query: str, category: str = "") -> str:
    """在用户知识库中做混合检索：向量 + BM25 双路召回、RRF 融合、交叉编码器重排。

    检索范围 = 用户私有库（简历、已入库 JD、上传文档）+ 公共知识库（已灌入的
    领域语料，标注为公共知识库）。
    参数 query: 检索问题或关键词；
    参数 category: 可选，限定检索范围，取值 resume / jd / knowledge，留空则全部。
    返回 Top-5 相关片段（带来源与所属层标注）。需要引用用户资料或领域知识中的
    具体内容时使用。
    """
    user_id = observability.current_user_id.get()
    try:
        hits = rag.hybrid_search(user_id, query, k=5, min_score=0.30)
        observability.record_usage(rag_hits=len(hits))
        if not hits:
            return "知识库中没有检索到与「%s」相关的内容。" % query
        lines = [f"知识库检索「{query}」的结果：", ""]
        for i, h in enumerate(hits, 1):
            src = h.get("source") or h.get("doc_id") or "未知来源"
            section = f"（{h['section']}）" if h.get("section") else ""
            layer = "公共知识库" if h.get("owner") == "public" else "我的资料"
            text = " ".join((h.get("text") or "").split())[:500]
            lines.append(f"{i}. [来源: {src}{section} · {layer}，相关度 {h.get('score', 0):.2f}]")
            lines.append(f"   {text}")
            lines.append("")
        return "\n".join(lines).strip()
    except Exception as e:  # noqa: BLE001
        return f"知识库检索失败：{str(e)}"


# ------------------------- 领域工具：简历 -------------------------

@tool
def save_resume(title: str, text: str) -> str:
    """保存用户简历原文：写入 resumes 表并向量化入知识库（category=resume）。

    参数 title: 简历标题（如「后端工程师-张三」）；
    参数 text: 简历全文纯文本。
    用户提供简历内容或上传简历解析出文本后使用。
    """
    user_id = observability.current_user_id.get()
    try:
        if not (text or "").strip():
            return "保存失败：简历正文为空。"
        resume_id = db.insert(
            "resumes", user_id=user_id, title=title or "未命名简历",
            raw_text=text, created_at=db._now(),
        )
        doc_id = f"resume-{resume_id}"
        chunks = rag.ingest_text(user_id, doc_id, "resume", title or doc_id, text)
        db.insert(
            "kb_docs", user_id=user_id, doc_id=doc_id, category="resume",
            source=title or doc_id, created_at=db._now(),
        )
        return f"简历已保存（resume_id={resume_id}），并向量化 {chunks} 块入库。"
    except Exception as e:  # noqa: BLE001
        return f"保存简历失败：{str(e)}"


@tool
def load_resume(resume_id: int) -> str:
    """按 ID 读取当前用户已保存的简历全文。参数 resume_id: 简历 ID。"""
    user_id = observability.current_user_id.get()
    try:
        row = db.get_resume(user_id, resume_id)
        if row is None:
            return f"未找到 ID 为 {resume_id} 的简历（可能不属于当前用户）。"
        return f"【简历 {row['id']}：{row['title'] or '未命名'}】\n{row['raw_text'] or '（空）'}"
    except Exception as e:  # noqa: BLE001
        return f"读取简历失败：{str(e)}"


# ------------------------- 领域工具：JD 解析入库 -------------------------

_REQUIRED_JD_FIELDS = ("skills", "responsibilities")


@tool
def parse_and_save_jd(company: str, title: str, jd_text: str, parsed_json: str) -> str:
    """把 LLM 解析好的 JD 结构化结果校验后写入 jobs 表（待确认）并向量化入库。

    参数 company: 公司名称；title: 职位名称；jd_text: JD 原文；
    参数 parsed_json: 结构化 JSON 字符串，字段必须包含：
      skills: [{name, level, weight}]、responsibilities: [字符串]、
      years（经验要求）、education（学历要求）、salary（薪资）、nice_to_have: [字符串]。
    若返回 JSON 校验错误，请修正 parsed_json 后重试。
    """
    user_id = observability.current_user_id.get()
    try:
        try:
            data = json.loads(parsed_json)
        except (json.JSONDecodeError, TypeError) as e:
            return (
                f"parsed_json 不是合法 JSON（{e}）。请输出严格合法的 JSON 字符串后重试，"
                "不要带 markdown 代码围栏或注释。"
            )
        if not isinstance(data, dict):
            return "parsed_json 必须是一个 JSON 对象（{...}），请修正后重试。"
        missing = [k for k in _REQUIRED_JD_FIELDS if k not in data]
        if missing:
            return (
                f"parsed_json 缺少必需字段：{missing}。请补全 skills 与 responsibilities 后重试。"
            )
        job_id = db.insert(
            "jobs", user_id=user_id, company=company or "", title=title or "",
            raw_text=jd_text or "", parsed_json=json.dumps(data, ensure_ascii=False),
            confirmed=0, created_at=db._now(),
        )
        source = f"{company}-{title}".strip("-") or f"job-{job_id}"
        chunks = rag.ingest_text(user_id, f"job-{job_id}", "jd", source, jd_text or "")
        db.insert(
            "kb_docs", user_id=user_id, doc_id=f"job-{job_id}", category="jd",
            source=source, created_at=db._now(),
        )
        return (
            f"JD 已保存（job_id={job_id}，向量化 {chunks} 块），当前为待确认状态。"
            "请到职位页确认该 JD 解析结果。"
        )
    except Exception as e:  # noqa: BLE001
        return f"保存 JD 失败：{str(e)}"


@tool
def load_job(job_id: int) -> str:
    """按 ID 读取当前用户已确认入库的职位（JD）结构化信息与原文。

    参数 job_id: 职位 ID。未确认的 JD 不可用于分析。
    """
    user_id = observability.current_user_id.get()
    try:
        row = db.get_job(user_id, job_id)
        if row is None:
            return f"未找到 ID 为 {job_id} 的职位（可能不属于当前用户）。"
        if not row["confirmed"]:
            return f"该 JD（job_id={job_id}）尚未确认，请到职位页确认后再使用。"
        return (
            f"【职位 {row['id']}：{row['company']} - {row['title']}】\n"
            f"结构化解析：{row['parsed_json'] or '（无）'}\n"
            f"JD 原文：\n{row['raw_text'] or '（空）'}"
        )
    except Exception as e:  # noqa: BLE001
        return f"读取职位失败：{str(e)}"


# ------------------------- 领域工具：面试会话 -------------------------

@tool
def start_interview(job_id: int, resume_id: int) -> str:
    """创建一次模拟面试会话（关联职位与简历），返回 session_id。

    参数 job_id: 已确认的职位 ID；参数 resume_id: 简历 ID。
    出题或开始模拟面试前调用。
    """
    user_id = observability.current_user_id.get()
    try:
        session_id = db.insert(
            "interview_sessions", user_id=user_id, job_id=job_id,
            resume_id=resume_id, status="active", started_at=db._now(),
        )
        return f"面试会话已创建（session_id={session_id}）。"
    except Exception as e:  # noqa: BLE001
        return f"创建面试会话失败：{str(e)}"


@tool
def save_questions(session_id: int, questions_json: str) -> str:
    """把生成的面试题目批量写入 interview_questions 表。

    参数 session_id: 面试会话 ID；
    参数 questions_json: JSON 数组字符串，每个元素含
      category（技术深挖/项目经验/场景设计/HR行为面）、question、focus（考察点）、reference（参考答案要点）。
    """
    user_id = observability.current_user_id.get()
    try:
        try:
            items = json.loads(questions_json)
        except (json.JSONDecodeError, TypeError) as e:
            return f"questions_json 不是合法 JSON（{e}）。请输出严格 JSON 数组后重试。"
        if not isinstance(items, list) or not items:
            return "questions_json 必须是非空 JSON 数组（[{...}]），请修正后重试。"
        row = db.get_session(user_id, session_id)
        if row is None:
            return f"未找到 session_id={session_id} 的面试会话。"
        count = 0
        for it in items:
            if not isinstance(it, dict) or not (it.get("question") or "").strip():
                continue
            db.insert(
                "interview_questions", user_id=user_id, session_id=session_id,
                job_id=row["job_id"], category=it.get("category", ""),
                question=it.get("question", ""), focus=it.get("focus", ""),
                reference=it.get("reference", ""), created_at=db._now(),
            )
            count += 1
        if count == 0:
            return "没有任何有效题目（每项需含非空 question 字段）。"
        return f"已保存 {count} 道面试题目到会话 {session_id}。"
    except Exception as e:  # noqa: BLE001
        return f"保存题目失败：{str(e)}"


@tool
def save_session_message(session_id: int, role: str, content: str) -> str:
    """把一条面试对话消息（role=user 候选人回答 / role=assistant 面试官发言）写入会话记录。

    参数 session_id: 会话 ID；role: user/assistant；content: 消息内容。
    """
    user_id = observability.current_user_id.get()
    try:
        if (role or "") not in ("user", "assistant"):
            return "role 仅支持 user 或 assistant。"
        row = db.get_session(user_id, session_id)
        if row is None:
            return f"未找到 session_id={session_id} 的面试会话。"
        msg_id = db.insert(
            "interview_messages", session_id=session_id, role=role,
            content=content or "", created_at=db._now(),
        )
        return f"消息已记录（message_id={msg_id}）。"
    except Exception as e:  # noqa: BLE001
        return f"记录消息失败：{str(e)}"


@tool
def end_interview(session_id: int) -> str:
    """结束一次模拟面试会话（status=finished，记录结束时间）。参数 session_id: 会话 ID。"""
    user_id = observability.current_user_id.get()
    try:
        n = db.update(
            "interview_sessions", session_id, user_id=user_id,
            status="finished", ended_at=db._now(),
        )
        if not n:
            return f"未找到 session_id={session_id} 的面试会话。"
        return f"会话 {session_id} 已结束。"
    except Exception as e:  # noqa: BLE001
        return f"结束会话失败：{str(e)}"


@tool
def save_report(session_id: int, content_json: str, total_score: float) -> str:
    """保存面试评估报告到 reports 表。

    参数 session_id: 会话 ID；
    参数 content_json: 报告结构化 JSON（逐题评分、优势、改进、学习建议等）；
    参数 total_score: 总分（0-100）。
    """
    user_id = observability.current_user_id.get()
    try:
        try:
            data = json.loads(content_json)
        except (json.JSONDecodeError, TypeError) as e:
            return f"content_json 不是合法 JSON（{e}）。请修正后重试。"
        row = db.get_session(user_id, session_id)
        if row is None:
            return f"未找到 session_id={session_id} 的面试会话。"
        report_id = db.insert(
            "reports", user_id=user_id, session_id=session_id,
            content_json=json.dumps(data, ensure_ascii=False),
            total_score=float(total_score), created_at=db._now(),
        )
        return f"评估报告已保存（report_id={report_id}，总分 {total_score}）。"
    except Exception as e:  # noqa: BLE001
        return f"保存报告失败：{str(e)}"
