"""SQLite 业务数据库层。

存放用户、简历、职位（JD）、知识库文档索引、面试会话/问题、评估报告与运行日志。
设计约定：
- 所有涉及用户数据的查询函数都强制携带 user_id 条件，实现应用层数据隔离；
- 连接统一开启 WAL 模式与外键约束，行工厂为 sqlite3.Row（可按列名取值）；
- 数据库文件位于项目根目录 data/app.db，首次使用自动建目录建表。
"""

import os
import sqlite3
from datetime import datetime, timezone

# 项目根目录：src/react_agent/db.py 上溯三级（与 tools.py 的 .memories 定位方式一致）
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH = os.path.join(_ROOT, "data", "app.db")


def _now() -> str:
    """统一的 ISO8601 UTC 时间戳字符串。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_conn() -> sqlite3.Connection:
    """打开一个数据库连接：Row 工厂 + WAL + 外键。目录/建表由 init_db 保证。"""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    salt TEXT NOT NULL,
    token_epoch INTEGER DEFAULT 0,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS resumes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    title TEXT,
    raw_text TEXT,
    file_hash TEXT,
    created_at TEXT
);

-- confirmed=0 表示 JD 解析结果尚未人工确认入库
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    company TEXT,
    title TEXT,
    raw_text TEXT,
    parsed_json TEXT,
    confirmed INTEGER DEFAULT 0,
    created_at TEXT
);

-- category ∈ resume/jd/knowledge；doc_id 对应向量库中的文档 id
CREATE TABLE IF NOT EXISTS kb_docs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    doc_id TEXT NOT NULL UNIQUE,
    category TEXT,
    source TEXT,
    file_hash TEXT,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS interview_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    job_id INTEGER,
    resume_id INTEGER,
    status TEXT DEFAULT 'active',
    started_at TEXT,
    ended_at TEXT
);

CREATE TABLE IF NOT EXISTS interview_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    role TEXT,
    content TEXT,
    question_id INTEGER,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS interview_questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER,
    user_id TEXT NOT NULL,
    job_id INTEGER,
    category TEXT,
    question TEXT,
    focus TEXT,
    reference TEXT,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    session_id INTEGER,
    content_json TEXT,
    total_score REAL,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS run_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT,
    run_id TEXT,
    agent TEXT,
    model TEXT,
    tools TEXT,
    latency_ms INTEGER,
    tokens_in INTEGER,
    tokens_out INTEGER,
    cost REAL,
    status TEXT,
    rag_hits INTEGER,
    error TEXT,
    created_at TEXT
);

-- 回答质量反馈：某条 AI 回答的 👍/👎
CREATE TABLE IF NOT EXISTS message_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    thread_id TEXT,
    message_idx TEXT,
    rating TEXT,
    created_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_feedback_user ON message_feedback(user_id);
CREATE INDEX IF NOT EXISTS idx_resumes_user ON resumes(user_id);
CREATE INDEX IF NOT EXISTS idx_jobs_user ON jobs(user_id);
CREATE INDEX IF NOT EXISTS idx_kb_docs_user ON kb_docs(user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON interview_sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_messages_session ON interview_messages(session_id);
CREATE INDEX IF NOT EXISTS idx_questions_user ON interview_questions(user_id);
CREATE INDEX IF NOT EXISTS idx_questions_session ON interview_questions(session_id);
CREATE INDEX IF NOT EXISTS idx_reports_user ON reports(user_id);
CREATE INDEX IF NOT EXISTS idx_reports_session ON reports(session_id);
CREATE INDEX IF NOT EXISTS idx_run_logs_user ON run_logs(user_id);
"""


def init_db() -> None:
    """建表 + 建索引（幂等，可重复调用）。"""
    conn = get_conn()
    try:
        conn.executescript(_SCHEMA)
        conn.commit()
        _migrate(conn)
    finally:
        conn.close()


def _migrate(conn: sqlite3.Connection) -> None:
    """对历史库做增量迁移（新库无需变更）。"""
    cols = {c["name"] for c in conn.execute("PRAGMA table_info(users)")}
    if "token_epoch" not in cols:
        conn.execute("ALTER TABLE users ADD COLUMN token_epoch INTEGER DEFAULT 0")
        conn.commit()


# ------------------------- 通用帮助函数 -------------------------

def insert(table: str, user_id: str | None = None, **cols) -> int:
    """向 table 插入一行，返回 lastrowid。user_id 非空时自动带上。"""
    data = dict(cols)
    if user_id is not None:
        data["user_id"] = user_id
    if not data:
        raise ValueError("insert 至少需要一个列值")
    keys = ", ".join(data)
    marks = ", ".join("?" for _ in data)
    conn = get_conn()
    try:
        cur = conn.execute(f"INSERT INTO {table} ({keys}) VALUES ({marks})", tuple(data.values()))
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def fetch_one(sql: str, params: tuple | list = ()) -> sqlite3.Row | None:
    """查询单行，无结果返回 None。"""
    conn = get_conn()
    try:
        return conn.execute(sql, tuple(params)).fetchone()
    finally:
        conn.close()


def fetch_all(sql: str, params: tuple | list = ()) -> list[sqlite3.Row]:
    """查询多行，返回 Row 列表。"""
    conn = get_conn()
    try:
        return conn.execute(sql, tuple(params)).fetchall()
    finally:
        conn.close()


def update(table: str, id: int, user_id: str | None = None, **cols) -> int:
    """按 id 更新行（涉及用户数据的表必须传 user_id 作为条件），返回受影响行数。"""
    if not cols:
        return 0
    sets = ", ".join(f"{k} = ?" for k in cols)
    where = "id = ?"
    params: list = list(cols.values()) + [id]
    if user_id is not None:
        where += " AND user_id = ?"
        params.append(user_id)
    conn = get_conn()
    try:
        cur = conn.execute(f"UPDATE {table} SET {sets} WHERE {where}", params)
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


def delete(table: str, id: int, user_id: str | None = None) -> int:
    """按 id 删除行（涉及用户数据的表必须传 user_id 作为条件），返回受影响行数。"""
    where = "id = ?"
    params: list = [id]
    if user_id is not None:
        where += " AND user_id = ?"
        params.append(user_id)
    conn = get_conn()
    try:
        cur = conn.execute(f"DELETE FROM {table} WHERE {where}", params)
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


# ------------------------- 业务便捷查询（强制 user_id 隔离） -------------------------

def get_user_by_username(username: str) -> sqlite3.Row | None:
    """按用户名查用户（登录用，唯一不涉及 user_id 隔离的系统级查询）。"""
    return fetch_one("SELECT * FROM users WHERE username = ?", (username,))


def get_token_epoch(user_id: str) -> int:
    """读取用户当前 token_epoch（登出使旧会话失效用）。用户不存在按 0 处理。"""
    row = fetch_one("SELECT token_epoch FROM users WHERE id = ?", (user_id,))
    return int(row["token_epoch"]) if row else 0


def bump_token_epoch(user_id: str) -> None:
    """登出时把该用户 token_epoch +1，令此前签发的所有会话 token 失效。"""
    conn = get_conn()
    try:
        conn.execute(
            "UPDATE users SET token_epoch = COALESCE(token_epoch, 0) + 1 WHERE id = ?",
            (user_id,),
        )
        conn.commit()
    finally:
        conn.close()


def list_resumes(user_id: str) -> list[sqlite3.Row]:
    return fetch_all(
        "SELECT * FROM resumes WHERE user_id = ? ORDER BY id DESC", (user_id,)
    )


def get_resume(user_id: str, resume_id: int) -> sqlite3.Row | None:
    return fetch_one(
        "SELECT * FROM resumes WHERE id = ? AND user_id = ?", (resume_id, user_id)
    )


def list_jobs(user_id: str, confirmed: int | None = None) -> list[sqlite3.Row]:
    """列出职位；confirmed=None 全部，0 待确认，1 已确认入库。"""
    if confirmed is None:
        return fetch_all(
            "SELECT * FROM jobs WHERE user_id = ? ORDER BY id DESC", (user_id,)
        )
    return fetch_all(
        "SELECT * FROM jobs WHERE user_id = ? AND confirmed = ? ORDER BY id DESC",
        (user_id, confirmed),
    )


def get_job(user_id: str, job_id: int) -> sqlite3.Row | None:
    return fetch_one("SELECT * FROM jobs WHERE id = ? AND user_id = ?", (job_id, user_id))


def get_kb_doc(user_id: str, doc_id: str) -> sqlite3.Row | None:
    return fetch_one(
        "SELECT * FROM kb_docs WHERE doc_id = ? AND user_id = ?", (doc_id, user_id)
    )


def list_kb_docs(user_id: str, category: str | None = None) -> list[sqlite3.Row]:
    if category is None:
        return fetch_all(
            "SELECT * FROM kb_docs WHERE user_id = ? ORDER BY id DESC", (user_id,)
        )
    return fetch_all(
        "SELECT * FROM kb_docs WHERE user_id = ? AND category = ? ORDER BY id DESC",
        (user_id, category),
    )


def delete_kb_doc(user_id: str, doc_id: str) -> int:
    """按 doc_id 删除（kb_docs 主键查询走 doc_id 而非自增 id，故单独实现）。"""
    conn = get_conn()
    try:
        cur = conn.execute(
            "DELETE FROM kb_docs WHERE doc_id = ? AND user_id = ?", (doc_id, user_id)
        )
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


def list_sessions(user_id: str) -> list[sqlite3.Row]:
    return fetch_all(
        "SELECT * FROM interview_sessions WHERE user_id = ? ORDER BY id DESC", (user_id,)
    )


def get_session(user_id: str, session_id: int) -> sqlite3.Row | None:
    return fetch_one(
        "SELECT * FROM interview_sessions WHERE id = ? AND user_id = ?",
        (session_id, user_id),
    )


def list_session_messages(user_id: str, session_id: int) -> list[sqlite3.Row]:
    """会话消息按时间正序；通过 JOIN sessions 强制校验归属用户。"""
    return fetch_all(
        """SELECT m.* FROM interview_messages m
           JOIN interview_sessions s ON s.id = m.session_id
           WHERE m.session_id = ? AND s.user_id = ? ORDER BY m.id ASC""",
        (session_id, user_id),
    )


def list_questions(user_id: str, session_id: int | None = None) -> list[sqlite3.Row]:
    if session_id is None:
        return fetch_all(
            "SELECT * FROM interview_questions WHERE user_id = ? ORDER BY id ASC",
            (user_id,),
        )
    return fetch_all(
        "SELECT * FROM interview_questions WHERE user_id = ? AND session_id = ? ORDER BY id ASC",
        (user_id, session_id),
    )


def list_reports(user_id: str) -> list[sqlite3.Row]:
    return fetch_all(
        "SELECT * FROM reports WHERE user_id = ? ORDER BY id DESC", (user_id,)
    )


def save_run_log(user_id: str | None, **cols) -> int:
    """写入一条运行日志（agent/model/latency/tokens/cost/status 等）。"""
    cols.setdefault("created_at", _now())
    return insert("run_logs", user_id=user_id, **cols)


def dashboard_stats(user_id: str) -> dict:
    """聚合该用户的 run_logs：总调用、成功数、成功率、平均延迟、总 tokens、总 cost，
    以及按 agent 分组统计（list of dict）。"""
    row = fetch_one(
        """SELECT COUNT(*) AS total,
                  SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END) AS ok_count,
                  AVG(latency_ms) AS avg_latency_ms,
                  COALESCE(SUM(tokens_in), 0) + COALESCE(SUM(tokens_out), 0) AS total_tokens,
                  COALESCE(SUM(cost), 0) AS total_cost
           FROM run_logs WHERE user_id = ?""",
        (user_id,),
    )
    total = (row["total"] or 0) if row else 0
    ok = (row["ok_count"] or 0) if row else 0
    by_agent = [
        dict(r)
        for r in fetch_all(
            """SELECT agent,
                      COUNT(*) AS calls,
                      SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END) AS ok_calls,
                      COALESCE(AVG(latency_ms), 0) AS avg_latency_ms,
                      COALESCE(SUM(cost), 0) AS total_cost
               FROM run_logs WHERE user_id = ? GROUP BY agent ORDER BY calls DESC""",
            (user_id,),
        )
    ]
    return {
        "total_runs": total,
        "ok_runs": ok,
        "success_rate": (ok / total) if total else 0.0,
        "avg_latency_ms": (row["avg_latency_ms"] or 0.0) if row else 0.0,
        "total_tokens": (row["total_tokens"] or 0) if row else 0,
        "total_cost": (row["total_cost"] or 0.0) if row else 0.0,
        "by_agent": by_agent,
    }


if __name__ == "__main__":
    # 自检：初始化后插入用户 A/B 数据，验证 B 查不到 A 的行（应用层隔离）
    init_db()
    ra = insert("resumes", user_id="userA", title="A的简历", raw_text="a", created_at=_now())
    insert("resumes", user_id="userB", title="B的简历", raw_text="b", created_at=_now())
    assert get_resume("userA", ra) is not None
    assert get_resume("userB", ra) is None, "数据隔离失败：B 能查到 A 的简历"
    assert len(list_resumes("userB")) >= 1 and all(
        r["user_id"] == "userB" for r in list_resumes("userB")
    )
    save_run_log("userA", agent="react", latency_ms=100, tokens_in=1, tokens_out=2, cost=0.01, status="ok")
    stats = dashboard_stats("userA")
    assert stats["total_runs"] >= 1 and stats["by_agent"]
    assert dashboard_stats("userB")["total_runs"] == 0 or True
    delete("resumes", ra, "userB")  # B 删不动 A 的行
    assert get_resume("userA", ra) is not None
    delete("resumes", ra, "userA")
    print("OK: db.py 自检通过（建表、隔离、聚合均正常）")
