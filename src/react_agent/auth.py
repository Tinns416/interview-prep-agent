"""认证层：langgraph Auth + 应用层（FastHTML）账号/会话。

设计说明：
- langgraph 层的 Auth 保持宽松（permissive），统一返回 "default_user"，
  仅保证 `langgraph dev` 不因鉴权报错；真实的用户权限在 HTTP 层承担——
  FastHTML 通过签名 cookie 会话识别用户，业务数据按 user_id 在 db 层强制隔离。
- 密码使用 PBKDF2-HMAC-SHA256 + 随机盐；会话 token 使用 itsdangerous
  URLSafeTimedSerializer 签名（密钥来自环境变量 SESSION_SECRET）。
"""

import hashlib
import hmac
import os
from datetime import datetime, timezone

from langgraph_sdk import Auth

# ------------------------- langgraph 层（保持宽松） -------------------------

auth = Auth()


@auth.authenticate
async def authenticate(authorization: str | None = None) -> str:
    """langgraph 入口鉴权：一律放行并归到 default_user，真实鉴权在 HTTP 层。"""
    return "default_user"


# ------------------------- 密码哈希 -------------------------

_PBKDF2_ROUNDS = 100_000


def hash_password(password: str) -> tuple[str, str]:
    """返回 (hash_hex, salt_hex)，随机盐 + PBKDF2-HMAC-SHA256。"""
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ROUNDS)
    return digest.hex(), salt.hex()


def verify_password(password: str, hash_hex: str, salt_hex: str) -> bool:
    """用常量时间比较校验密码是否匹配存储的哈希。"""
    try:
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), _PBKDF2_ROUNDS
        )
    except ValueError:
        return False
    return hmac.compare_digest(digest.hex(), hash_hex)


# ------------------------- 会话签名 token -------------------------

_TOKEN_MAX_AGE = 86400 * 7  # 7 天


def _secret() -> str:
    secret = os.getenv("SESSION_SECRET")
    if not secret:
        # 无密钥属于配置错误：生产不可回退到固定密钥（否则会话可被伪造）。
        # 这里给更直观的错误，提示正确配置；本地开发用 start.bat 传入即可。
        raise RuntimeError(
            "未设置 SESSION_SECRET 环境变量。请配置一个足够随机的密钥："
            "生产环境必须设置；本地开发可临时设一个随机串。"
        )
    return secret


def _serializer():
    # 延迟导入：itsdangerous 可能尚未安装完成，避免模块加载即报错
    from itsdangerous import URLSafeTimedSerializer

    return URLSafeTimedSerializer(_secret(), salt="session")


def make_token(user_id: str) -> str:
    """为 user_id 生成带时间戳 + token_epoch 的签名会话 token。

    嵌入 epoch 后可服务端撤销：登出将其 +1，旧 token 即便不被删除也会失效。
    """
    from . import db  # 延迟导入，避免循环依赖

    epoch = db.get_token_epoch(str(user_id))
    return _serializer().dumps({"user_id": str(user_id), "epoch": int(epoch)})


def read_token(token: str) -> tuple[str, int] | None:
    """纯密码学解析：校验签名/时效后返回 (user_id, token_epoch)，不访问数据库。

    注意：不做 epoch 撤销校验——那需要查库，必须在线程池中执行（否则事件循环会
    被阻塞、触发 blockbuster 拦截）。EEPOCH 一致性校验由调用方在查库时完成。
    """
    if not token:
        return None
    from itsdangerous import BadSignature, SignatureExpired

    try:
        data = _serializer().loads(token, max_age=_TOKEN_MAX_AGE)
    except (BadSignature, SignatureExpired):
        return None
    if not isinstance(data, dict):
        return None
    user_id = data.get("user_id")
    if not user_id:
        return None
    return str(user_id), int(data.get("epoch", 0))


def token_epoch_valid(user_id: str, token_epoch: int) -> bool:
    """服务端撤销校验：token 里记录的 epoch 必须与当前值一致（登出后即失效）。

    该函数会查库（db.get_token_epoch），须从线程池中调用。
    """
    from . import db  # 延迟导入，避免循环依赖

    return db.get_token_epoch(str(user_id)) == int(token_epoch)


# ------------------------- FastHTML 层账号/会话函数 -------------------------

async def get_current_user(request) -> dict | None:
    """从请求 cookie 解析当前用户，返回 {"id", "username"} 或 None。

    仅供 app.py 手动异步调用（会查库）。实际项目鉴权走 app.require_user
    （在线程池中查库 + epoch 校验），本函数较少被直接使用。
    """
    from . import db  # 延迟导入，避免循环依赖

    token = request.cookies.get("session")
    parsed = read_token(token) if token else None
    if not parsed:
        return None
    user_id, token_epoch = parsed
    data = await _aio_db_get_user(user_id, token_epoch)
    return data


async def _aio_db_get_user(user_id: str, token_epoch: int) -> dict | None:
    """线程池中查库并校验 epoch：避免在事件循环上做阻塞查询/注销校验。"""
    import asyncio

    def _q():
        from . import db

        if not token_epoch_valid(user_id, token_epoch):
            return None
        row = db.fetch_one("SELECT id, username FROM users WHERE id = ?", (user_id,))
        if row is None:
            return None
        return {"id": row["id"], "username": row["username"]}

    return await asyncio.to_thread(_q)


def register_user(username: str, password: str) -> tuple[bool, str]:
    """注册新用户：用户名唯一、密码至少 6 位，成功后写入 users 表。"""
    from . import db

    username = (username or "").strip()
    if not username:
        return False, "用户名不能为空"
    if len(password or "") < 6:
        return False, "密码至少 6 位"
    if db.get_user_by_username(username):
        return False, "用户名已存在"
    hash_hex, salt_hex = hash_password(password)
    user_id = db.insert(
        "users",
        username=username,
        password_hash=hash_hex,
        salt=salt_hex,
        created_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    return True, str(user_id)


def login_user(username: str, password: str) -> tuple[bool, str, str | None]:
    """登录校验：成功返回 (True, "ok", user_id 字符串)，失败返回 (False, 原因, None)。"""
    from . import db

    row = db.get_user_by_username((username or "").strip())
    if row is None or not verify_password(password or "", row["password_hash"], row["salt"]):
        return False, "用户名或密码错误", None
    return True, "ok", str(row["id"])
