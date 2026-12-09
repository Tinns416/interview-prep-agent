"""Redis 客户端基础设施。

设计说明（为什么需要这个模块）：
- 本项目原先是单进程架构，限流计数器 / 线程锁 / 记忆文件全部活在进程内存或本地磁盘。
- 水平扩展到多实例后，这些进程内状态在实例间不共享，导致：
    ① 限流在实例间漂移（配额 10 条，4 实例实际放行 40 条）
    ② threading.RLock 跨不了进程，记忆并发写会丢数据
    ③ 看板统计每次全表聚合，并发一上来就打爆 SQLite
- 因此把所有「需要跨实例共享的状态」收敛到 Redis。

关键设计点：
- **连接池复用**：redis-py 的 ConnectionPool 是线程安全的，全局单例避免每请求建连。
- **decode_responses=True**：返回 str 而非 bytes，省去到处 .decode()。
- **降级开关**：Redis 不可用时不抛异常拖垮整个应用，而是标记为不可用，
  由各调用方决定回退策略（例如限流退化为本地内存限流）——这是「优雅降级」。
"""

from __future__ import annotations

import logging
import os
import threading
import time

log = logging.getLogger(__name__)

# 连接参数从环境变量读取，默认本机 docker-compose 起的 Redis
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
REDIS_ENABLED = os.getenv("REDIS_ENABLED", "1") not in ("0", "false", "False")

_pool = None
_client = None
_lock = threading.Lock()

# 健康状态缓存：避免每次调用都 ping 一次 Redis
_health = {"ok": False, "checked_at": 0.0}
_HEALTH_TTL = 5.0


def get_client():
    """返回全局复用的 Redis 客户端（惰性初始化，线程安全）。

    返回 None 表示 Redis 不可用 —— 调用方必须处理这种情况（降级）。
    """
    global _pool, _client
    if not REDIS_ENABLED:
        return None

    if _client is not None:
        return _client

    with _lock:
        if _client is not None:
            return _client
        try:
            import redis

            _pool = redis.ConnectionPool.from_url(
                REDIS_URL,
                decode_responses=True,
                max_connections=64,
                socket_connect_timeout=2,
                socket_timeout=3,
                health_check_interval=30,
            )
            client = redis.Redis(connection_pool=_pool)
            client.ping()
            _client = client
            _health["ok"] = True
            _health["checked_at"] = time.time()
            log.info("Redis 已连接: %s", REDIS_URL)
        except Exception as e:  # noqa: BLE001
            log.warning("Redis 不可用，相关功能将降级: %s", e)
            _client = None
            _pool = None
            _health["ok"] = False
            _health["checked_at"] = time.time()
    return _client


def is_available() -> bool:
    """Redis 是否可用（带 5 秒缓存，避免高频 ping 拖慢请求）。"""
    now = time.time()
    if now - _health["checked_at"] < _HEALTH_TTL:
        return _health["ok"]
    client = get_client()
    if client is None:
        _health["ok"] = False
        _health["checked_at"] = now
        return False
    try:
        client.ping()
        _health["ok"] = True
    except Exception:  # noqa: BLE001
        _health["ok"] = False
    _health["checked_at"] = now
    return _health["ok"]


def reset_client() -> None:
    """断开并清空全局客户端（测试用：模拟 Redis 故障/恢复）。"""
    global _pool, _client
    with _lock:
        try:
            if _pool is not None:
                _pool.disconnect()
        except Exception:  # noqa: BLE001
            pass
        _pool = None
        _client = None
        _health["ok"] = False
        _health["checked_at"] = 0.0


def key(*parts: str) -> str:
    """统一 key 前缀，避免与其它应用共用 Redis 时冲突。

    命名规范：{项目}:{领域}:{标识}  —— 便于用 SCAN 按领域批量排查。
    """
    return "agent:" + ":".join(str(p) for p in parts)
