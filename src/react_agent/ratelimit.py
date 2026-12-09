"""分布式限流：滑动窗口（Redis ZSET + Lua 原子执行）。

============================================================
为什么必须是 Redis + Lua（面试要讲的核心）
============================================================

【问题 1】为什么不能用进程内内存计数？
  多实例部署后，每个实例有自己的计数器字典，互不可见。
  实测：4 实例 × 10 条配额 = 实际放行 40 条。

【问题 2】为什么不能用 Python 分三步操作 Redis？
  ❌ 错误写法（三步分离）：
      current = client.get(key)        # 步骤 1：读
      if int(current) < limit:         # 步骤 2：判断
          client.incr(key)             # 步骤 3：写
  这三步之间存在时间窗口：两个实例同时读到相同的旧值，
  各自都认为「还没到阈值」，于是同时放行 —— 超限。
  实测：50 并发全部放行（阈值 10）。

  ✅ 正确写法（Lua 原子）：
      Redis 单线程执行整个脚本，中间不可能被其它命令插入。
      读、判、写在一个原子操作内完成。

【为什么选 ZSET 做滑动窗口】
  固定窗口（INCR + EXPIRE）有临界问题：
      0:59 打 10 条，1:00 再打 10 条 → 2 秒内放行 20 条，是配额 2 倍。
  ZSET 以「时间戳为 score」保存每次请求：
      ZREMRANGEBYSCORE 清掉窗口外的成员 → ZCARD 数窗口内请求数
      窗口是「连续滑动的」，天然没有临界问题。

【ZSET 的代价（面试追问）】
  每个请求存一个成员，高并发时会占内存。
  优化方向：① 令牌桶（只存计数 + 上次补充时间，O(1) 内存）
            ② 滑动窗口 + 分段（把窗口切成小格，存每格计数）
"""

from __future__ import annotations

import logging
import threading
import time

from react_agent import redis_client

log = logging.getLogger(__name__)

# 默认配额：60 秒内最多 10 条（与 app.py 原内存版保持一致，便于对照）
DEFAULT_LIMIT = 10
DEFAULT_WINDOW = 60.0


# ============================================================
# Lua 脚本：滑动窗口原子限流
# ============================================================
# KEYS[1] = 该用户的限流 key（ZSET）
# ARGV[1] = 当前时间戳（秒，浮点）
# ARGV[2] = 窗口大小（秒）
# ARGV[3] = 窗口内最大请求数
# ARGV[4] = 本次请求的唯一成员标识
#
# 返回：{是否放行(1/0), 剩余可用次数, 需等待秒数}
_SLIDING_WINDOW_LUA = """
local zkey   = KEYS[1]
local now    = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit  = tonumber(ARGV[3])
local member = ARGV[4]

-- 1) 清掉窗口外的历史请求（滑动窗口的"滑动"就体现在这里）
local cutoff = now - window
redis.call('ZREMRANGEBYSCORE', zkey, 0, cutoff)

-- 2) 数当前窗口内的请求数
local count = redis.call('ZCARD', zkey)

-- 3) 判断是否超限
if count >= limit then
    -- 已超限：算出最早那次请求何时滑出窗口，即用户还需等待多久
    local oldest = redis.call('ZRANGE', zkey, 0, 0, 'WITHSCORES')
    local wait = 0
    if oldest[2] then
        wait = (tonumber(oldest[2]) + window) - now
    end
    if wait < 0 then wait = 0 end
    -- 给 key 设置过期时间，避免冷用户永久占内存
    redis.call('EXPIRE', zkey, math.ceil(window) + 1)
    return {0, 0, wait}
end

-- 4) 放行：记录本次请求
redis.call('ZADD', zkey, now, member)
redis.call('EXPIRE', zkey, math.ceil(window) + 1)
return {1, limit - count - 1, 0}
"""


class RedisRateLimiter:
    """基于 Redis 的滑动窗口限流器（多实例共享）。

    与 app.py 原内存版的接口语义保持一致：
        allow(user_id) -> (放行?, 还需等待秒数)
    这样替换时上层代码几乎不用改。
    """

    def __init__(self, limit: int = DEFAULT_LIMIT, window: float = DEFAULT_WINDOW,
                 prefix: str = "ratelimit:send") -> None:
        self.limit = limit
        self.window = window
        self.prefix = prefix
        self._sha: str | None = None
        # 降级用的本地计数器（Redis 挂掉时兜底）
        self._fallback: dict[str, list[float]] = {}
        self._fallback_lock = threading.Lock()

    def _key(self, user_id: str) -> str:
        return redis_client.key(self.prefix, user_id)

    def _load_script(self, client) -> str | None:
        """把 Lua 脚本预加载到 Redis，返回 sha1。

        用 EVALSHA 而不是每次传整段脚本，能省大量带宽。
        脚本没缓存（NOSCRIPT）时自动回退到 EVAL。
        """
        if self._sha is None:
            try:
                self._sha = client.script_load(_SLIDING_WINDOW_LUA)
            except Exception as e:  # noqa: BLE001
                log.warning("Lua 脚本加载失败: %s", e)
                return None
        return self._sha

    def _run_lua(self, client, key: str, now: float, member: str):
        sha = self._load_script(client)
        try:
            if sha:
                return client.evalsha(sha, 1, key, now, self.window, self.limit, member)
            return client.eval(_SLIDING_WINDOW_LUA, 1, key, now, self.window, self.limit, member)
        except Exception as e:  # noqa: BLE001
            # NOSCRIPT：脚本被 Redis 重启清掉了，清空缓存后重试一次
            if "NOSCRIPT" in str(e).upper():
                self._sha = None
                sha = self._load_script(client)
                if sha:
                    return client.evalsha(sha, 1, key, now, self.window, self.limit, member)
            raise

    def allow(self, user_id: str) -> tuple[bool, float]:
        """判断是否放行。

        返回 (是否放行, 还需等待秒数)。放行时等待秒数为 0。
        """
        client = redis_client.get_client()
        if client is None:
            return self._allow_local(user_id)

        member = f"{time.time_ns()}-{threading.get_ident()}"
        try:
            result = self._run_lua(client, self._key(user_id), time.time(), member)
            allowed = int(result[0]) == 1
            wait = float(result[2]) if len(result) > 2 else 0.0
            return allowed, (0.0 if allowed else max(1.0, round(wait, 1)))
        except Exception as e:  # noqa: BLE001
            log.warning("Redis 限流失败，降级为本地限流: %s", e)
            return self._allow_local(user_id)

    def _allow_local(self, user_id: str) -> tuple[bool, float]:
        """降级路径：Redis 不可用时退回本地内存限流。

        注意：这时的限流只在单实例生效（就是改造前的行为）。
        它的价值是「Redis 挂了服务不至于裸奔」，而不是「限流依然精确」。
        """
        now = time.time()
        with self._fallback_lock:
            hits = [t for t in (self._fallback.get(user_id) or []) if now - t < self.window]
            if len(hits) >= self.limit:
                self._fallback[user_id] = hits
                wait = self.window - (now - hits[0])
                return False, max(1.0, round(wait, 1))
            hits.append(now)
            self._fallback[user_id] = hits
            return True, 0.0

    def peek(self, user_id: str) -> int:
        """查看当前窗口内已用配额（不消耗配额）。用于前端展示/调试。"""
        client = redis_client.get_client()
        if client is None:
            return 0
        try:
            now = time.time()
            key = self._key(user_id)
            client.zremrangebyscore(key, 0, now - self.window)
            return int(client.zcard(key))
        except Exception:  # noqa: BLE001
            return 0


# 模块级单例（与 app.py 用法一致：_rate_limited(user_id)）
_default_limiter: RedisRateLimiter | None = None
_limiter_lock = threading.Lock()


def get_limiter() -> RedisRateLimiter:
    global _default_limiter
    if _default_limiter is None:
        with _limiter_lock:
            if _default_limiter is None:
                _default_limiter = RedisRateLimiter(
                    limit=int(__import__("os").getenv("SEND_RATE_LIMIT", DEFAULT_LIMIT)),
                    window=float(__import__("os").getenv("SEND_RATE_WINDOW", DEFAULT_WINDOW)),
                )
    return _default_limiter


def rate_limited(user_id: str) -> float:
    """drop-in 替换 app.py 的 _rate_limited()。

    返回「还需等待的秒数」：0 表示放行（且已计入窗口），>0 表示被限流。
    保持与原函数完全相同的语义，这样 app.py 只需改一行导入。
    """
    allowed, wait = get_limiter().allow(user_id)
    return 0.0 if allowed else wait
