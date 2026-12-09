"""分布式锁：SET NX PX + UUID 校验 + 看门狗续期。

============================================================
为什么需要它（对比原来的 threading.RLock）
============================================================

原实现（tools.py:23-91）：
    _mem_lock = threading.RLock()
    with _mem_lock:
        facts = load_memories(user_id)     # 从 .memories/{user}.json 读
        facts.append(new_fact)
        save_memories(user_id, facts)      # 原子写（临时文件 + rename）

问题：
    ① RLock 只锁得住**本进程**。多实例部署下，实例 A 和实例 B 的锁互不相干，
       同一用户的两次请求落在不同实例时，会同时读改写 —— 丢数据。
    ② 记忆文件在**本地磁盘**，多实例根本不共享同一份文件。

解决：锁和数据都放到 Redis。

============================================================
分布式锁的三个经典坑（面试必问，已在 tests 里复现）
============================================================

【坑 1】锁过期了但业务没跑完
    A 拿到锁（TTL 10s）→ 业务卡住 15s → 锁自动过期
    B 拿到锁 → 开始写
    A 醒过来继续写 → 两个同时写 → 数据损坏
    解法：看门狗（watchdog）后台线程定期续期，业务没结束锁就不过期。

【坑 2】释放锁时删了别人的锁
    A 拿锁 → 业务卡住 → 锁过期 → B 拿锁
    A 醒过来执行 DEL lock  ← 删掉的是 B 的锁！
    C 趁虚而入 → A、B、C 同时持锁
    解法：value 存唯一 UUID，释放时用 Lua「先比对再删」。

【坑 3】主从切换丢锁
    A 在 master 拿锁 → 还没同步到 slave → master 宕机
    slave 升为 master（没有这个锁）→ B 也拿到锁
    解法：Redlock（多节点多数派）。但业界有争议（Martin Kleppmann vs antirez，
          核心分歧在于「依赖时钟」和「GC 停顿」是否可接受）。
    工程取舍：多数场景下，「单 Redis + 看门狗 + 幂等兜底」已足够。

============================================================
设计要点
============================================================
- **SET NX PX 一条命令完成「不存在才设置 + 设过期」**，本身是原子的。
  不用 SETNX + EXPIRE 两条命令（中间崩溃会导致锁永不过期 → 死锁）。
- **value = UUID**：标识锁的持有者，防止误删他人锁。
- **释放用 Lua**：GET 比对 + DEL 必须原子，否则比对通过后、DEL 前锁过期，
  仍可能删掉别人的锁。
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from contextlib import contextmanager

from react_agent import redis_client

log = logging.getLogger(__name__)


# 释放锁：只有 value 匹配（是自己持有的锁）才删除
_RELEASE_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
else
    return 0
end
"""

# 续期：只有仍是自己的锁才延长 TTL
_RENEW_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('PEXPIRE', KEYS[1], ARGV[2])
else
    return 0
end
"""


class RedisLock:
    """可重入的 Redis 分布式锁（带看门狗自动续期）。

    与 threading.RLock 的语义对齐，便于直接替换。
    """

    def __init__(self, name: str, ttl_ms: int = 10_000,
                 wait_timeout: float = 5.0, auto_renew: bool = True) -> None:
        """
        Args:
            name: 锁名（同一名字的锁互斥）
            ttl_ms: 锁的过期时间（毫秒）。看门狗会在 ttl/3 时续期。
            wait_timeout: 获取锁的最大等待时间（秒）
            auto_renew: 是否开启看门狗自动续期
        """
        self.name = name
        self.key = redis_client.key("lock", name)
        self.ttl_ms = ttl_ms
        self.wait_timeout = wait_timeout
        self.auto_renew = auto_renew

        # 可重入：记录本线程持有次数
        self._local = threading.local()
        self._renew_thread: threading.Thread | None = None
        self._renew_stop = threading.Event()

    # ---------------- 内部：本线程的持有信息 ----------------

    def _holder(self) -> dict | None:
        return getattr(self._local, "holder", None)

    def _set_holder(self, token: str, depth: int) -> None:
        self._local.holder = {"token": token, "depth": depth}

    def _clear_holder(self) -> None:
        self._local.holder = None

    # ---------------- 获取锁 ----------------

    def acquire(self) -> bool:
        """获取锁。可重入：同一线程重复获取只增加计数。"""
        client = redis_client.get_client()
        if client is None:
            # Redis 不可用：退化为「永远获取成功」（放弃互斥，保可用性）
            # 这是明确的取舍：宁可并发风险，也不让业务完全卡死。
            log.warning("Redis 不可用，锁 %s 退化为无锁模式", self.name)
            self._set_holder("no-redis", (self._holder() or {}).get("depth", 0) + 1)
            return True

        holder = self._holder()
        if holder:
            # 本线程已持有 → 重入
            holder["depth"] += 1
            return True

        token = f"{uuid.uuid4()}"
        deadline = time.time() + self.wait_timeout
        while time.time() < deadline:
            try:
                # SET key token NX PX ttl —— 一条命令完成，原子
                ok = client.set(self.key, token, nx=True, px=self.ttl_ms)
                if ok:
                    self._set_holder(token, 1)
                    if self.auto_renew:
                        self._start_watchdog(client, token)
                    return True
            except Exception as e:  # noqa: BLE001
                log.warning("获取锁 %s 出错: %s", self.name, e)
                return False
            time.sleep(0.05)
        return False

    def release(self) -> bool:
        """释放锁。可重入：计数减到 0 才真正释放。"""
        holder = self._holder()
        if not holder:
            return False

        holder["depth"] -= 1
        if holder["depth"] > 0:
            return True  # 还有外层持有

        token = holder["token"]
        self._clear_holder()
        self._stop_watchdog()

        client = redis_client.get_client()
        if client is None:
            return True
        try:
            # 用 Lua 保证「比对 + 删除」原子 —— 不能先 GET 再 DEL
            if token == "no-redis":
                return True
            return bool(client.eval(_RELEASE_LUA, 1, self.key, token))
        except Exception as e:  # noqa: BLE001
            log.warning("释放锁 %s 出错: %s", self.name, e)
            return False

    # ---------------- 看门狗：自动续期 ----------------

    def _start_watchdog(self, client, token: str) -> None:
        """后台线程定期续期，防止业务执行超时导致锁提前失效（坑 1）。"""
        self._renew_stop.clear()

        def renew_loop():
            interval = max(1.0, self.ttl_ms / 3000.0)  # 约 ttl/3
            while not self._renew_stop.wait(interval):
                try:
                    ok = client.eval(_RENEW_LUA, 1, self.key, token, self.ttl_ms)
                    if not ok:
                        # 锁已不属于自己（被过期抢占）→ 停止续期
                        log.warning("锁 %s 续期失败（可能已被抢占）", self.name)
                        return
                except Exception:  # noqa: BLE001
                    pass

        self._renew_thread = threading.Thread(target=renew_loop, daemon=True)
        self._renew_thread.start()

    def _stop_watchdog(self) -> None:
        self._renew_stop.set()
        self._renew_thread = None

    # ---------------- 上下文管理器 ----------------

    def __enter__(self):
        if not self.acquire():
            raise TimeoutError(f"获取锁超时: {self.name}")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False


@contextmanager
def redis_lock(name: str, ttl_ms: int = 10_000, wait_timeout: float = 5.0):
    """便捷用法：with redis_lock("mem:user1"): ..."""
    lock = RedisLock(name, ttl_ms=ttl_ms, wait_timeout=wait_timeout)
    if not lock.acquire():
        raise TimeoutError(f"获取锁超时: {name}")
    try:
        yield lock
    finally:
        lock.release()
