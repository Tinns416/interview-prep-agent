"""缓存层：Cache-Aside + 三种故障防护（穿透 / 击穿 / 雪崩）。

============================================================
Cache-Aside 标准流程
============================================================
读：
    1. 查缓存 → 命中直接返回
    2. 未命中 → 查数据库
    3. 回填缓存（带 TTL）
写：
    1. 先更新数据库
    2. 再删除缓存（不是更新缓存！）

【为什么是「先更新 DB 再删缓存」而不是「删缓存再更新 DB」？】
    删缓存 → 更新 DB 的危险窗口：
        A 删缓存 → B 读（miss）→ B 查 DB（旧值）→ B 回填旧值 → A 更新 DB
        结果：缓存里是旧值，且不会自动修正 ❌
    更新 DB → 删缓存的危险窗口：
        A 更新 DB → B 读（miss）→ B 查 DB（新值）→ B 回填新值 → A 删缓存
        结果：即使有窗口，最坏也是缓存被删掉（下次重新加载），不会长期留脏数据 ✅
    结论：后者的失败模式更安全（del 总是安全的，update 可能留下脏数据）。

【为什么是「删除」而不是「更新」缓存？】
    更新缓存要求把 DB 的复杂查询结果在应用层重建，容易漏字段导致不一致；
    删除则让下次读自然回源，逻辑简单且不易错。

============================================================
三种经典故障（面试必问，本项目已实现防护）
============================================================

【穿透】查询不存在的数据
    例如攻击者用 doc_id=-1 狂刷 → 缓存永远 miss → 每次都打到 DB。
    后果：DB 被无效查询打爆。
    防护：
      ① 布隆过滤器：判断「一定不存在」，直接拒绝（有误判率，只增不减）
      ② 缓存空值：把「不存在」也缓存起来（短 TTL，防内存被垃圾 key 占满）

【击穿】热点 key 过期瞬间
    某个热点 key 过期的瞬间，大量并发请求同时 miss → 同时回源 → DB 瞬间被打爆。
    防护：
      ① 互斥锁重建：只让一个请求去加载，其它等待后重试
      ② 逻辑过期：key 不设物理 TTL，value 里存逻辑过期时间，异步刷新

【雪崩】大量 key 同时过期
    批量 key 设了相同 TTL，同一时刻集体失效 → DB 被压垮。
    也可能由 Redis 宕机导致（此时应靠「熔断 + 限流 + 多级缓存」保命）。
    防护：
      ① TTL 加随机抖动：expire = base + random(0, jitter)
      ② 多级缓存：本地 Caffeine 顶住第一波
      ③ Redis 高可用（哨兵/集群）
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import threading
import time

from react_agent import redis_client

log = logging.getLogger(__name__)

# 空值标记：用于「缓存空值」防穿透
_NULL = "__NULL__"

# TTL 抖动比例：默认在 base TTL 上叠加 0~20% 随机量（防雪崩）
_JITTER_RATIO = 0.2


def _jitter_ttl(base_ttl: int) -> int:
    """给 TTL 加随机抖动，避免大批 key 同时过期（防雪崩）。"""
    jitter = int(base_ttl * _JITTER_RATIO * random.random())
    return base_ttl + jitter


class CacheAside:
    """Cache-Aside 缓存封装（含穿透/击穿防护开关）。"""

    def __init__(self, prefix: str, default_ttl: int = 30,
                 null_ttl: int = 5, use_jitter: bool = True,
                 use_mutex: bool = True) -> None:
        """
        Args:
            prefix: key 前缀
            default_ttl: 正常值的缓存秒数
            null_ttl: 空值缓存秒数（应远小于 default_ttl）
            use_jitter: 是否给 TTL 加随机抖动（防雪崩）
            use_mutex: 是否用互斥锁重建（防击穿）
        """
        self.prefix = prefix
        self.default_ttl = default_ttl
        self.null_ttl = null_ttl
        self.use_jitter = use_jitter
        self.use_mutex = use_mutex
        # 用于击穿防护的本地互斥（同进程内足够；跨进程可用 Redis 锁）
        self._mutexes: dict[str, threading.Lock] = {}
        self._mutexes_lock = threading.Lock()

    def _key(self, ident: str) -> str:
        return redis_client.key("cache", self.prefix, ident)

    def _mutex(self, ident: str) -> threading.Lock:
        with self._mutexes_lock:
            if ident not in self._mutexes:
                self._mutexes[ident] = threading.Lock()
            return self._mutexes[ident]

    # ---------------- 读 ----------------

    def get_or_load(self, ident: str, loader, ttl: int | None = None):
        """Cache-Aside 读：命中返回；未命中调用 loader() 并回填。

        loader 返回 None 时按「空值」处理（缓存短 TTL 防穿透，返回 None）。
        """
        client = redis_client.get_client()
        if client is None:
            return loader()  # 降级：直接查源

        key = self._key(ident)
        try:
            cached = client.get(key)
        except Exception as e:  # noqa: BLE001
            log.warning("缓存读取失败，回源: %s", e)
            return loader()

        if cached is not None:
            if cached == _NULL:
                return None  # 命中空值缓存 → 说明数据确实不存在
            try:
                return json.loads(cached)
            except Exception:  # noqa: BLE001
                pass  # 脏数据，当 miss 处理

        # ---- 未命中 ----
        if not self.use_mutex:
            return self._load_and_fill(client, key, loader, ttl)

        # 防击穿：只有拿到本地锁的请求去回源，其它请求短暂等待后重试
        lock = self._mutex(ident)
        if lock.acquire(timeout=3.0):
            try:
                # 双重检查：可能在等锁期间已被别的请求填充
                cached = client.get(key)
                if cached is not None and cached != _NULL:
                    try:
                        return json.loads(cached)
                    except Exception:  # noqa: BLE001
                        pass
                return self._load_and_fill(client, key, loader, ttl)
            finally:
                lock.release()
        # 等锁超时：直接回源（保可用性，避免请求堆积）
        return loader()

    def _load_and_fill(self, client, key: str, loader, ttl: int | None):
        value = loader()
        if value is None:
            # 缓存空值，防穿透（短 TTL，避免垃圾 key 长期占内存）
            try:
                client.set(key, _NULL, ex=self.null_ttl)
            except Exception:  # noqa: BLE001
                pass
            return None

        base = ttl if ttl is not None else self.default_ttl
        expire = _jitter_ttl(base) if self.use_jitter else base
        try:
            client.set(key, json.dumps(value, ensure_ascii=False), ex=expire)
        except Exception as e:  # noqa: BLE001
            log.warning("缓存回填失败: %s", e)
        return value

    # ---------------- 失效 ----------------

    def invalidate(self, ident: str) -> None:
        """删除缓存（写操作后调用，对应「先更新 DB 再删缓存」）。"""
        client = redis_client.get_client()
        if client is None:
            return
        try:
            client.delete(self._key(ident))
        except Exception as e:  # noqa: BLE001
            log.warning("缓存失效失败: %s", e)

    def invalidate_user(self, user_id: str) -> None:
        """批量失效某用户的所有缓存项（用 SCAN，不用 KEYS）。

        注意：生产环境绝不能用 KEYS（会阻塞 Redis），必须用 SCAN 游标迭代。
        """
        client = redis_client.get_client()
        if client is None:
            return
        pattern = redis_client.key("cache", self.prefix, f"{user_id}*")
        try:
            cursor = 0
            while True:
                cursor, keys = client.scan(cursor=cursor, match=pattern, count=100)
                if keys:
                    client.delete(*keys)
                if cursor == 0:
                    break
        except Exception as e:  # noqa: BLE001
            log.warning("批量缓存失效失败: %s", e)


# ============================================================
# 布隆过滤器（防穿透）
# ============================================================
class BloomFilter:
    """简易布隆过滤器：判断「一定不存在」。

    原理：
        - 用 k 个哈希函数把元素映射到位数组的 k 个位置，全部置 1。
        - 查询时若任一位置为 0 → 元素**一定不存在**。
        - 若全为 1 → 元素**可能存在**（存在误判，因为别的元素可能碰巧置过这些位）。
    特性：
        - 只增不减（无法删除元素，除非用 Counting Bloom Filter）
        - 误判率由位数 m、元素数 n、哈希个数 k 决定
    用途：在查缓存之前先拦一层，把「绝对不存在」的请求直接挡掉（防穿透）。
    """

    def __init__(self, name: str, bits: int = 1 << 20, hashes: int = 7) -> None:
        self.key = redis_client.key("bloom", name)
        self.bits = bits
        self.hashes = hashes

    def _positions(self, item: str) -> list[int]:
        """用两个哈希值生成 k 个位置（双重哈希技巧，减少哈希函数计算开销）。"""
        h1 = int(hashlib.md5(item.encode()).hexdigest()[:8], 16)
        h2 = int(hashlib.sha1(item.encode()).hexdigest()[:8], 16)
        return [(h1 + i * h2) % self.bits for i in range(self.hashes)]

    def add(self, item: str) -> None:
        client = redis_client.get_client()
        if client is None:
            return
        try:
            pipe = client.pipeline()
            for pos in self._positions(item):
                pipe.setbit(self.key, pos, 1)
            pipe.execute()
        except Exception as e:  # noqa: BLE001
            log.warning("布隆过滤器写入失败: %s", e)

    def might_contain(self, item: str) -> bool:
        """False 表示「一定不存在」；True 表示「可能存在」。"""
        client = redis_client.get_client()
        if client is None:
            return True  # 降级：无法判断，放行（宁可回源也不要误杀）
        try:
            pipe = client.pipeline()
            for pos in self._positions(item):
                pipe.getbit(self.key, pos)
            bits = pipe.execute()
            return all(bits)
        except Exception:  # noqa: BLE001
            return True
