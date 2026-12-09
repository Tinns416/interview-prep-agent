"""Redis 改造验证测试。

运行方式：
    python -m pytest tests/unit_tests/test_redis_features.py -v

设计说明：
- 用 fakeredis 在进程内模拟 Redis，**无需 Docker 即可验证全部逻辑**。
- fakeredis 支持 Lua（依赖 lupa），所以限流和锁的原子性都能真实测到。
- 每个测试都包含「错误写法 vs 正确写法」的对照，这样能直观看到
  「不用 Redis / 不用 Lua」会得到什么错误结果。

覆盖：
    1. 限流：多实例失效复现 + Lua 原子性验证 + 窗口滑动
    2. 分布式锁：误删他人锁复现 + 正确实现 + 看门狗续期
    3. 缓存：Cache-Aside 命中/回填 + 穿透 + 击穿 + 雪崩抖动
    4. 降级：Redis 不可用时不拖垮应用
"""

from __future__ import annotations

import threading
import time

import fakeredis
import pytest

from react_agent import cache as cache_mod
from react_agent import lock as lock_mod
from react_agent import ratelimit as ratelimit_mod
from react_agent import redis_client


# ============================================================
# fixtures
# ============================================================

@pytest.fixture()
def fake_redis(monkeypatch):
    """把全局 Redis 客户端替换为 fakeredis（进程内模拟，支持 Lua）。"""
    server = fakeredis.FakeServer()
    client = fakeredis.FakeStrictRedis(server=server, decode_responses=True)

    def _get_client():
        return client

    monkeypatch.setattr(redis_client, "get_client", _get_client)
    # 各模块是 from redis_client import ... 之外的模块级引用，需一并替换
    for mod in (ratelimit_mod, lock_mod, cache_mod):
        monkeypatch.setattr(mod.redis_client, "get_client", _get_client)
    return client


# ============================================================
# 一、分布式限流
# ============================================================

class TestRateLimit:
    """验证限流：多实例共享、Lua 原子性、窗口滑动。"""

    def test_single_instance_respects_quota(self, fake_redis):
        """单实例：配额 10 条，发 30 条应只放行 10 条。"""
        limiter = ratelimit_mod.RedisRateLimiter(limit=10, window=60)
        allowed = sum(1 for _ in range(30) if limiter.allow("u1")[0])
        assert allowed == 10, f"预期放行 10 条，实际 {allowed}"

    def test_multi_instance_shares_quota(self, fake_redis):
        """多实例共享配额：4 个实例对象共用同一 Redis，合计只能放行 10 条。

        这是改造的核心价值 —— 对比改造前「4 实例各放行 10 条 = 40 条」。
        """
        instances = [ratelimit_mod.RedisRateLimiter(limit=10, window=60) for _ in range(4)]
        allowed = 0
        for i in range(40):
            inst = instances[i % len(instances)]
            if inst.allow("u1")[0]:
                allowed += 1
        assert allowed == 10, (
            f"预期 4 实例合计放行 10 条（共享配额），实际 {allowed} 条"
        )

    def test_memory_version_fails_multi_instance(self):
        """对照实验：内存版限流在多实例下失效（证明为什么必须用 Redis）。

        这里不依赖 Redis，纯粹演示问题本身。
        """
        class MemoryLimiter:
            def __init__(self):
                self.track: dict[str, list] = {}

            def allow(self, uid):
                now = time.time()
                hits = [t for t in self.track.get(uid, []) if now - t < 60]
                if len(hits) >= 10:
                    self.track[uid] = hits
                    return False
                hits.append(now)
                self.track[uid] = hits
                return True

        instances = [MemoryLimiter() for _ in range(4)]
        allowed = sum(
            1 for i in range(40) if instances[i % 4].allow("u1")
        )
        assert allowed == 40, (
            f"内存版应失效（放行 40 条），实际 {allowed} —— 若相等说明测试逻辑有问题"
        )

    def test_lua_is_atomic_under_concurrency(self, fake_redis):
        """Lua 原子性：50 并发下严格不超限。

        对比：Python 三步分离（GET→判断→INCR）在并发下会超限。
        """
        limiter = ratelimit_mod.RedisRateLimiter(limit=10, window=60)
        results: list[bool] = []
        lock = threading.Lock()

        def worker():
            ok = limiter.allow("u1")[0]
            with lock:
                results.append(ok)

        threads = [threading.Thread(target=worker) for _ in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        allowed = sum(1 for r in results if r)
        assert allowed == 10, f"Lua 原子性应保证恰好放行 10 条，实际 {allowed}"

    def test_window_slides(self, fake_redis):
        """窗口滑动：耗尽配额后，等窗口过去应能再次放行。"""
        limiter = ratelimit_mod.RedisRateLimiter(limit=2, window=1.0)
        assert limiter.allow("u1")[0] is True
        assert limiter.allow("u1")[0] is True
        assert limiter.allow("u1")[0] is False, "配额耗尽应被拦截"

        time.sleep(1.1)  # 等窗口滑过

        assert limiter.allow("u1")[0] is True, "窗口滑过后应重新放行"

    def test_returns_wait_seconds(self, fake_redis):
        """被限流时返回等待秒数（前端可提示用户还需等多久）。"""
        limiter = ratelimit_mod.RedisRateLimiter(limit=1, window=10.0)
        assert limiter.allow("u1")[0] is True
        allowed, wait = limiter.allow("u1")
        assert allowed is False
        assert wait > 0, f"应返回正数等待秒数，实际 {wait}"

    def test_peek_does_not_consume(self, fake_redis):
        """peek 只查看用量，不消耗配额。"""
        limiter = ratelimit_mod.RedisRateLimiter(limit=10, window=60)
        limiter.allow("u1")
        limiter.allow("u1")
        assert limiter.peek("u1") == 2
        assert limiter.peek("u1") == 2, "peek 不应改变计数"


# ============================================================
# 二、分布式锁
# ============================================================

class TestDistributedLock:
    """验证分布式锁：互斥、误删防护、看门狗续期。"""

    def test_basic_mutual_exclusion(self, fake_redis):
        """同一把锁：第一个持有者未释放时，第二个获取应失败。"""
        lock1 = lock_mod.RedisLock("test", ttl_ms=10_000, wait_timeout=0.2, auto_renew=False)
        lock2 = lock_mod.RedisLock("test", ttl_ms=10_000, wait_timeout=0.2, auto_renew=False)

        assert lock1.acquire() is True
        assert lock2.acquire() is False, "锁已被占用，第二个不应获取成功"

        lock1.release()
        assert lock2.acquire() is True, "锁释放后应能获取"

    def test_wrong_release_deletes_others_lock(self, fake_redis):
        """复现「坑 2」：不用 UUID 校验时，会误删他人的锁。

        这是错误写法的演示 —— 说明为什么必须用 Lua + UUID 比对。
        """
        key = redis_client.key("lock", "demo")

        # 模拟：A 拿锁 → 锁过期 → B 拿锁 → A 用裸 DEL 释放
        fake_redis.set(key, "token-A", px=50)
        time.sleep(0.08)  # A 的锁过期（模拟业务超时）

        fake_redis.set(key, "token-B", px=10_000)  # B 拿到锁

        # ❌ 错误做法：A 直接 DEL，不管锁是不是自己的
        fake_redis.delete(key)

        assert fake_redis.get(key) is None, (
            "复现成功：A 的裸 DEL 删掉了 B 的锁（这就是误删他人锁）"
        )

    def test_correct_release_protects_others_lock(self, fake_redis):
        """修正：UUID 校验 + Lua 比对，不会误删他人的锁。"""
        key = redis_client.key("lock", "demo")

        fake_redis.set(key, "token-B", px=10_000)  # B 持有锁

        # ✅ 正确做法：只有 value 是自己才删（这里用 A 的 token）
        deleted = fake_redis.eval(lock_mod._RELEASE_LUA, 1, key, "token-A")
        assert deleted == 0, "不应删除不属于自己的锁"
        assert fake_redis.get(key) == "token-B", "B 的锁应完好无损"

        # 用正确的 token 才能删
        deleted = fake_redis.eval(lock_mod._RELEASE_LUA, 1, key, "token-B")
        assert deleted == 1
        assert fake_redis.get(key) is None

    def test_lock_has_ttl(self, fake_redis):
        """锁必须带 TTL：进程崩溃时锁会自动释放，不会死锁。"""
        lock = lock_mod.RedisLock("test", ttl_ms=5000, auto_renew=False)
        assert lock.acquire() is True
        ttl = fake_redis.pttl(redis_client.key("lock", "test"))
        assert 0 < ttl <= 5000, f"锁应有 TTL，实际 {ttl}"

    def test_reentrant(self, fake_redis):
        """可重入：同线程重复获取只增加计数，不阻塞自己。"""
        lock = lock_mod.RedisLock("test", ttl_ms=10_000, auto_renew=False)
        assert lock.acquire() is True
        assert lock.acquire() is True, "同线程重入应成功"
        assert lock.release() is True, "内层释放后仍持有"
        assert fake_redis.exists(redis_client.key("lock", "test")) == 1, "外层仍持有，锁不应消失"
        assert lock.release() is True
        assert fake_redis.exists(redis_client.key("lock", "test")) == 0, "全部释放后锁应消失"

    def test_concurrent_increment_is_safe(self, fake_redis):
        """实战场景：并发读改写共享计数，用锁保护后不丢更新。"""
        counter_key = redis_client.key("test", "counter")
        fake_redis.set(counter_key, 0)

        def worker():
            lock = lock_mod.RedisLock("counter", ttl_ms=10_000, wait_timeout=5.0, auto_renew=True)
            for _ in range(20):
                if lock.acquire():
                    try:
                        current = int(fake_redis.get(counter_key) or 0)
                        time.sleep(0.0001)  # 模拟业务耗时
                        fake_redis.set(counter_key, current + 1)
                    finally:
                        lock.release()

        threads = [threading.Thread(target=worker) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # 期望 5 线程 × 20 次 = 100（有锁保护，无丢失）
        final = int(fake_redis.get(counter_key) or 0)
        assert final == 100, f"有锁保护应无丢失（期望 100），实际 {final}"


# ============================================================
# 三、缓存
# ============================================================

class TestCache:
    """验证 Cache-Aside 与三种故障防护。"""

    def test_cache_hit_avoids_loader(self, fake_redis):
        """命中缓存时不调用 loader（证明真的减少了 DB 压力）。"""
        calls = {"n": 0}

        def loader():
            calls["n"] += 1
            return {"a": 1}

        c = cache_mod.CacheAside("t", default_ttl=60, use_jitter=False)
        assert c.get_or_load("k1", loader) == {"a": 1}
        assert calls["n"] == 1
        assert c.get_or_load("k1", loader) == {"a": 1}
        assert calls["n"] == 1, "第二次应命中缓存，不再调用 loader"

    def test_cache_invalidate_forces_reload(self, fake_redis):
        """失效后必须重新加载（对应「先更新 DB 再删缓存」）。"""
        calls = {"n": 0}

        def loader():
            calls["n"] += 1
            return calls["n"]

        c = cache_mod.CacheAside("t", default_ttl=60, use_jitter=False)
        assert c.get_or_load("k1", loader) == 1
        assert c.get_or_load("k1", loader) == 1
        c.invalidate("k1")
        assert c.get_or_load("k1", loader) == 2, "失效后应回源拿到新值"

    def test_penetration_null_caching(self, fake_redis):
        """防穿透：查不存在的数据时，空值被缓存，loader 不会被反复调用。"""
        calls = {"n": 0}

        def loader():
            calls["n"] += 1
            return None  # 数据不存在

        c = cache_mod.CacheAside("t", default_ttl=60, null_ttl=30, use_jitter=False)
        assert c.get_or_load("ghost", loader) is None
        assert calls["n"] == 1
        assert c.get_or_load("ghost", loader) is None
        assert calls["n"] == 1, (
            "防穿透失败：空值未被缓存，第 2 次又打到 DB（这正是被恶意刷的漏洞）"
        )

    def test_penetration_deferred_by_bloom(self, fake_redis):
        """布隆过滤器：能判断「一定不存在」，在查缓存前就拦掉。"""
        bf = cache_mod.BloomFilter("docs", bits=1 << 16, hashes=7)

        for i in range(100):
            bf.add(f"doc-{i}")

        # 已存在的元素：一定返回 True（可能）
        assert bf.might_contain("doc-5") is True

        # 不存在的元素：大概率返回 False（一定不存在）
        false_negatives = sum(
            1 for i in range(1000, 1100) if bf.might_contain(f"doc-{i}") is True
        )
        assert false_negatives < 30, (
            f"布隆过滤器误判过多：1000~1100 中 {false_negatives} 个被错判为存在"
        )

    def test_breakdown_mutex_single_reload(self, fake_redis):
        """防击穿：热点 key 过期瞬间，多个并发只会有 1 个回源。"""
        calls = {"n": 0}
        calls_lock = threading.Lock()

        def slow_loader():
            with calls_lock:
                calls["n"] += 1
            time.sleep(0.2)  # 模拟慢查询
            return {"data": "hot"}

        c = cache_mod.CacheAside("t", default_ttl=60, use_jitter=False, use_mutex=True)

        results: list = []
        results_lock = threading.Lock()

        def worker():
            r = c.get_or_load("hot-key", slow_loader)
            with results_lock:
                results.append(r)

        threads = [threading.Thread(target=worker) for _ in range(20)]
        start = time.time()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        elapsed = time.time() - start

        assert len(results) == 20
        assert all(r == {"data": "hot"} for r in results), "所有请求都应拿到正确数据"
        # 有互斥锁时，回源次数应远小于并发数
        assert calls["n"] <= 3, (
            f"防击穿失败：{calls['n']} 次回源（期望 <=3）。"
            f"无防护时会是 20 次同时打 DB"
        )
        assert elapsed < 5, f"耗时过长：{elapsed:.2f}s"

    def test_avalanche_jitter_spreads_ttl(self, fake_redis):
        """防雪崩：TTL 加抖动后，各 key 过期时间不完全相同。"""
        c = cache_mod.CacheAside("t", default_ttl=100, use_jitter=True)

        ttls = []
        for i in range(50):
            c.get_or_load(f"k{i}", lambda: {"v": 1})
            ttls.append(fake_redis.ttl(redis_client.key("cache", "t", f"k{i}")))

        unique = len(set(ttls))
        assert unique > 5, (
            f"防雪崩失败：50 个 key 只有 {unique} 种 TTL。"
            f"不加抖动时它们会同时过期，瞬间打爆 DB"
        )
        # TTL 抖动的语义是「在基础 TTL 上增加 0~20%」，
        # 但 TTL 命令返回整秒且随时钟流逝，故允许 1 秒的向下误差。
        assert min(ttls) >= 99, f"抖动不应低于基础 TTL，实际最小值 {min(ttls)}"
        assert max(ttls) <= 121, f"抖动幅度应受控（<=100*1.2），实际最大 {max(ttls)}"

    def test_no_jitter_causes_same_ttl(self, fake_redis):
        """对照：不加抖动时，TTL 完全相同（这就是雪崩的成因）。"""
        c = cache_mod.CacheAside("t", default_ttl=100, use_jitter=False)
        ttls = []
        for i in range(50):
            c.get_or_load(f"k{i}", lambda: {"v": 1})
            ttls.append(fake_redis.ttl(redis_client.key("cache", "t", f"k{i}")))

        assert len(set(ttls)) == 1, (
            f"不加抖动应得到相同 TTL（证明雪崩成因），实际有 {len(set(ttls))} 种"
        )


# ============================================================
# 四、降级行为（Redis 不可用时不应拖垮应用）
# ============================================================

class TestGracefulDegradation:
    """验证 Redis 不可用时各模块优雅降级，不抛异常。"""

    def test_ratelimit_falls_back_to_local(self, monkeypatch):
        """Redis 挂了时，限流退化为本地内存（保可用性）。"""
        monkeypatch.setattr(redis_client, "get_client", lambda: None)
        monkeypatch.setattr(ratelimit_mod.redis_client, "get_client", lambda: None)
        monkeypatch.setattr(ratelimit_mod, "_default_limiter", None)

        limiter = ratelimit_mod.RedisRateLimiter(limit=3, window=60)
        allowed = sum(1 for _ in range(10) if limiter.allow("u1")[0])
        assert allowed == 3, f"降级后本地限流仍应生效（期望 3），实际 {allowed}"

    def test_cache_passthrough_on_failure(self, monkeypatch):
        """Redis 挂了时，缓存直接穿透到 loader（不影响功能）。"""
        monkeypatch.setattr(redis_client, "get_client", lambda: None)
        monkeypatch.setattr(cache_mod.redis_client, "get_client", lambda: None)

        c = cache_mod.CacheAside("t")
        assert c.get_or_load("k", lambda: {"ok": True}) == {"ok": True}

    def test_lock_degrades_to_no_lock(self, monkeypatch):
        """Redis 挂了时，锁退化为无锁（明确取舍：宁可并发风险也不卡死业务）。"""
        monkeypatch.setattr(redis_client, "get_client", lambda: None)
        monkeypatch.setattr(lock_mod.redis_client, "get_client", lambda: None)

        lock = lock_mod.RedisLock("t")
        assert lock.acquire() is True, "降级模式应放行（否则业务完全卡死）"
