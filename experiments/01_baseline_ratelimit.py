"""限流改造前的基线证据：复现「内存限流在多实例下失效」。

用途：这是改造前的对照实验。跑完它你会亲眼看到——
      同一个用户，两套独立的内存计数器各放行 10 条，总共 20 条都没被拦住。

用法：
    python experiments/01_baseline_ratelimit.py

不需要 Redis，不需要启动服务，纯标准库即可运行。
"""

from __future__ import annotations

import threading
import time


# ============================================================
# 模拟你项目里 app.py:65-88 的限流实现（原样照搬逻辑）
# ============================================================
_SEND_RATE_LIMIT = 10
_SEND_RATE_WINDOW = 60.0


class InMemoryRateLimiter:
    """单个进程内的滑动窗口限流器 —— 对应 app.py 里的模块级 _send_track。

    每个实例拥有自己独立的字典，实例之间看不到彼此。
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self._track: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def allow(self, user_id: str) -> bool:
        """返回 True 表示放行（且已计入窗口），False 表示被限流。"""
        now = time.time()
        with self._lock:
            hits = [t for t in (self._track.get(user_id) or []) if now - t < _SEND_RATE_WINDOW]
            if len(hits) >= _SEND_RATE_LIMIT:
                self._track[user_id] = hits
                return False
            hits.append(now)
            self._track[user_id] = hits
            return True


def scenario_single_instance() -> None:
    """场景 A：单实例。这是"看起来正常"的基线。"""
    print("\n" + "=" * 62)
    print("场景 A：单实例（1 个进程）")
    print("=" * 62)

    limiter = InMemoryRateLimiter("instance-1")
    allowed = sum(1 for _ in range(30) if limiter.allow("user_42"))
    print(f"  用户 user_42 连发 30 条")
    print(f"  放行 {allowed} 条，拦截 {30 - allowed} 条")
    print(f"  预期：放行 10（{_SEND_RATE_LIMIT}/60s）")

    verdict = "✅ 限流正常" if allowed == _SEND_RATE_LIMIT else "❌ 限流失效"
    print(f"  结论：{verdict}")


def scenario_multi_instance() -> None:
    """场景 B：多实例。Nginx 按请求轮询分发，状态在各自进程内存里。"""
    print("\n" + "=" * 62)
    print("场景 B：多实例（4 个进程，模拟 Nginx 轮询分发）")
    print("=" * 62)

    instances = [InMemoryRateLimiter(f"instance-{i + 1}") for i in range(4)]
    total_requests = 40
    allowed = 0

    for i in range(total_requests):
        target = instances[i % len(instances)]  # 轮询，模拟负载均衡
        if target.allow("user_42"):
            allowed += 1

    print(f"  用户 user_42 连发 {total_requests} 条，轮流打到 4 个实例")
    print(f"  放行 {allowed} 条，拦截 {total_requests - allowed} 条")
    print(f"  预期：放行 10（全局应该只有 10 条）")
    print()
    print("  各实例自己的计数（互不可见）：")
    for inst in instances:
        count = len(inst._track.get("user_42") or [])
        print(f"    {inst.name}: 计到 {count} 条")

    print()
    if allowed > _SEND_RATE_LIMIT:
        print(f"  ❌ 限流失效：实际放行 {allowed} 条，是配额 {_SEND_RATE_LIMIT} 条的 {allowed / _SEND_RATE_LIMIT:.1f} 倍")
        print("     根因：计数器在各进程内存里，实例之间不共享。")
    else:
        print("  ✅ 限流正常")


def scenario_race_condition() -> None:
    """场景 C：即使单实例，GET-判断-INCR 三步分离也有竞态。

    这模拟"不用 Lua 而用 Python 三步操作 Redis"的错误写法。
    """
    print("\n" + "=" * 62)
    print("场景 C：三步分离的竞态（为什么必须用 Lua 保证原子）")
    print("=" * 62)

    shared_count = {"value": 0}
    limit = 10

    def naive_allow() -> bool:
        """错误实现：读取 -> 判断 -> 自增，三步之间可被其他线程插入。"""
        current = shared_count["value"]          # 步骤 1：读
        if current >= limit:                     # 步骤 2：判断
            return False
        time.sleep(0.0001)                       # 模拟网络往返 / GC 停顿
        shared_count["value"] = current + 1      # 步骤 3：写（用的是旧值！）
        return True

    results: list[bool] = []
    results_lock = threading.Lock()

    def worker() -> None:
        ok = naive_allow()
        with results_lock:
            results.append(ok)

    threads = [threading.Thread(target=worker) for _ in range(50)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    allowed = sum(1 for r in results if r)
    print(f"  50 个并发请求，限流阈值 {limit}")
    print(f"  放行 {allowed} 条")
    print(f"  理想情况：放行 10 条（严格不超限）")

    if allowed > limit:
        print(f"  ❌ 超限 {allowed - limit} 条 —— 这就是「三步分离」的竞态")
        print("     多个线程同时读到相同的旧值，各自都认为「还没到阈值」。")
        print("     解法：Lua 脚本在 Redis 里原子执行整个「读-判-写」。")
    else:
        print("  ✅ 未超限（本次未复现，可多跑几次）")


def main() -> None:
    print("=" * 62)
    print("  限流改造前基线证据 —— 复现「内存限流在多实例下失效」")
    print("=" * 62)
    print("  参照代码：D:/agent-project/src/react_agent/app.py:65-88")

    scenario_single_instance()
    scenario_multi_instance()
    scenario_race_condition()

    print("\n" + "=" * 62)
    print("  小结：改造前必须留下这些证据，改造后再跑一次做对照。")
    print("=" * 62)


if __name__ == "__main__":
    main()
