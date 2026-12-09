"""本机 Redis 服务端（零依赖启动，无需 Docker / 无需安装 Redis）。

============================================================
为什么需要它
============================================================
你的机器上：
  - Docker Desktop 装了但起不来（WSL 被安全策略拦截）
  - 没装过原生 Redis
  - GitHub 下载被 TLS 拦截

但你又想看「真的 Redis 长什么样」。这个脚本用 fakeredis 的 TcpFakeServer
在本机 **真实监听 6379 端口** —— 它就是一个标准 Redis 协议服务端：

  ✅ 任何 Redis 客户端都能连（redis-cli / Python redis / Node ioredis）
  ✅ 支持 Lua 脚本、事务、发布订阅、TTL、所有数据结构和命令
  ✅ 数据存在内存里，进程退出即清空（和真 Redis 行为一致）

  ❌ 不支持持久化落盘（RDB/AOF）
  ❌ 不支持主从复制 / 集群 / 哨兵
  ❌ 性能不如真 Redis（毕竟是 Python 实现）

结论：**用来学习和开发调试完全够用**；生产环境请用真 Redis。

============================================================
用法
============================================================
    python tools/start_redis_local.py

启动后 6379 端口就有一个 Redis 了。另开一个终端连它：

    python tools/redis_cli.py            # 我写的命令行客户端
    # 或直接用项目里的 Python 代码连（REDIS_URL=redis://localhost:6379/0）

按 Ctrl+C 停止。
"""

from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fakeredis import TcpFakeServer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="本机 Redis（内存版，零依赖）")
    parser.add_argument("--port", type=int, default=6379, help="监听端口，默认 6379")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，默认 127.0.0.1")
    args = parser.parse_args()

    server = TcpFakeServer((args.host, args.port))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    print("=" * 62)
    print("  Redis 已启动（内存版 · 零依赖 · 无需 Docker）")
    print("=" * 62)
    print(f"  地址：   redis://{args.host}:{args.port}/0")
    print()
    print("  验证方式（另开一个终端）：")
    print(f"    python tools/redis_cli.py --port {args.port}")
    print()
    print("  或直接写 Python 代码：")
    print("    import redis")
    print(f"    r = redis.Redis(host='{args.host}', port={args.port}, decode_responses=True)")
    print("    r.set('name', 'hello'); print(r.get('name'))")
    print()
    print("  停止服务：Ctrl+C")
    print("=" * 62)

    stop = threading.Event()

    def _handle(_sig, _frame):
        stop.set()

    signal.signal(signal.SIGINT, _handle)
    try:
        signal.signal(signal.SIGTERM, _handle)
    except Exception:  # noqa: BLE001
        pass

    try:
        while not stop.is_set():
            time.sleep(0.3)
    except KeyboardInterrupt:
        pass
    finally:
        print("\n正在关闭 Redis …")
        server.shutdown()
        print("已关闭。")


if __name__ == "__main__":
    main()
