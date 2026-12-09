"""Redis 命令行客户端 —— 用来亲手敲命令、看数据。

============================================================
这是干什么的
============================================================
它就是 redis-cli 的等价物：你敲一条命令，Redis 回一个结果。
目的是让你**亲眼看到** Redis 里的数据长什么样。

============================================================
用法
============================================================
先启动 Redis：
    python tools/start_redis_local.py

另开一个终端进入交互模式：
    python tools/redis_cli.py

或者直接执行一条命令：
    python tools/redis_cli.py SET name hello
    python tools/redis_cli.py GET name

进入交互模式后，可以直接敲 Redis 原生命令（大小写都行）：
    SET user:1:name 张三
    GET user:1:name
    HSET user:1 age 22 city 北京
    HGETALL user:1
    ZADD rank 100 alice 200 bob
    ZRANGE rank 0 -1 WITHSCORES
    TTL user:1:name
    TYPE user:1:name
    KEYS *            ← 列出所有 key（小数据量可用来观察）
    DBSIZE            ← 看有多少个 key
    FLUSHALL          ← 清空（危险，会删所有数据）

输入 help 看速查表，输入 exit 退出。
"""

from __future__ import annotations

import argparse
import shlex
import sys

import redis


HELP = """
──────────────────────────────────────────────────────────────
 Redis 命令速查（挑常用的）
──────────────────────────────────────────────────────────────
 【字符串 STRING】最基础的键值对
   SET key value            存一个值
   GET key                  取一个值
   SET key value EX 60      存一个值，60 秒后自动过期
   TTL key                  还剩多少秒过期（-1=永不过期，-2=不存在）
   INCR counter             数字 +1（原子操作，天然不会算错）
   APPEND key text          追加字符串

 【哈希 HASH】像一个小对象，可以只改其中一个字段
   HSET user:1 name 张三 age 22     存字段
   HGET user:1 name                 取一个字段
   HGETALL user:1                   取全部字段
   HDEL user:1 age                  删一个字段

 【列表 LIST】有序队列，可以从两端进出
   LPUSH list a b c         从左边插入
   RPUSH list a b c         从右边插入
   LRANGE list 0 -1         取全部（0 是第一个，-1 是最后一个）
   LTRIM list 0 9           只保留前 10 个（做定长队列用）
   LLEN list                长度

 【集合 SET】无序、自动去重
   SADD online u1 u2 u3     加成员
   SMEMBERS online          列出全部成员
   SCARD online             成员个数
   SISMEMBER online u1      判断是否存在

 【有序集合 ZSET】带分数的集合，自动排序
   ZADD rank 100 alice      加成员（100 是分数）
   ZRANGE rank 0 -1         按分数从小到大取
   ZRANGE rank 0 -1 WITHSCORES   连分数一起显示
   ZCARD rank               成员个数
   ZREMRANGEBYSCORE rank 0 50    删除分数在 0~50 的成员

 【键管理】
   KEYS *                   列出所有 key
   DBSIZE                   有多少个 key
   TYPE key                 看 key 是什么类型
   DEL key                  删除
   EXISTS key               是否存在（1=存在，0=不存在）
   FLUSHALL                 清空所有数据（危险）

 【事务 / Lua】
   MULTI ... EXEC           事务（多条命令一起执行）
   EVAL "return 1+1" 0      执行一段 Lua 脚本
   EVAL "return redis.call('GET', KEYS[1])" 1 mykey

 【服务器信息】
   INFO                     服务器信息（内存、连接数等）
   DBSIZE                   键总数
   PING                     测试连通性（回 PONG）
──────────────────────────────────────────────────────────────
"""


def print_result(result, indent: str = "  "):
    """把 Redis 返回值打印成人看得懂的样子。"""
    if result is None:
        print(f"{indent}(nil)  ← 值不存在")
    elif isinstance(result, bool):
        print(f"{indent}{1 if result else 0}")
    elif isinstance(result, bytes):
        print(f"{indent}{result.decode('utf-8', 'replace')}")
    elif isinstance(result, list):
        if not result:
            print(f"{indent}(empty list)  ← 空列表")
        else:
            for i, item in enumerate(result):
                if isinstance(item, bytes):
                    item = item.decode("utf-8", "replace")
                print(f"{indent}{i + 1}) {item}")
    elif isinstance(result, dict):
        if not result:
            print(f"{indent}(empty hash)")
        else:
            for k, v in result.items():
                if isinstance(k, bytes):
                    k = k.decode("utf-8", "replace")
                if isinstance(v, bytes):
                    v = v.decode("utf-8", "replace")
                print(f"{indent}{k} → {v}")
    else:
        print(f"{indent}{result}")


def run_command(client, line: str) -> bool:
    """执行一条命令。返回 False 表示要退出。"""
    line = line.strip()
    if not line:
        return True
    if line.lower() in ("exit", "quit", ":q"):
        return False
    if line.lower() in ("help", "?", "h"):
        print(HELP)
        return True

    try:
        parts = shlex.split(line)
    except ValueError as e:
        print(f"  ✗ 命令解析失败：{e}")
        return True

    cmd = parts[0].upper()
    args = parts[1:]

    # 危险命令二次确认
    if cmd in ("FLUSHALL", "FLUSHDB"):
        confirm = input(f"  ⚠️  {cmd} 会清空所有数据，确认？(yes/no): ")
        if confirm.strip().lower() not in ("yes", "y"):
            print("  已取消")
            return True

    try:
        result = client.execute_command(cmd, *args)
        print_result(result)
    except redis.exceptions.ResponseError as e:
        print(f"  ✗ Redis 报错：{e}")
        print("    提示：命令名拼错了？参数个数不对？key 类型不匹配？")
    except redis.exceptions.ConnectionError as e:
        print(f"  ✗ 连不上 Redis：{e}")
        print("    提示：先在另一个终端运行 python tools/start_redis_local.py")
    except Exception as e:  # noqa: BLE001
        print(f"  ✗ 出错：{type(e).__name__}: {e}")

    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Redis 命令行客户端")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6379)
    parser.add_argument("command", nargs="*", help="直接执行一条命令，如：SET name hello")
    args = parser.parse_args()

    client = redis.Redis(host=args.host, port=args.port, decode_responses=False)

    # 先测连通性
    try:
        client.ping()
    except redis.exceptions.ConnectionError:
        print("=" * 62)
        print("  ✗ 连不上 Redis")
        print("=" * 62)
        print(f"  地址：redis://{args.host}:{args.port}/0")
        print()
        print("  请先在另一个终端启动 Redis：")
        print("      python tools/start_redis_local.py")
        print("=" * 62)
        sys.exit(1)

    # 非交互模式：直接执行一条命令
    if args.command:
        run_command(client, " ".join(args.command))
        return

    # 交互模式
    print("=" * 62)
    print("  Redis 命令行客户端")
    print(f"  已连接 redis://{args.host}:{args.port}/0")
    print("  输入 help 看命令速查，输入 exit 退出")
    print("=" * 62)

    try:
        dbsize = client.dbsize()
        print(f"  （当前库里有 {dbsize} 个 key）\n")
    except Exception:  # noqa: BLE001
        pass

    while True:
        try:
            line = input("redis> ")
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            break
        if not run_command(client, line):
            print("再见。")
            break


if __name__ == "__main__":
    main()
