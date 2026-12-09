"""公共知识库批量灌库脚本：把 data/corpus/ 语料批量写入向量库 + BM25 索引。

用途：
- 遍历 data/corpus/manifest.json（由 scripts/fetch_corpus.py 生成），
  逐文档调用 rag.ingest_public_text（向量 upsert 到 PUBLIC_USER_ID +
  BM25 chunks.jsonl 追加），构建所有用户共享只读的公共领域知识库；
- 断点续传：按 doc_id 查 Chroma 已有块则跳过，可随时中断重跑；
- 幂等：doc_id 由 source_id + 文件哈希派生，重跑不产生重复向量。

运行方式（在项目根目录）：
    uv run python scripts/ingest_corpus.py                 # 全量
    uv run python scripts/ingest_corpus.py --limit 5       # 试灌前 5 个文档
    uv run python scripts/ingest_corpus.py --force         # 忽略续传强制重灌

速率参考：bge-small CPU 约 500-1000 chunk/分钟，5 万 chunk 约 1-2 小时。
"""

import argparse
import json
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))

from react_agent import rag  # noqa: E402

_MANIFEST = os.path.join(_ROOT, "data", "corpus", "manifest.json")


def _doc_ingested(doc_id: str) -> bool:
    """按 doc_id 查询公共库是否已有该文档的向量块（断点续传用）。"""
    col = rag._get_collection()
    existing = col.get(
        where={"$and": [{"doc_id": doc_id}, {"user_id": rag.PUBLIC_USER_ID}]},
        limit=1,
    )
    return bool(existing.get("ids"))


def main() -> int:
    parser = argparse.ArgumentParser(description="公共知识库批量灌库")
    parser.add_argument("--limit", type=int, default=0, help="最多灌入 N 个文档（0=不限）")
    parser.add_argument("--force", action="store_true", help="忽略已入库文档强制重灌")
    args = parser.parse_args()

    if not os.path.exists(_MANIFEST):
        print(f"未找到 manifest: {_MANIFEST}\n请先运行 scripts/fetch_corpus.py 抓取语料。")
        return 1
    with open(_MANIFEST, encoding="utf-8") as f:
        entries = json.load(f)
    if args.limit > 0:
        entries = entries[:args.limit]

    t0 = time.time()
    done = skipped = failed = total_chunks = 0
    for i, e in enumerate(entries, 1):
        doc_id = f"pub-{e['source_id']}-{e['file_hash'][:12]}"
        path = os.path.join(_ROOT, "data", "corpus", e["source_id"], e["filename"])
        label = f"[{i}/{len(entries)}] {e['source_id']}/{e['path']}"
        try:
            if not args.force and _doc_ingested(doc_id):
                skipped += 1
                continue
            text = rag.parse_document(path, e["filename"])
            n = rag.ingest_public_text(doc_id, e.get("category", "knowledge"),
                                       f"{e['repo']} · {e['path']}", text)
            total_chunks += n
            done += 1
            speed = total_chunks / max(time.time() - t0, 1) * 60
            print(f"{label} -> {n} 块（累计 {total_chunks} 块, ~{speed:.0f} 块/分钟）")
        except Exception as ex:  # noqa: BLE001 - 单文档失败不阻塞灌库
            failed += 1
            print(f"{label} -> [失败] {ex}")

    col = rag._get_collection()
    public_total = col.count() and len(col.get(where={"user_id": rag.PUBLIC_USER_ID},
                                               include=[]).get("ids") or [])
    print("\n" + "=" * 60)
    print(f"灌库完成: 新灌 {done} 文档 / {total_chunks} 块, 跳过(已入库) {skipped}, 失败 {failed}")
    print(f"耗时 {time.time() - t0:.0f}s；公共库向量块总数: {public_total}")
    print(f"BM25 chunks.jsonl 行数: "
          f"{sum(1 for _ in open(rag._BM25_CHUNKS_PATH, encoding='utf-8')) if os.path.exists(rag._BM25_CHUNKS_PATH) else 0}")
    print("（BM25 索引缓存已失效，下次检索时自动重建）")
    print("=" * 60)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
