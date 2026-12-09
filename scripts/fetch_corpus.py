"""公共知识库语料抓取脚本：从 sources.json 配置的开源仓库拉取 Markdown 语料。

用途：
- 面向 RAG 公共知识库（rag.PUBLIC_USER_ID）批量准备语料：遍历 GitHub 仓库
  文件树，按 path_glob 匹配 .md 文件，下载到 data/corpus/{source_id}/；
- 生成 data/corpus/manifest.json 记录出处（repo/ref/path/url/license）与
  file_hash（跨源内容去重），供 scripts/ingest_corpus.py 消费。

运行方式（在项目根目录）：
    uv run python scripts/fetch_corpus.py                  # 全部源
    uv run python scripts/fetch_corpus.py --source cs-notes
    uv run python scripts/fetch_corpus.py --max-files 30   # 每源最多抓 30 个

国内网络受限时可指定镜像前缀：
    set CORPUS_GH_API_PREFIX=https://api.github.com
    set CORPUS_GH_RAW_PREFIX=https://raw.githubusercontent.com
    （或指向可用的 GitHub 加速镜像）

容错策略：单个源/文件失败只告警不中断（网络受限时部分源可能不可达）。
"""

import argparse
import fnmatch
import json
import os
import re
import sys
import urllib.parse
import urllib.request

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SOURCES = os.path.join(_ROOT, "scripts", "sources.json")
_CORPUS_DIR = os.path.join(_ROOT, "data", "corpus")
_MANIFEST = os.path.join(_CORPUS_DIR, "manifest.json")

_API_PREFIX = os.environ.get("CORPUS_GH_API_PREFIX", "https://api.github.com").rstrip("/")
_RAW_PREFIX = os.environ.get("CORPUS_GH_RAW_PREFIX", "https://raw.githubusercontent.com").rstrip("/")

_MAX_FILE_BYTES = 500 * 1024  # 单文件上限 500KB（超大 md 对分块检索价值低）


def _glob_to_re(pattern: str) -> re.Pattern:
    """把 path_glob 编译为正则：** 跨目录、* 不跨目录、? 单字符。"""
    out = []
    i = 0
    while i < len(pattern):
        c = pattern[i]
        if c == "*":
            if pattern[i:i + 2] == "**":
                out.append(".*")
                i += 2
                continue
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(c))
        i += 1
    return re.compile("^" + "".join(out) + "$")


def _http_get(url: str, token: str) -> bytes:
    req = urllib.request.Request(url, headers={
        "User-Agent": "rag-corpus-fetcher/1.0",
        "Accept": "application/vnd.github+json" if "api.github" in url else "*/*",
        **({"Authorization": f"Bearer {token}"} if token else {}),
    })
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def _list_repo_md(repo: str, ref: str, token: str) -> list[dict]:
    """GitHub Trees API 拉取仓库文件树，返回其中的 .md blob 列表。"""
    url = f"{_API_PREFIX}/repos/{repo}/git/trees/{ref}?recursive=1"
    data = json.loads(_http_get(url, token).decode("utf-8"))
    if data.get("truncated"):
        print(f"  [警告] {repo} 文件树过大被截断，可能漏文件")
    return [
        {"path": it["path"], "size": it.get("size", 0)}
        for it in data.get("tree", [])
        if it.get("type") == "blob" and it.get("path", "").lower().endswith(".md")
    ]


def _safe_name(path: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", path)


def main() -> int:
    parser = argparse.ArgumentParser(description="抓取公共知识库语料")
    parser.add_argument("--source", default="", help="只抓取指定 id 的源（默认全部）")
    parser.add_argument("--max-files", type=int, default=40, help="每个源最多抓取文件数")
    args = parser.parse_args()

    token = os.environ.get("GITHUB_TOKEN", "")
    with open(_SOURCES, encoding="utf-8") as f:
        sources = json.load(f)["sources"]
    if args.source:
        sources = [s for s in sources if s["id"] == args.source]

    os.makedirs(_CORPUS_DIR, exist_ok=True)
    manifest: list[dict] = []
    if os.path.exists(_MANIFEST):
        with open(_MANIFEST, encoding="utf-8") as f:
            manifest = json.load(f)
    seen_paths = {(m["repo"], m["ref"], m["path"]) for m in manifest}
    seen_hashes = {m["file_hash"] for m in manifest}

    total_new = 0

    def _flush_manifest() -> None:
        """每抓到一个文件就落盘 manifest，进程被中断也能续传（已记录的不重抓）。"""
        with open(_MANIFEST, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=1)

    # 每源/每文件硬超时：GitHub API/网络抖动时不让单个请求挂死整个流程
    import concurrent.futures as _fut

    def _with_timeout(fn, *a, timeout: float):
        pool = _fut.ThreadPoolExecutor(max_workers=1)
        try:
            return pool.submit(fn, *a).result(timeout=timeout)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    for s in sources:
        sid, repo, ref = s["id"], s["repo"], s["ref"]
        print(f"\n[{sid}] {repo}@{ref} (license: {s['license']})", flush=True)
        try:
            files = _with_timeout(_list_repo_md, repo, ref, token, timeout=120)
        except Exception as e:  # noqa: BLE001 - 单源失败不阻塞
            print(f"  [跳过] 无法获取文件树: {e}", flush=True)
            continue
        pat = _glob_to_re(s["path_glob"])
        matched = [x for x in files if pat.match(x["path"])]
        print(f"  匹配 {len(matched)}/{len(files)} 个 md 文件（上限 {args.max_files}）")
        got = 0
        for x in matched:
            if got >= args.max_files:
                break
            if x["size"] > _MAX_FILE_BYTES:
                continue
            if (repo, ref, x["path"]) in seen_paths:
                got += 1
                continue
            out_dir = os.path.join(_CORPUS_DIR, sid)
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, _safe_name(x["path"]))
            raw_url = f"{_RAW_PREFIX}/{repo}/{ref}/{urllib.parse.quote(x['path'])}"
            if os.path.exists(out_path):
                # 断点恢复：上次运行已下载但 manifest 未落盘的文件，本地回填不重抓
                with open(out_path, "rb") as f:
                    digest = __import__("hashlib").sha256(f.read()).hexdigest()
                seen_paths.add((repo, ref, x["path"]))
                if digest not in seen_hashes:
                    manifest.append({
                        "source_id": sid, "repo": repo, "ref": ref, "path": x["path"],
                        "url": raw_url, "license": s["license"], "category": s["category"],
                        "file_hash": digest, "filename": _safe_name(x["path"]),
                        "bytes": os.path.getsize(out_path),
                    })
                    seen_hashes.add(digest)
                    _flush_manifest()
                got += 1
                continue
            try:
                body = _with_timeout(_http_get, raw_url, token, timeout=90)
            except Exception as e:  # noqa: BLE001
                print(f"  [警告] 下载失败 {x['path']}: {e}", flush=True)
                continue
            digest = __import__("hashlib").sha256(body).hexdigest()
            if digest in seen_hashes:  # 跨源内容去重
                seen_paths.add((repo, ref, x["path"]))
                got += 1
                continue
            with open(out_path, "wb") as f:
                f.write(body)
            manifest.append({
                "source_id": sid, "repo": repo, "ref": ref, "path": x["path"],
                "url": raw_url, "license": s["license"], "category": s["category"],
                "file_hash": digest, "filename": _safe_name(x["path"]),
                "bytes": len(body),
            })
            seen_paths.add((repo, ref, x["path"]))
            seen_hashes.add(digest)
            got += 1
            total_new += 1
            _flush_manifest()
            if total_new % 10 == 0:
                print(f"  …已新抓 {total_new} 个文件", flush=True)
        print(f"  完成，本源新抓 {got} 个", flush=True)

    _flush_manifest()
    print(f"\nmanifest 共 {len(manifest)} 条（本次新增 {total_new}），输出: {_MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
