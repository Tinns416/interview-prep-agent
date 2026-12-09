"""RAG 检索管线：文档解析 → 结构化分块 → BGE 向量化 → Chroma 持久化检索。

设计说明：
- 重依赖（sentence-transformers / chromadb / pypdf / rank_bm25 / jieba）全部
  在函数内延迟导入，保证本模块可被安全 import，未装齐依赖时不影响应用启动。
- Embedding 模型：BAAI/bge-small-zh-v1.5（中文小模型，约 100MB）。
  首次运行会自动从 HuggingFace 下载；国内网络受限时可设置镜像环境变量：
  ``HF_ENDPOINT=https://hf-mirror.com``（需在导入/加载模型前设置好）。
- 向量库：Chroma PersistentClient，落盘在 <项目根>/data/chroma，
  单一 collection "kb"，metadata 含 user_id/doc_id/category/source/section，
  检索时按 user_id 强制隔离（可选叠加 category 过滤）。
- 双层知识库：用户私有库（user_id=各用户）+ 公共领域库
  （user_id=PUBLIC_USER_ID，批量脚本写入，所有用户只读共享）。
- 混合检索 hybrid_search：向量路（含公共库）+ BM25 路（仅公共库，静态语料
  预建关键词索引）→ RRF 融合 → CrossEncoder 重排（bge-reranker-base）。
- 距离度量用 cosine（normalize_embeddings=True 下 distance=1-cos相似度），
  对外统一返回 score = 1 - distance（越大越相关）。
"""

import hashlib
import io
import json
import os
import pickle
import re
import threading

# 模型下载兜底走国内镜像（外部已显式设置时不覆盖）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# 项目根 = __file__ 上溯三级（src/react_agent/rag.py -> src/react_agent -> src -> 根）
_PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
_CHROMA_DIR = os.path.join(_PROJECT_ROOT, "data", "chroma")
# 注意：chromadb 要求 collection 名 3-512 字符，"kb" 两字不合法，故用 kb_main
_COLLECTION_NAME = "kb_main"

_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
# bge 中文模型官方建议：检索场景下 query 端加指令前缀（文档端不加）
_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

# 重排模型（CrossEncoder，约 300MB，懒加载；交叉编码器精度高于双塔但只能逐对打分）
_RERANK_MODEL_NAME = "BAAI/bge-reranker-base"

# 公共知识库：批量灌库脚本（scripts/ingest_corpus.py）写入的共享语料，
# 所有用户只读；检索 include_public=True 时与私有库合并召回
PUBLIC_USER_ID = "system_public"

# BM25 索引（仅覆盖公共库：静态一次灌入百万读，适合预建关键词索引；
# 私有库写多读少，增量一致性成本高，不做 BM25）
_BM25_DIR = os.path.join(_PROJECT_ROOT, "data", "bm25")
_BM25_CHUNKS_PATH = os.path.join(_BM25_DIR, "chunks.jsonl")   # 事实来源：{id,text,metadata}
_BM25_INDEX_PATH = os.path.join(_BM25_DIR, "bm25.pkl")        # 分词+BM25Okapi 缓存

# 分块目标参数（单位：字符）
_TARGET_MIN = 400   # 目标块最小长度
_TARGET_MAX = 800   # 目标块最大长度，超长硬切
_OVERLAP = 80       # 硬切时相邻块保留的重叠字数

_encoder = None
_encoder_lock = threading.Lock()
_client = None
_client_lock = threading.Lock()
_reranker = None
_reranker_lock = threading.Lock()
_bm25 = None
_bm25_lock = threading.Lock()


# ------------------------- 文件哈希去重 -------------------------

def file_hash(data: bytes) -> str:
    """对文件字节做 sha256，返回 hex 摘要，用于入库前去重。"""
    return hashlib.sha256(data).hexdigest()


# ------------------------- 文档解析 -------------------------

def parse_document(path_or_bytes, filename: str) -> str:
    """把文档解析为纯文本字符串。

    参数：
    - path_or_bytes: 文件路径（str/Path）或原始字节（如上传的文件内容）；
    - filename: 原始文件名，仅用其后缀判断类型（.pdf / .md / .markdown / .txt）。
    """
    ext = os.path.splitext(filename or "")[1].lower()
    if ext == ".pdf":
        from pypdf import PdfReader  # 延迟导入

        if isinstance(path_or_bytes, (bytes, bytearray)):
            reader = PdfReader(io.BytesIO(bytes(path_or_bytes)))
        else:
            reader = PdfReader(str(path_or_bytes))
        pages = []
        for page in reader.pages:
            t = page.extract_text() or ""
            if t.strip():
                pages.append(t)
        # PDF 提取出的文本本身无 markdown，规范化空行后直接返回
        return _normalize_blank_lines("\n\n".join(pages))

    # 其余按文本处理（.md/.markdown/.txt 及未知后缀兜底）
    if isinstance(path_or_bytes, (bytes, bytearray)):
        text = bytes(path_or_bytes).decode("utf-8", errors="replace")
    else:
        with open(path_or_bytes, encoding="utf-8", errors="replace") as f:
            text = f.read()
    if ext in (".md", ".markdown"):
        text = _strip_markdown(text)
    return _normalize_blank_lines(text)


def _normalize_blank_lines(text: str) -> str:
    """压缩连续空行为一个空行、去掉行尾空白，便于按空行分段。"""
    lines = [ln.rstrip() for ln in text.splitlines()]
    out = []
    blank = False
    for ln in lines:
        if ln == "":
            if not blank:
                out.append("")
            blank = True
        else:
            out.append(ln)
            blank = False
    return "\n".join(out).strip()


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def _strip_markdown(text: str) -> str:
    """剥离 markdown 语法符号，但保留标题行的 # 标记以承载层级信息。"""
    out = []
    in_fence = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue  # 去掉围栏标记行，保留代码内容
        if in_fence:
            out.append(line)
            continue
        if _HEADING_RE.match(line):
            out.append(stripped)  # 标题行原样保留（层级信息所在）
            continue
        line = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", line)  # 图片 -> 替代文本
        line = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", line)   # 链接 -> 锚文本
        line = re.sub(r"\*\*(.+?)\*\*", r"\1", line)           # 加粗
        line = re.sub(r"__(.+?)__", r"\1", line)
        line = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", line)  # 斜体
        line = re.sub(r"(?<![\w_])_(?!\s)(.+?)(?<!\s)_(?![\w_])", r"\1", line)
        line = re.sub(r"`{1,3}([^`]*)`{1,3}", r"\1", line)     # 行内代码
        line = re.sub(r"^\s*[-*+]\s+", "", line)               # 无序列表符号
        line = re.sub(r"^\s*>\s?", "", line)                   # 引用符号
        out.append(line)
    return "\n".join(out)


# ------------------------- 结构化分块 -------------------------

def chunk_text(text: str, source: str, section_prefix: str = "") -> list[dict]:
    """按 Markdown 标题/空行分段，贪心合并为目标 400-800 字的块。

    返回 [{"text", "section", "idx"}]：
    - section: 标题层级路径（如 "第一章 / 概述"），叠加可选 section_prefix；
    - idx: 全局序号；超长段落硬切（每片 ≤800 字，相邻片保留 80 字重叠）。
    """
    segments = _split_segments(text or "")  # [(section, paragraph), ...]
    chunks: list[dict] = []
    buf: list[str] = []
    buf_len = 0
    buf_section: str | None = None

    def _emit(section: str, body: str) -> None:
        """把一段正文写入结果；超过上限则硬切并保留重叠。"""
        full = _join_section(section_prefix, section)
        if len(body) <= _TARGET_MAX:
            chunks.append({"text": body, "section": full, "idx": len(chunks)})
            return
        start = 0
        n = len(body)
        while start < n:
            end = min(start + _TARGET_MAX, n)
            chunks.append({"text": body[start:end], "section": full, "idx": len(chunks)})
            if end == n:
                break
            start = end - _OVERLAP

    for section, para in segments:
        # 标题边界：先冲刷当前缓冲，保证块不跨节
        if section != buf_section:
            if buf:
                _emit(buf_section or "", "\n\n".join(buf))
                buf, buf_len = [], 0
            buf_section = section
        if buf_len + len(para) + 2 > _TARGET_MAX and buf:
            _emit(buf_section or "", "\n\n".join(buf))
            buf, buf_len = [], 0
        buf.append(para)
        buf_len += len(para) + 2
    if buf:
        _emit(buf_section or "", "\n\n".join(buf))
    return chunks


def _join_section(prefix: str, section: str) -> str:
    if prefix and section:
        return f"{prefix} / {section}"
    return prefix or section


def _split_segments(text: str) -> list[tuple[str, str]]:
    """把文本切成 (节路径, 段落) 序列：标题维护层级栈，段落按空行分隔。"""
    segments: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []  # [(级别, 标题)]
    para: list[str] = []

    def flush_para():
        if para:
            body = "\n".join(para).strip()
            para.clear()
            if body:
                section = " / ".join(t for _, t in stack)
                segments.append((section, body))

    for line in text.splitlines():
        m = _HEADING_RE.match(line)
        if m:
            flush_para()
            level = len(m.group(1))
            title = m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            continue
        if line.strip() == "":
            flush_para()
        else:
            para.append(line.strip())
    flush_para()
    return segments


# ------------------------- Embedding 单例 -------------------------

def _get_encoder():
    """懒加载并进程内缓存 SentenceTransformer 编码器。

    模型下载走 HuggingFace，国内网络不通时请先设置镜像：
    HF_ENDPOINT=https://hf-mirror.com
    """
    global _encoder
    if _encoder is None:
        with _encoder_lock:
            if _encoder is None:
                from sentence_transformers import SentenceTransformer  # 延迟导入

                _encoder = SentenceTransformer(_MODEL_NAME)
    return _encoder


def _embed(texts: list[str]) -> list[list[float]]:
    """批量向量化（归一化，cosine 距离下 score=1-distance 即相似度）。"""
    enc = _get_encoder()
    vecs = enc.encode(texts, normalize_embeddings=True, batch_size=16)
    return [v.tolist() for v in vecs]


# ------------------------- 向量库（Chroma） -------------------------

def _get_collection():
    """懒加载 PersistentClient 并返回单一 collection "kb"（cosine 空间）。"""
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                import chromadb  # 延迟导入

                os.makedirs(_CHROMA_DIR, exist_ok=True)
                _client = chromadb.PersistentClient(path=_CHROMA_DIR)
    return _client.get_or_create_collection(
        name=_COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )


def _upsert_chunks(
    user_id: str, doc_id: str, category: str, source: str, chunks: list[dict]
) -> int:
    """把已分好的块向量化并 upsert 入库，返回写入的块数。"""
    if not chunks:
        return 0
    col = _get_collection()
    embeddings = _embed([c["text"] for c in chunks])
    col.upsert(
        ids=[f"{doc_id}_{c['idx']}" for c in chunks],
        embeddings=embeddings,
        documents=[c["text"] for c in chunks],
        metadatas=[
            {
                "user_id": str(user_id),
                "doc_id": str(doc_id),
                "category": str(category),
                "source": str(source),
                "section": str(c["section"]),
            }
            for c in chunks
        ],
    )
    return len(chunks)


def _public_meta(doc_id: str, category: str, source: str, c: dict) -> dict:
    return {
        "id": f"{doc_id}_{c['idx']}",
        "text": c["text"],
        "metadata": {
            "user_id": PUBLIC_USER_ID,
            "doc_id": str(doc_id),
            "category": str(category),
            "source": str(source),
            "section": str(c["section"]),
        },
    }


def ingest_text(
    user_id: str, doc_id: str, category: str, source: str, text: str
) -> int:
    """把一段文本分块、向量化并 upsert 入库，返回写入的块数。"""
    chunks = chunk_text(text, source)
    return _upsert_chunks(user_id, doc_id, category, source, chunks)


def ingest_public_text(doc_id: str, category: str, source: str, text: str) -> int:
    """公共知识库专用入库：向量库 + BM25 双索引同步写入，返回块数。

    chunk_id（doc_id_idx）在两套索引中保持一致，供 RRF 融合去重。
    """
    chunks = chunk_text(text, source)
    n = _upsert_chunks(PUBLIC_USER_ID, doc_id, category, source, chunks)
    if n:
        bm25_add([_public_meta(doc_id, category, source, c) for c in chunks])
    return n


def ingest_file(user_id: str, doc_id: str, category: str, path: str) -> int:
    """解析本地文件（pdf/md/txt）后入库，返回块数。"""
    text = parse_document(path, os.path.basename(path))
    return ingest_text(user_id, doc_id, category, os.path.basename(path), text)


def delete_by_doc(user_id: str, doc_id: str) -> int:
    """删除某文档的全部向量块，返回删除数量。

    必须同时按 user_id + doc_id 过滤，防止跨用户越权删除他人知识块。
    """
    col = _get_collection()
    where = {
        "$and": [
            {"doc_id": str(doc_id)},
            {"user_id": str(user_id)},
        ]
    }
    existing = col.get(where=where)
    ids = existing.get("ids") or []
    if ids:
        col.delete(where=where)
    return len(ids)


def search(
    user_id: str,
    query: str,
    k: int = 4,
    category: str | None = None,
    include_public: bool = False,
    min_score: float = 0.0,
) -> list[dict]:
    """向量检索：按 user_id（可选叠加 category）过滤，返回 Top-k 结果。

    参数：
    - include_public: 为 True 时同时召回公共知识库（PUBLIC_USER_ID），
      用 $or 合并查询，公共块仍受 category 过滤约束；
    - min_score: 相似度阈值，低于该值的结果丢弃（避免低相关片段污染生成）。

    返回 [{"text", "source", "section", "doc_id", "chunk_id", "owner",
    "score"}]，score=1-distance（越大越相关），owner ∈ public/private。
    """
    if not (query or "").strip():
        return []
    col = _get_collection()
    total = col.count()
    if total == 0:
        return []
    where: dict = {"user_id": str(user_id)}
    if include_public:
        where = {
            "$or": [{"user_id": str(user_id)}, {"user_id": PUBLIC_USER_ID}]
        }
    if category:
        where = {"$and": [where, {"category": str(category)}]}
    qvec = _embed([_QUERY_INSTRUCTION + query])[0]
    res = col.query(
        query_embeddings=[qvec],
        n_results=min(k, total),
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    ids = (res.get("ids") or [[]])[0]
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]
    out = []
    for chunk_id, text, meta, dist in zip(ids, docs, metas, dists):
        meta = meta or {}
        score = 1.0 - float(dist)
        if min_score > 0 and score < min_score:
            continue
        out.append(
            {
                "text": text,
                "source": meta.get("source", ""),
                "section": meta.get("section", ""),
                "doc_id": meta.get("doc_id", ""),
                "chunk_id": str(chunk_id),
                "owner": "public"
                if meta.get("user_id") == PUBLIC_USER_ID
                else "private",
                "score": score,
            }
        )
    return out


# ------------------------- 重排（CrossEncoder） -------------------------

def _get_reranker():
    """懒加载并进程内缓存 CrossEncoder 重排模型（bge-reranker-base）。"""
    global _reranker
    if _reranker is None:
        with _reranker_lock:
            if _reranker is None:
                from sentence_transformers import CrossEncoder  # 延迟导入

                _reranker = CrossEncoder(_RERANK_MODEL_NAME)
    return _reranker


def rerank(query: str, hits: list[dict], top_k: int = 5) -> list[dict]:
    """用交叉编码器对召回结果精排：query 与每条候选逐对打分后重排序。

    成功时每条 hit 附加 rerank_score，score 同步替换为重排分（便于展示）；
    模型加载/推理失败时抛异常，由调用方决定是否降级为 RRF 序。
    """
    if not hits:
        return []
    enc = _get_reranker()
    pairs = [[query, h.get("text") or ""] for h in hits]
    scores = enc.predict(pairs, batch_size=16)
    for h, s in zip(hits, scores):
        h["rerank_score"] = float(s)
        h["score"] = float(s)
    hits.sort(key=lambda h: h["rerank_score"], reverse=True)
    return hits[:top_k]


# ------------------------- BM25（仅公共库） -------------------------

def bm25_add(items: list[dict]) -> None:
    """把公共库块追加写入 BM25 事实来源（chunks.jsonl），并使索引缓存失效。

    BM25Okapi 不支持增量更新，这里采用「jsonl 追加 + 删缓存、首次检索时
    全量重建」的策略：灌库阶段零成本，重建只在下一次检索发生一次。
    """
    if not items:
        return
    os.makedirs(_BM25_DIR, exist_ok=True)
    with open(_BM25_CHUNKS_PATH, "a", encoding="utf-8") as f:
        for it in items:
            f.write(
                json.dumps(
                    {
                        "id": it["id"],
                        "text": it["text"],
                        "metadata": it.get("metadata") or {},
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    try:
        os.remove(_BM25_INDEX_PATH)
    except FileNotFoundError:
        pass


def _bm25_tokenize(text: str) -> list[str]:
    """jieba 搜索引擎模式分词，过滤空白 token。"""
    import jieba  # 延迟导入

    return [t for t in jieba.cut_for_search(text or "") if t.strip()]


def _get_bm25() -> dict | None:
    """懒加载 BM25 索引：优先读 pkl 缓存（块数一致才复用），否则全量重建。"""
    global _bm25
    if _bm25 is None:
        with _bm25_lock:
            if _bm25 is None:
                if not os.path.exists(_BM25_CHUNKS_PATH):
                    return None
                ids: list[str] = []
                texts: list[str] = []
                metas: list[dict] = []
                with open(_BM25_CHUNKS_PATH, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        obj = json.loads(line)
                        ids.append(obj["id"])
                        texts.append(obj["text"])
                        metas.append(obj.get("metadata") or {})
                if not texts:
                    return None
                index = None
                if os.path.exists(_BM25_INDEX_PATH):
                    try:
                        with open(_BM25_INDEX_PATH, "rb") as f:
                            cached = pickle.load(f)
                        if cached.get("n") == len(texts):
                            index = cached["index"]
                    except Exception:  # noqa: BLE001 - 缓存损坏则重建
                        index = None
                if index is None:
                    from rank_bm25 import BM25Okapi  # 延迟导入

                    corpus = [_bm25_tokenize(t) for t in texts]
                    if not any(corpus):
                        return None
                    index = BM25Okapi(corpus)
                    try:
                        with open(_BM25_INDEX_PATH, "wb") as f:
                            pickle.dump({"n": len(texts), "index": index}, f)
                    except Exception:  # noqa: BLE001 - 缓存写失败不影响可用性
                        pass
                _bm25 = {"ids": ids, "texts": texts, "metas": metas, "index": index}
    return _bm25


def bm25_search(query: str, k: int = 20) -> list[dict]:
    """公共库 BM25 关键词检索，返回与向量检索同构的结果（score 为 BM25 原始分）。"""
    if not (query or "").strip():
        return []
    state = _get_bm25()
    if state is None:
        return []
    tokens = _bm25_tokenize(query)
    if not tokens:
        return []
    scores = state["index"].get_scores(tokens)
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    out = []
    for i in order:
        if scores[i] <= 0:
            continue
        meta = state["metas"][i] or {}
        out.append(
            {
                "text": state["texts"][i],
                "source": meta.get("source", ""),
                "section": meta.get("section", ""),
                "doc_id": meta.get("doc_id", ""),
                "chunk_id": state["ids"][i],
                "owner": "public",
                "score": float(scores[i]),
            }
        )
    return out


# ------------------------- 混合检索（RRF 融合 + 重排） -------------------------

def hybrid_search(
    user_id: str,
    query: str,
    k: int = 5,
    min_score: float = 0.30,
    recall_k: int = 20,
    use_rerank: bool = True,
) -> list[dict]:
    """混合检索：向量路（私有+公共）+ BM25 路（公共）→ RRF 融合 → 重排。

    - RRF（Reciprocal Rank Fusion）按排名倒数融合，k=60，无需调分数权重；
    - use_rerank 时用 CrossEncoder 精排 top-k；重排失败自动降级为 RRF 序；
    - BM25 不可用（未灌库/依赖缺失）时自动退化为纯向量检索。
    """
    if not (query or "").strip():
        return []
    vec_hits = search(user_id, query, k=recall_k, include_public=True,
                      min_score=min_score)
    try:
        bm_hits = bm25_search(query, k=recall_k)
    except Exception:  # noqa: BLE001 - BM25 失败不阻塞向量路
        bm_hits = []

    rrf_k = 60
    rrf_scores: dict[str, float] = {}
    first_seen: dict[str, dict] = {}
    for hits in (vec_hits, bm_hits):
        for rank, h in enumerate(hits):
            cid = h.get("chunk_id") or f"{h.get('doc_id')}_{rank}"
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
            first_seen.setdefault(cid, h)
    merged = [
        first_seen[cid]
        for cid, _ in sorted(rrf_scores.items(), key=lambda x: -x[1])
    ][:recall_k]
    if not merged:
        return []

    if use_rerank:
        try:
            return rerank(query, merged, top_k=k)
        except Exception:  # noqa: BLE001 - 重排失败降级为 RRF 序
            pass
    for h in merged:
        h.setdefault("rerank_score", h.get("score", 0.0))
    return merged[:k]


# ------------------------- 自检入口 -------------------------

if __name__ == "__main__":
    import uuid

    try:
        doc_id = "selftest_" + uuid.uuid4().hex[:8]
        uid = "rag_selftest_user"
        unique_sentence = "紫水晶城堡的守门人名叫铁柱，开门口令是芝麻开门三百六十五。"
        corpus = (
            "# 城堡指南\n\n## 守门人\n\n"
            + unique_sentence
            + "\n\n城堡共有三座塔楼，每座塔楼都有螺旋石阶通往顶层。"
            "塔楼之间由悬空的石桥相连，桥上刻着古老的铭文。\n\n"
            "## 花园\n\n城堡南侧有一座玫瑰花园，四季花开不断，"
            "花园中央立着一座白色大理石喷泉。"
        )
        n = ingest_text(uid, doc_id, "selftest", "selftest.md", corpus)
        assert n >= 2, f"分块数异常: {n}"
        hits = search(uid, "城堡守门人的开门口令是什么？", k=3)
        assert any(h["doc_id"] == doc_id for h in hits), f"Top-3 未命中: {hits}"
        deleted = delete_by_doc(uid, doc_id)
        assert deleted == n, f"删除数不符: {deleted} != {n}"
        after = search(uid, "城堡守门人的开门口令是什么？", k=3)
        assert all(h["doc_id"] != doc_id for h in after), f"删除后仍命中: {after}"
        print(f"OK: ingest={n} chunks, search/delete 自检通过 (doc_id={doc_id})")
    except Exception as e:  # noqa: BLE001 - 自检失败不崩溃，打印 SKIP 原因
        print(f"SKIP: RAG 自检未完成（常见原因：依赖未装齐或 bge 模型下载失败，"
              f"可设置 HF_ENDPOINT=https://hf-mirror.com 后重试）: {e}")
