"""求职/面试准备 Agent 离线评测脚本（黄金集：evals/golden.jsonl）。

用途：
- 对 RAG 检索链路（src/react_agent/rag.py，BGE 向量化 + Chroma 检索）做
  Recall@5 与 MRR@5 评测；默认 --mode vector 走纯向量，--mode hybrid 额外
  跑「混合检索（+BM25 RRF）」与「混合检索+重排（CrossEncoder）」两组消融，
  输出对比表（面试讲述检索优化的核心证据）。hybrid 模式的 Chroma 与 BM25
  索引全部落在临时目录，不污染正式数据；
- 对 JD 结构化抽取做「无 LLM 规则基线」评测（正则启发式 vs 黄金标注，字段级
  precision/recall/F1 近似）。注意：这只是规则基线，用于回归监控与提示数据质量，
  真实 JD 抽取质量由 graph 中的 jd_parser（LLM 结构化输出）负责；
- match_score（简历-JD 匹配打分区间）样本默认 SKIP，避免评测强依赖网络；
  加 --with-llm 且环境有 OPENAI_API_KEY 时才会实际调用 LLM 校验打分区间。

运行方式（在项目根目录）：
    uv run python evals/run_eval.py                    # 纯向量评测
    uv run python evals/run_eval.py --mode hybrid      # 检索消融对比（含重排）
    uv run python evals/run_eval.py --with-llm         # 额外跑 match_score（需联网+API key）

bge 模型说明：
    检索使用 BAAI/bge-small-zh-v1.5（约 100MB）、重排使用 BAAI/bge-reranker-base
    （约 300MB），首次运行会从 HuggingFace 下载；rag.py 已内置国内镜像兜底
    （HF_ENDPOINT=https://hf-mirror.com，外部显式设置时不覆盖）。
    评测写入的向量块/BM25 索引用临时目录隔离，跑完自动清理，不污染正式数据。

退出码：
    Recall@5 >= 0.8（vector 基线）且 JD 规则抽取 F1 >= 0.5 时 exit(0)，否则 exit(1)。
    （模型加载失败时 retrieval 视为不通过，但仍会完成 jd 规则评测并打印指标。）
"""

# ruff: noqa: T201, D415  （评测脚本按设计用 print 输出报告；中文句号"。"不被 D415 识别，与 src 现状一致）

import argparse
import importlib.util
import json
import os
import re
import sys
import uuid

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_GOLDEN = os.path.join(_ROOT, "evals", "golden.jsonl")

# 在加载 embedding 模型前兜底设置国内镜像（若外部已显式设置则不覆盖）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def _load_rag():
    """按文件路径独立加载 rag 模块。

    不能 `import react_agent.rag`：包的 __init__ 会连带导入 graph.py，
    而 graph 在 import 期就会构造 LLM 客户端，评测不应依赖该链路。
    rag.py 自身只依赖标准库（重依赖均为函数内延迟导入），可安全单文件加载。
    """
    path = os.path.join(_ROOT, "src", "react_agent", "rag.py")
    spec = importlib.util.spec_from_file_location("eval_rag", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------- 公共：文本归一化与匹配 -------------------------

def _norm(s: str) -> str:
    """归一化：小写、去掉空格与常见分隔符，便于包含式匹配。"""
    return re.sub(r"[\s·、,，.。;；:：\-_/()（）\[\]{}]+", "", (s or "").lower())


def _contains_match(a: str, b: str) -> bool:
    """近似匹配：任一方的归一化串包含另一方（长度>=2 才有意义）。"""
    na, nb = _norm(a), _norm(b)
    if len(na) < 2 or len(nb) < 2:
        return na == nb
    return na in nb or nb in na


# ------------------------- 检索评测（Recall@5 / MRR@5，支持消融） -------------------------

def _mrr_at_k(ranks: list[int]) -> float:
    """MRR@k：正确结果首次出现排名的倒数取平均（rank=0 表示未命中记 0）。"""
    if not ranks:
        return 0.0
    return sum(1.0 / r for r in ranks if r > 0) / len(ranks)


def _rank_of(hit_doc_ids: list[str], expected: str) -> int:
    """正确文档在 Top-k 中的排名（1 起），未命中返回 0。"""
    for i, d in enumerate(hit_doc_ids, 1):
        if d == expected:
            return i
    return 0


def _isolate_rag_storage(rag, base_tmp: str) -> None:
    """把 rag 模块的 Chroma 与 BM25 路径重定向到评测临时目录（完全隔离正式数据）。"""
    rag._CHROMA_DIR = os.path.join(base_tmp, "chroma")
    rag._BM25_DIR = os.path.join(base_tmp, "bm25")
    rag._BM25_CHUNKS_PATH = os.path.join(rag._BM25_DIR, "chunks.jsonl")
    rag._BM25_INDEX_PATH = os.path.join(rag._BM25_DIR, "bm25.pkl")
    rag._client = None   # 让下次访问时按新路径重建 PersistentClient
    rag._bm25 = None
    rag._bm25_lock = __import__("threading").Lock()


def _run_retrieval_variant(rag, samples: list[dict], variant: str) -> dict:
    """跑一种检索变体，返回 {recall, mrr, ranks, logs}。

    variant ∈ vector / hybrid_rrf（混合不重排）/ hybrid_rerank（混合+重排）。
    全部语料 ingest 到临时隔离存储后逐 query 检索；同用户/同库多文档共存
    才是真正的检索区分度测试（单文档自检索恒为 100%）。
    """
    import shutil
    import uuid as _uuid

    logs: list[str] = []
    base_tmp = os.path.join(_ROOT, "evals", f".tmp_eval_{_uuid.uuid4().hex[:8]}")
    os.makedirs(base_tmp, exist_ok=True)
    try:
        if variant == "vector":
            _isolate_rag_storage(rag, base_tmp)
            user = "eval_" + _uuid.uuid4().hex[:12]
            for s in samples:
                rag.ingest_text(user, s["expected_doc_id"], "eval",
                                s["expected_doc_id"] + ".md", s["doc_text"])
            do_search = lambda q: rag.search(user, q, k=5)  # noqa: E731
        else:
            _isolate_rag_storage(rag, base_tmp)
            # 公共库灌入（向量 + BM25 双索引），混合检索以 PUBLIC 身份全量可见
            for s in samples:
                rag.ingest_public_text(s["expected_doc_id"], "eval",
                                       s["expected_doc_id"] + ".md", s["doc_text"])
            if variant == "hybrid_rrf":
                do_search = lambda q: rag.hybrid_search(  # noqa: E731
                    "eval_user", q, k=5, min_score=0.0, use_rerank=False)
            else:
                do_search = lambda q: rag.hybrid_search(  # noqa: E731
                    "eval_user", q, k=5, min_score=0.0, use_rerank=True)

        hits_n = 0
        ranks: list[int] = []
        for s in samples:
            got = [h["doc_id"] for h in do_search(s["query"])]
            rank = _rank_of(got, s["expected_doc_id"])
            ranks.append(rank)
            hits_n += int(rank > 0)
            logs.append(
                f"  [{'PASS' if rank > 0 else 'FAIL'}] query={s['query'][:24]}... "
                f"期望={s['expected_doc_id']} rank={rank or '-'} Top5={got}"
            )
        recall = hits_n / len(samples) if samples else 0.0
        mrr = _mrr_at_k(ranks)
        logs.append(f"  Recall@5 = {hits_n}/{len(samples)} = {recall:.2%} | MRR@5 = {mrr:.4f}")
        return {"recall": recall, "mrr": mrr, "logs": logs}
    except Exception as e:  # noqa: BLE001
        logs.append(
            f"  [错误] {variant} 检索评测未完成（常见原因：依赖未装齐或 bge 模型下载失败）: {e}"
        )
        return {"recall": None, "mrr": None, "logs": logs}
    finally:
        shutil.rmtree(base_tmp, ignore_errors=True)


def eval_retrieval(samples: list[dict], mode: str = "vector") -> tuple[
    float | None, list[str], dict[str, dict] | None
]:
    """检索评测入口。mode=vector 只跑纯向量；mode=hybrid 跑三组消融出对比表。

    返回 (vector 基线 recall 或 None, 日志, 消融结果 dict 或 None)。
    """
    logs: list[str] = []
    rag = None
    try:
        rag = _load_rag()
    except Exception as e:  # noqa: BLE001
        logs.append(f"  [错误] 无法加载 rag 模块: {e}")
        return None, logs, None

    variants = ["vector", "hybrid_rrf", "hybrid_rerank"] if mode == "hybrid" else ["vector"]
    results: dict[str, dict] = {}
    ablation: dict[str, dict] | None = None if mode != "hybrid" else {}
    baseline_recall: float | None = None
    for v in variants:
        print(f"\n  ---- 变体: {v} ----")
        res = _run_retrieval_variant(rag, samples, v)
        results[v] = res
        logs.extend(res["logs"])
        if v == "vector":
            baseline_recall = res["recall"]
        if ablation is not None:
            ablation[v] = {"recall": res["recall"], "mrr": res["mrr"]}

    if ablation is not None:
        logs.append("")
        logs.append("  消融对比（50 条检索样本）:")
        logs.append(f"  {'变体':<18}{'Recall@5':>10}{'MRR@5':>10}")
        for v in variants:
            r, m = results[v]["recall"], results[v]["mrr"]
            logs.append(f"  {v:<18}{(f'{r:.2%}' if r is not None else 'N/A'):>10}"
                        f"{(f'{m:.4f}' if m is not None else 'N/A'):>10}")
    return baseline_recall, logs, ablation


# ------------------------- JD 抽取规则基线 -------------------------

_DELIM_RE = re.compile(r"[，,、;；。！!？?：:\s（）()【】\[\]/]+")
_CONN_RE = re.compile(r"(?:以及|与|和|及|或|并|跟)")
_NOISE_PREFIX_RE = re.compile(
    r"^(?:精通|熟练掌握|熟练|熟悉|掌握|了解|深入理解|理解|具备|有|负责|从事|能够|可以|使用|用过"
    r"|良好的|良好|扎实的|扎实|优秀的|优秀|较强的|较强|基本的|一定的|优先|加分项|岗位职责|岗位要求|要求|岗位)"
)
# 明显不是技能词的片段（学历/年限/薪资/职责叙述等），从技能候选中剔除
_SKIP_TOKEN_RE = re.compile(
    r"学历|经验|薪资|薪酬|工资|年以上|以下|岗位|职责|优先|加分|工程师|方向|福利|地点"
    r"|^\d|开发$|维护$|建设$|迭代$|意识$|能力$|思维$|习惯$"
)
# 技能短语尾部的动作/属性词（先剥尾再判噪声，如「RAG系统落地经验」->「RAG」）
_SUFFIX_RE = re.compile(
    r"(?:系统|平台|框架|工具|技术栈|方法论|经验|落地|开发|建设|优化|维护|设计|搭建|取数|建模|撰写"
    r"|编排|版本管理|容器|全家桶|生态|语言|环境|功底|数据库|方法|技巧|产品|意识|能力|经历"
    r"|构建|使用|架构|调优|经理|服务|页面)$"
)

_YEARS_RE = re.compile(r"\d+\s*(?:[-~至到]\s*)?\d*\s*年(?:以上|及以上)?")
_EDU_RE = re.compile(r"(博士|硕士|研究生|本科|大专|中专|高中)")
_SALARY_RE = re.compile(
    r"\d+\s*[Kk千万]?\s*[-~至到]\s*\d+\s*[Kk千万](?:\s*[·]\s*\d+\s*薪)?"
    r"|\d+\s*[-~至到]\s*\d+\s*K"
)


def _extract_skills(text: str) -> list[str]:
    """启发式技能抽取：标点/连词切分 -> 剥尾部动作词 -> 剥头部动词形容词 -> 噪声过滤。"""
    tokens: list[str] = []
    for part in _DELIM_RE.split(text):
        for tok in _CONN_RE.split(part):
            tok = tok.strip().rstrip("的地得")
            prev = None
            while prev != tok and tok:  # 反复剥头尾噪声词直至收敛
                prev = tok
                tok = _SUFFIX_RE.sub("", tok).strip().rstrip("的地得")
                tok = _NOISE_PREFIX_RE.sub("", tok).strip().rstrip("的地得")
            if len(tok) < 2 or _SKIP_TOKEN_RE.search(tok):
                continue
            tokens.append(tok)
    return tokens


def _skill_prf(expected: list[str], extracted: list[str]) -> tuple[float, float, float]:
    """贪心包含式匹配：每个期望技能至多匹配一个抽取词，反之亦然。"""
    used = set()
    tp = 0
    for exp in expected:
        for i, tok in enumerate(extracted):
            if i in used:
                continue
            if _contains_match(exp, tok):
                tp += 1
                used.add(i)
                break
    p = tp / len(extracted) if extracted else 0.0
    r = tp / len(expected) if expected else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def _scalar_hit(expected: str, candidates: list[str]) -> bool:
    """标量字段命中判定：任一候选与期望近似包含匹配。"""
    return any(_contains_match(expected, c) for c in candidates)


def eval_jd_extract(samples: list[dict]) -> tuple[float | None, list[str]]:
    """对每条 jd_extract 样本做规则抽取并与黄金标注比对，返回 (总体F1, 日志)。

    总体 F1 = 各样本 (skills_F1, years命中, education命中, salary命中) 四项均分
    再取样本平均。这是无 LLM 的规则基线，仅供回归参考；真实抽取由 graph 的
    jd_parser 负责。
    """
    if not samples:
        return None, ["  无 jd_extract 样本"]
    logs: list[str] = []
    per_sample: list[float] = []
    for s in samples:
        jd, exp = s["jd_text"], s["expected"]
        skills = _extract_skills(jd)
        p, r, f1 = _skill_prf(exp.get("skills", []), skills)
        years_hit = _scalar_hit(exp.get("years") or "", _YEARS_RE.findall(jd))
        edu_hit = _scalar_hit(exp.get("education") or "", _EDU_RE.findall(jd))
        sal_hit = _scalar_hit(exp.get("salary") or "", _SALARY_RE.findall(jd))
        score = (f1 + years_hit + edu_hit + sal_hit) / 4
        per_sample.append(score)
        miss = [e for e in exp.get("skills", []) if not any(_contains_match(e, t) for t in skills)]
        logs.append(
            f"  score={score:.2f} skills P/R/F1={p:.2f}/{r:.2f}/{f1:.2f} "
            f"years={'OK' if years_hit else 'MISS'} edu={'OK' if edu_hit else 'MISS'} "
            f"salary={'OK' if sal_hit else 'MISS'}"
            + (f" 漏抽技能={miss}" if miss else "")
        )
    overall = sum(per_sample) / len(per_sample)
    logs.append(f"  JD 规则基线总体 F1 = {overall:.2%}")
    return overall, logs


# ------------------------- 匹配打分区间评测（默认 SKIP） -------------------------

def eval_match_score(samples: list[dict], with_llm: bool) -> tuple[str, list[str]]:
    """match_score 样本：默认 SKIP（避免强依赖网络）；--with-llm 且有 key 时调用 LLM。"""
    if not samples:
        return "SKIP", ["  无 match_score 样本"]
    has_key = bool(os.getenv("OPENAI_API_KEY"))
    if not with_llm or not has_key:
        reason = "未指定 --with-llm" if not with_llm else "缺少 OPENAI_API_KEY"
        return "SKIP", [f"  SKIP match_score（{reason}，默认不依赖网络，共 {len(samples)} 条）"]
    logs: list[str] = []
    try:
        from langchain_deepseek import ChatDeepSeek  # 延迟导入，与 graph.py 用法一致

        llm = ChatDeepSeek(
            model=os.getenv("MODEL_NAME", "deepseek-chat"),
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1"),
            temperature=0,
        )
        ok = 0
        for s in samples:
            prompt = (
                "请评估以下简历与职位描述的匹配程度，输出 0-100 的整数分数，只输出数字。\n"
                f"简历：{s['resume_text']}\nJD：{s['jd_text']}"
            )
            resp = llm.invoke(prompt)
            nums = re.findall(r"\d+", str(resp.content))
            score = int(nums[0]) if nums else -1
            lo, hi = s["expected_range"]
            hit = lo <= score <= hi
            ok += int(hit)
            logs.append(f"  [{'PASS' if hit else 'FAIL'}] 打分={score} 期望区间=[{lo},{hi}]")
        logs.append(f"  区间命中率 = {ok}/{len(samples)}")
        return ("PASS" if ok == len(samples) else "FAIL"), logs
    except Exception as e:  # noqa: BLE001
        return "SKIP", [f"  SKIP match_score（LLM 调用失败，不阻塞评测）: {e}"]


# ------------------------- 主流程 -------------------------

def main() -> int:
    """加载黄金集，依次跑三类评测并打印汇总，返回进程退出码。"""
    parser = argparse.ArgumentParser(description="求职 Agent 离线评测")
    parser.add_argument("--mode", choices=["vector", "hybrid"], default="vector",
                        help="vector=纯向量评测；hybrid=额外跑混合/重排消融对比")
    parser.add_argument("--with-llm", action="store_true",
                        help="启用 match_score 样本的 LLM 评测（需 OPENAI_API_KEY，默认关闭）")
    args = parser.parse_args()

    by_type: dict[str, list[dict]] = {"retrieval": [], "jd_extract": [], "match_score": []}
    with open(_GOLDEN, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sample = json.loads(line)
            by_type.setdefault(sample["type"], []).append(sample)

    print("=" * 60)
    print("求职/面试准备 Agent 离线评测")
    print(f"黄金集: {_GOLDEN}")
    print(f"样本分布: retrieval={len(by_type['retrieval'])} "
          f"jd_extract={len(by_type['jd_extract'])} match_score={len(by_type['match_score'])}")
    print("=" * 60)

    print("\n[1/3] 检索评测（BGE 向量化 + Chroma，黄金集 "
          f"{len(by_type['retrieval'])} 条，mode={args.mode}）")
    recall, logs, ablation = eval_retrieval(by_type["retrieval"], mode=args.mode)
    print("\n".join(logs))

    print("\n[2/3] JD 抽取规则基线（无 LLM，正则+包含匹配近似 F1）")
    jd_f1, logs = eval_jd_extract(by_type["jd_extract"])
    print("\n".join(logs))

    print("\n[3/3] 简历-JD 匹配打分区间评测")
    match_status, logs = eval_match_score(by_type["match_score"], args.with_llm)
    print("\n".join(logs))

    print("\n" + "=" * 60)
    recall_str = "N/A(模型加载失败)" if recall is None else f"{recall:.2%}"
    jd_str = "N/A" if jd_f1 is None else f"{jd_f1:.2%}"
    print(f"汇总: Recall@5={recall_str} (阈值>=80%) | JD F1={jd_str} (阈值>=50%) "
          f"| match_score={match_status}")
    passed = (recall is not None and recall >= 0.8) and (jd_f1 is not None and jd_f1 >= 0.5)
    print(f"结果: {'PASS' if passed else 'FAIL'} -> exit({0 if passed else 1})")
    print("=" * 60)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
