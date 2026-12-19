"""
【为什么存在】spec 里的指标（元数据覆盖率 ≥90%、FAQ 拦截率、hit@5）目前全是估算值。
  本脚本把评估变成可重跑的动作：给定语料与测试集，输出真实数字，
  并把结果落到 docs/eval_report.md，作为 spec 成功标准的实证依据。
【功能】
  - eval_metadata(): 统计元数据规则层完全命中率（不调 LLM）
  - eval_retrieval(): 统计 hit@k —— 正确出处是否出现在 top-k 检索结果里
  - eval_faq(): 统计 FAQ 三层匹配的拦截率与误命中率
  - eval_end_to_end(): 跑完整 Pipeline，统计各路径占比与平均耗时
【使用方法】
  .venv/bin/python scripts/eval.py                 # 全部指标
  .venv/bin/python scripts/eval.py --only retrieval
  # 离线模式（不花 API 额度，用 hash embedding，数字仅供功能验证）：
  .venv/bin/python scripts/eval.py --offline --dim 256
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env", override=True)

from rag_agent.embedder import DashScopeEmbedder, HashEmbedder  # noqa: E402
from rag_agent.faq import FAQChecker  # noqa: E402
from rag_agent.metadata import extract_metadata  # noqa: E402
from rag_agent.pipeline import Pipeline  # noqa: E402
from rag_agent.splitter import Chunk, split_text  # noqa: E402
from rag_agent.vectordb import VectorStore  # noqa: E402

DATA = ROOT / "data"
PDF_DIR = DATA / "pdfs"
QA_PATH = DATA / "qa_set.jsonl"


def read_text(path: Path) -> str:
    """【功能】读文本或 PDF 为纯文本【使用方法】build_index() 内部调用"""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8")


def make_embedder(offline: bool, dim: int):
    """【功能】按模式选择 embedding 实现【返回】带 embed/embed_batch 的对象"""
    return HashEmbedder(dim=dim) if offline else DashScopeEmbedder(dim=dim)


def build(offline: bool, dim: int, chunk_size: int = 500):
    """
    【功能】扫描 data/pdfs 建库，同时收集每份文件的元数据
    【返回】(store, metas, embedder) —— metas 用于统计元数据覆盖率
    【使用方法】store, metas, emb = build(args.offline, args.dim)
    """
    emb = make_embedder(offline, dim)
    store = VectorStore(embed_fn=emb.embed)
    metas, chunks = [], []
    for f in sorted(PDF_DIR.rglob("*")):
        if f.suffix.lower() not in {".pdf", ".txt", ".md"}:
            continue
        text = read_text(f)
        meta = extract_metadata(str(f.relative_to(PDF_DIR)), text)
        metas.append(meta)
        for c in split_text(text, chunk_size=chunk_size, chunk_overlap=50):
            m = dict(meta)
            m["offset"] = c.start
            chunks.append(Chunk(text=c.text, start=c.start, metadata=m))
    store.add(chunks)
    return store, metas, emb


def eval_metadata(metas: list[dict]) -> dict:
    """
    【功能】统计元数据规则层命中情况
    【参数】metas: build() 收集的每份文件元数据
    【返回】dict，含完全命中率与各字段缺失情况
    【使用方法】eval_metadata(metas)
    """
    n = len(metas)
    if not n:
        return {"files": 0, "full_hit": 0, "full_hit_rate": 0.0, "missing": {}}
    full = [m for m in metas if m.get("company") and m.get("year") and m.get("doc_type") != "unknown"]
    missing = {}
    for field in ("company", "year", "doc_type"):
        bad = [
            m.get("source", "?")
            for m in metas
            if not m.get(field) or (field == "doc_type" and m[field] == "unknown")
        ]
        if bad:
            missing[field] = bad
    return {
        "files": n,
        "full_hit": len(full),
        "full_hit_rate": len(full) / n,
        "missing": missing,
    }


def load_qa() -> list[dict]:
    """
    【功能】加载 QA 测试集
    【返回】list[dict]，每条含 question / expect_file / expect_answer / type
    【使用方法】cases = load_qa()
    """
    if not QA_PATH.exists():
        return []
    return [
        json.loads(line)
        for line in QA_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def eval_retrieval(store: VectorStore, cases: list[dict], ks=(1, 3, 5)) -> dict:
    """
    【功能】统计 hit@k：期望出处是否出现在 top-k 检索结果中
    【参数】
      store: 已建好的向量库
      cases: QA 用例，必须有 expect_file 字段
      ks: 要统计的 k 值
    【返回】dict，{k: 命中率}
    【使用方法】eval_retrieval(store, cases)
    【为什么这样写】只看最终答案对错会把检索问题和生成问题混在一起；
      hit@k 单独衡量检索质量，答案错了能立刻判断是召回没拿到还是模型编的
    """
    scored = {k: 0 for k in ks}
    total = 0
    detail = []
    for case in cases:
        expect = case.get("expect_file")
        if not expect:
            continue
        total += 1
        results = store.search(case["question"], top_k=max(ks), filter=case.get("filter"))
        files = [(c.metadata.get("source") or "") for c, _ in results]
        row = {"question": case["question"], "expect": expect}
        for k in ks:
            hit = any(expect in f for f in files[:k])
            scored[k] += hit
            row[f"hit@{k}"] = hit
        detail.append(row)
    return {
        "total": total,
        "rates": {k: (scored[k] / total if total else 0.0) for k in ks},
        "detail": detail,
    }


def eval_faq(offline: bool, dim: int, cases: list[dict]) -> dict:
    """
    【功能】统计 FAQ 拦截率与误命中率
    【参数】
      offline: 是否用本地 embedding
      dim: 向量维度
      cases: QA 用例，可用 expect_faq 字段标注"这条应该由 FAQ 回答"
    【返回】dict，含精确/模糊/模板各层命中数与误命中数
    【使用方法】eval_faq(False, 1024, cases)
    【为什么这样写】"拦截率"和"误命中率"必须一起看：
      把阈值调到 0.5 能让拦截率飙升，但误命中也会跟着爆，这才是真实的取舍曲线
    """
    emb = make_embedder(offline, dim)
    from rag_agent.embedder import CosineEmbedSim

    checker = FAQChecker(
        DATA / "faq.jsonl", embed_fn=CosineEmbedSim(emb.embed_batch), threshold=0.9
    )
    stats = {"exact": 0, "fuzzy": 0, "template": 0, "miss": 0, "wrong": 0}
    details = []
    for case in cases:
        hit = checker.check(case["question"], entities=case.get("entities"))
        want_faq = case.get("expect_faq", False)
        if hit:
            stats[hit["match_type"]] += 1
            if not want_faq:
                stats["wrong"] += 1  # 该走 RAG 的却被 FAQ 拦下 = 误命中
        else:
            stats["miss"] += 1
            if want_faq:
                stats["wrong"] += 1  # 该命中 FAQ 却没命中 = 漏召回
        details.append(
            {
                "question": case["question"],
                "expect_faq": want_faq,
                "match_type": hit["match_type"] if hit else None,
                "score": round(hit["score"], 4) if hit else None,
            }
        )
    total = len(cases)
    return {
        "total": total,
        "stats": stats,
        "intercept_rate": (stats["exact"] + stats["fuzzy"] + stats["template"]) / total
        if total
        else 0.0,
        "wrong_rate": stats["wrong"] / total if total else 0.0,
        "details": details,
    }


def eval_end_to_end(store: VectorStore, cases: list[dict], offline: bool, dim: int) -> dict:
    """
    【功能】跑完整 Pipeline，统计各路径占比与耗时
    【参数】store: 向量库；cases: QA 用例；offline: 离线模式（生成用假回答）
    【返回】dict，含 faq/cache/rag 占比与平均耗时
    【使用方法】eval_end_to_end(store, cases, False, 1024)
    """
    from rag_agent.generator import QwenGenerator

    emb = make_embedder(offline, dim)
    from rag_agent.embedder import CosineEmbedSim

    faq = FAQChecker(DATA / "faq.jsonl", embed_fn=CosineEmbedSim(emb.embed_batch), threshold=0.9)
    gen = (lambda q, c: "（offline）") if offline else QwenGenerator()
    pipe = Pipeline(store=store, faq=faq, generate_fn=gen, top_k=5)

    latencies = []
    for case in cases:
        t0 = time.perf_counter()
        pipe.ask(case["question"], filter=case.get("filter"))
        latencies.append((time.perf_counter() - t0) * 1000)
    stats = pipe.stats()
    total = sum(stats.values()) or 1
    latencies.sort()
    return {
        "total": total,
        "by_path": stats,
        "share": {k: v / total for k, v in stats.items()},
        "avg_ms": sum(latencies) / len(latencies) if latencies else 0.0,
        "p50_ms": latencies[len(latencies) // 2] if latencies else 0.0,
    }


def pct(x: float) -> str:
    """【功能】把 0~1 的比例格式化成百分比字符串"""
    return f"{x * 100:.1f}%"


def main() -> int:
    """
    【功能】跑全部或指定指标，打印报告
    【返回】0
    【使用方法】python scripts/eval.py [--only metadata|retrieval|faq|e2e] [--offline]
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["metadata", "retrieval", "faq", "e2e"], default=None)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--dim", type=int, default=1024)
    args = ap.parse_args()

    tag = "OFFLINE(hash embedding，仅验证流程)" if args.offline else "ONLINE(真实 embedding)"
    print(f"=== 评估模式：{tag} ===\n")

    cases = load_qa()
    print(f"QA 测试集：{len(cases)} 条  ({QA_PATH})\n")

    store, metas = None, []
    if args.only in (None, "retrieval", "e2e", "metadata"):
        store, metas, _ = build(args.offline, args.dim)

    if args.only in (None, "metadata"):
        r = eval_metadata(metas)
        print(f"【元数据规则层】{r['full_hit']}/{r['files']} 完全命中 = {pct(r['full_hit_rate'])}")
        if r["missing"]:
            for field, files in r["missing"].items():
                print(f"  缺 {field}: {files}")

    if args.only in (None, "retrieval") and cases:
        r = eval_retrieval(store, cases)
        line = "  ".join(f"hit@{k}={pct(v)}" for k, v in r["rates"].items())
        print(f"【检索】{r['total']} 条  {line}")

    if args.only in (None, "faq") and cases:
        r = eval_faq(args.offline, args.dim, cases)
        print(
            f"【FAQ】拦截率={pct(r['intercept_rate'])}  误判率={pct(r['wrong_rate'])}  "
            f"(exact {r['stats']['exact']} / fuzzy {r['stats']['fuzzy']} / "
            f"template {r['stats']['template']} / miss {r['stats']['miss']})"
        )

    if args.only in (None, "e2e") and cases:
        r = eval_end_to_end(store, cases, args.offline, args.dim)
        share = "  ".join(f"{k}={pct(v)}" for k, v in r["share"].items())
        print(f"【端到端】{r['total']} 次  {share}  avg={r['avg_ms']:.0f}ms  p50={r['p50_ms']:.0f}ms")

    return 0


if __name__ == "__main__":
    sys.exit(main())
