"""检索评估流水线入口：Hit@k / MRR / Recall / 负例误答率 + 基线门禁。

【为什么存在】把“检索改动有没有变好”变成一条可重复执行的命令：
  直接加载 release 的向量与 BM25 索引，只跑 Pipeline.retrieve()（不经过 FAQ/缓存/生成），
  支持 dense / hybrid 对比、阈值扫描、基线与回退阈值，可不达标返回非 0 退出码。
【功能】
  - 评估 eval/qa_set.jsonl，输出 Hit@1/3/5/10、MRR@5/10、Recall@5、负例误答率
  - 支持 --mode dense|hybrid、--min-score 校准 / --sweep-min-score 扫描
  - 支持 --json 保存明细、--update-baseline 更新基线、--baseline 对比基线
  - --only-misses 打印失败用例，便于定位召回/排序问题
【使用方法】
  .venv/bin/python scripts/retrieval_eval.py --mode hybrid
  .venv/bin/python scripts/retrieval_eval.py --sweep-min-score 0,0.2,0.3,0.4
  .venv/bin/python scripts/retrieval_eval.py --baseline eval/baseline.json \
      --fail-under hit@5=0.80,mrr@5=0.70 --max-regression 0.03
  .venv/bin/python scripts/retrieval_eval.py --offline   # 不调 API，验证流程
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_agent.evaluation import compare_baseline, evaluate_retrieval, load_qa_cases  # noqa: E402
from rag_agent.runtime import build_runtime  # noqa: E402

DEFAULT_QA = ROOT / "eval" / "qa_set.jsonl"
DEFAULT_DATA = ROOT / "data"


def _parse_ks(raw: str) -> tuple[int, ...]:
    ks = tuple(sorted({int(x) for x in raw.split(",") if x.strip()}))
    if not ks:
        raise ValueError("--ks 不能为空")
    return ks


def _parse_floors(raw: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in (raw or "").split(","):
        item = item.strip()
        if not item:
            continue
        key, sep, val = item.partition("=")
        if not sep:
            raise ValueError(f"非法 --fail-under 项：{item}（应形如 hit@5=0.8）")
        out[key.strip()] = float(val)
    return out


def _resolve_release(data_dir: Path, release: str) -> Path | None:
    if not release:
        return None
    p = Path(release)
    if p.is_absolute():
        return p
    return data_dir / p


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _fmt_metrics(metrics: dict) -> str:
    return "  ".join(f"{k}={v:.4f}" for k, v in metrics.items())


def _print_misses(report: dict, k: int = 5) -> None:
    key = f"hit@{k}"
    missed = []
    for d in report.get("details") or []:
        if d.get("negative"):
            if d.get("false_positive"):
                missed.append(d)
        elif not (d.get("hit") or {}).get(key):
            missed.append(d)
    print(f"\n失败用例（命中标准 {key}，共 {len(missed)} 条）：")
    for d in missed:
        if d.get("negative"):
            print(f"  [负例误答] {d['id']} {d['question']} -> {d.get('retrieved')[:3]}")
        else:
            print(
                f"  [未命中] {d['id']} {d['question']} 期望={d.get('expected')} "
                f"rank={d.get('rank')} 实际={d.get('retrieved')[:3]}"
            )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="rag-agent 检索评估（Hit@k/MRR/负例）")
    ap.add_argument("--qa", default=str(DEFAULT_QA))
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA))
    ap.add_argument("--release", default="", help="release 目录（相对 data-dir 或绝对路径）；默认 current")
    ap.add_argument("--offline", action="store_true", help="用 HashEmbedder，不调 embedding API")
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--ks", default="1,3,5,10")
    ap.add_argument("--mode", choices=["hybrid", "dense"], default="hybrid")
    ap.add_argument("--recall-k", type=int, default=None)
    ap.add_argument("--rrf-k", type=int, default=None)
    ap.add_argument("--min-score", type=float, default=None)
    ap.add_argument("--sweep-min-score", default="", help="逗号分隔阈值，扫描负例误答率与 Hit/MRR 的取舍")
    ap.add_argument("--no-graph", action="store_true", help="关闭实体图谱解析（消融对比用）")
    ap.add_argument("--no-rerank", action="store_true", help="关闭强词项重排（消融对比用）")
    ap.add_argument("--no-model-rerank", action="store_true", help="关闭模型重排（gte-rerank，消融对比用）")
    ap.add_argument("--json", default="", help="把完整报告（含明细）写入该路径")
    ap.add_argument("--update-baseline", default="", help="把本次摘要写入基线 JSON")
    ap.add_argument("--baseline", default="", help="与基线 JSON 对比")
    ap.add_argument("--fail-under", default="", help="硬阈值，如 hit@5=0.80,mrr@5=0.70")
    ap.add_argument("--max-regression", type=float, default=0.03)
    ap.add_argument("--only-misses", action="store_true")
    args = ap.parse_args(argv)

    if not args.offline:
        from rag_agent.cli import load_env

        load_env()

    try:
        ks = _parse_ks(args.ks)
        floors = _parse_floors(args.fail_under)
        data_dir = Path(args.data_dir)
        qa_path = Path(args.qa)
        cases = load_qa_cases(qa_path)
        if not cases:
            raise ValueError(f"评估集为空：{qa_path}")
        rel = _resolve_release(data_dir, args.release)
        rt = build_runtime(
            rel,
            data_dir=data_dir,
            offline=args.offline,
            dim=args.dim,
            top_k=max(ks),
            generator=lambda q, c: "（eval 不调用生成）",
            use_hybrid=(args.mode == "hybrid"),
            recall_k=args.recall_k,
            rrf_k=args.rrf_k,
            min_score=args.min_score,
            use_graph=not args.no_graph,
            use_rerank=not args.no_rerank,
            use_model_rerank=not args.no_model_rerank,
        )
        pipeline = rt.pipeline
        # 评估/阈值扫描时同一批问题会重复检索，缓存查询向量避免重复调 embedding API
        _orig_embed = pipeline.store._embed
        _embed_cache: dict[str, list[float]] = {}

        def _cached_embed(text: str):
            if text not in _embed_cache:
                _embed_cache[text] = _orig_embed(text)
            return _embed_cache[text]

        pipeline.store._embed = _cached_embed

        if args.sweep_min_score:
            thresholds = [float(x) for x in args.sweep_min_score.split(",") if x.strip()]
            original = pipeline.min_score
            print(f"阈值扫描（release={rt.version} mode={args.mode} cases={len(cases)}）：")
            print(f"  {'min_score':>9}  {'hit@5':>7}  {'mrr@5':>7}  {'neg_fp':>7}  {'fused':>6}")
            for t in thresholds:
                pipeline.min_score = float(t)
                rep = evaluate_retrieval(
                    lambda q, f, k: pipeline.retrieve(q, filter=f, top_k=k), cases, ks=ks,
                )
                m = rep["metrics"]
                fused = sum(1 for d in rep["details"] if d.get("retrieved"))
                print(
                    f"  {t:>9.3f}  {m.get('hit@5', 0):>7.4f}  {m.get('mrr@5', 0):>7.4f}  "
                    f"{m.get('negative_fp_rate', 0):>7.4f}  {fused:>6}"
                )
            pipeline.min_score = original
            return 0

        report = evaluate_retrieval(
            lambda q, f, k: pipeline.retrieve(q, filter=f, top_k=k), cases, ks=ks,
        )
        config = {
            "mode": "hybrid" if rt.hybrid else "dense",
            "recall_k": rt.recall_k,
            "rrf_k": rt.rrf_k,
            "min_score": rt.min_score,
            "rerank": rt.rerank,
            "model_rerank": rt.model_rerank,
            "graph_ready": rt.graph_ready,
            "map_reduce": rt.map_reduce,
            "offline": args.offline,
            "ks": list(ks),
        }
        print(
            f"release={rt.version} chunks={rt.chunks} mode={config['mode']} "
            f"min_score={config['min_score']} cases={len(cases)}"
        )
        print(f"指标：{_fmt_metrics(report['metrics'])}")
        if report["slices"]:
            print("分片：")
            for field, values in report["slices"].items():
                parts = []
                for val, row in sorted(values.items()):
                    bits = [f"n={row['n']}"]
                    for key in ("hit@5", "mrr@5", "negative_fp_rate"):
                        if key in row:
                            bits.append(f"{key}={row[key]:.4f}")
                    parts.append(f"{val}({' '.join(bits)})")
                print(f"  {field}: " + "  ".join(parts))
        if args.only_misses:
            _print_misses(report, k=5 if 5 in ks else ks[-1])

        payload = {
            "version": 1,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "qa": {
                "path": _display_path(qa_path),
                "cases": len(cases),
                "sha256": _sha256(qa_path),
            },
            "release": rt.version,
            "config": config,
            "summary": report["summary"],
            "metrics": report["metrics"],
            "slices": report["slices"],
        }
        if args.json:
            out = Path(args.json)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                json.dumps({**payload, "details": report["details"]}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"完整报告 → {out}")
        if args.update_baseline:
            bp = Path(args.update_baseline)
            bp.parent.mkdir(parents=True, exist_ok=True)
            bp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"基线已更新 → {bp}")

        if args.baseline:
            bp = Path(args.baseline)
            if not bp.exists():
                raise FileNotFoundError(f"基线不存在：{bp}")
            baseline = json.loads(bp.read_text(encoding="utf-8"))
            cmp = compare_baseline(report, baseline, floors=floors,
                                   max_regression=args.max_regression)
            print("\n与基线对比：")
            for name, row in cmp["deltas"].items():
                delta = row.get("delta")
                delta_s = f"{delta:+.4f}" if delta is not None else "  n/a"
                print(f"  {name}: {row['current']:.4f} 基线={row['baseline']} delta={delta_s} [{row['status']}]")
            if not cmp["ok"]:
                print("未通过门禁：")
                for failure in cmp["failures"]:
                    print(f"  - {failure}")
                return 1
            print("门禁通过")
        elif floors:
            # 没有基线时只检查硬阈值
            cmp = compare_baseline(report, {}, floors=floors, max_regression=args.max_regression)
            if not cmp["ok"]:
                print("未通过阈值：")
                for failure in cmp["failures"]:
                    print(f"  - {failure}")
                return 1
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"评估失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
