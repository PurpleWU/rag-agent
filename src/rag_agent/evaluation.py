"""检索评估核心：Hit@k / MRR / Recall / 负例误答率、分片与基线对比。

【为什么存在】只测端到端答案对错会把“检索没召回”和“模型编答案”混在一起；
  这里直接评估 Pipeline.retrieve() 的排序结果，为混合召回/阈值/重排提供可复现的量化依据。
【功能】
  - load_qa_cases(): 读取 eval/qa_set.jsonl（兼容 expect_file 与 expect_files）
  - evaluate_retrieval(): 计算 Hit@k、MRR@k、Recall@k、负例误答率与分片指标
  - compare_baseline(): 对比基线，检查下限（floor）与回退上限（max_regression）
【口径】
  - 正例：期望文件出现在前 k 条记 Hit@k=1；第一条命中的排名 r 的倒数为 MRR 贡献
  - 负例：must_abstain=true 或没有 expect_files；检索返回非空即记为误答
  - 指标名统一为 hit@5 / mrr@5 / recall@5 / negative_fp_rate，便于 JSON 基线读写
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence


def load_qa_cases(path: str | Path) -> list[dict]:
    """
    【功能】加载并规范化 QA 测试集
    【返回】每条含 id/question/filter/expect_files/must_abstain/segment
    【为什么做规范化】同时兼容旧的 expect_file 单文件写法与新的 expect_files 列表写法
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"评估集不存在：{p}")
    cases: list[dict] = []
    seen_ids: set[str] = set()
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        raw = line.strip()
        if not raw or raw.startswith("#"):
            continue
        try:
            item = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{p} 第 {lineno} 行不是合法 JSON") from exc
        if not isinstance(item, dict) or not str(item.get("question") or "").strip():
            raise ValueError(f"{p} 第 {lineno} 行缺少 question")
        expected = item.get("expect_files")
        if expected is None:
            single = item.get("expect_file")
            expected = [single] if single else []
        if isinstance(expected, str):
            expected = [expected]
        cid = str(item.get("id") or f"case_{lineno}")
        if cid in seen_ids:
            raise ValueError(f"{p} 第 {lineno} 行 id 重复：{cid}")
        seen_ids.add(cid)
        segment = item.get("segment") if isinstance(item.get("segment"), dict) else {}
        cases.append({
            "id": cid,
            "question": str(item["question"]).strip(),
            "filter": item.get("filter") or None,
            "expect_files": [str(x) for x in expected if x],
            "must_abstain": bool(item.get("must_abstain")) or not expected,
            "segment": segment,
        })
    return cases


def _chunks_of(results: Iterable[Any]) -> list[Any]:
    """【功能】兼容 [(Chunk, score)] 与 [Chunk] 两种检索返回，统一取出 chunk"""
    chunks = []
    for item in results:
        if hasattr(item, "metadata"):
            chunks.append(item)
        elif isinstance(item, (tuple, list)) and item:
            chunks.append(item[0])
    return chunks


def _source_match(source: str, expected: str) -> bool:
    """【功能】出处匹配：支持完全相等或路径/文件名包含（expected 为期望文件）"""
    if not source or not expected:
        return False
    return source == expected or expected in source or source.endswith(expected)


def _positive_scores(
    chunks: Sequence[Any],
    expect_files: Sequence[str],
    ks: Sequence[int],
) -> dict:
    """【功能】对一条正例计算 rank、各 k 的 hit/recall 与 reciprocal_rank"""
    sources = [str(getattr(c, "metadata", {}).get("source") or "") for c in chunks]
    rank = None
    for pos, src in enumerate(sources, 1):
        if any(_source_match(src, exp) for exp in expect_files):
            rank = pos
            break
    hit = {}
    recall = {}
    reciprocal = (1.0 / rank) if rank else 0.0
    for k in ks:
        hit[k] = 1 if (rank is not None and rank <= k) else 0
        top_sources = sources[:k]
        matched = sum(
            1 for exp in expect_files
            if any(_source_match(src, exp) for src in top_sources)
        )
        recall[k] = (matched / len(expect_files)) if expect_files else 0.0
    mrr = {k: (reciprocal if (rank is not None and rank <= k) else 0.0) for k in ks}
    return {
        "rank": rank,
        "hit": hit,
        "mrr": mrr,
        "recall": recall,
        "sources": sources,
    }


def evaluate_retrieval(
    search_fn: Callable[[str, dict | None, int], Iterable[Any]],
    cases: Sequence[dict],
    *,
    ks: Sequence[int] = (1, 3, 5, 10),
) -> dict:
    """
    【功能】评估一个检索函数（只做检索，不走 FAQ/缓存/生成）
    【参数】
      search_fn: (question, filter, top_k) -> list[(Chunk, score)] 或 list[Chunk]
      cases: load_qa_cases() 的结果
      ks: 要统计的 k 列表
    【返回】{summary, metrics, slices, details}
    【使用方法】
      rep = evaluate_retrieval(
          lambda q, f, k: rt.pipeline.retrieve(q, filter=f, top_k=k), cases)
    """
    ks = sorted({int(k) for k in ks if int(k) > 0})
    if not ks:
        raise ValueError("ks 不能为空")
    if not cases:
        raise ValueError("评估集为空")
    max_k = max(ks)
    positive_count = 0
    negative_count = 0
    sums = {f"hit@{k}": 0.0 for k in ks}
    sums.update({f"mrr@{k}": 0.0 for k in ks})
    sums.update({f"recall@{k}": 0.0 for k in ks})
    neg_fp = 0
    details: list[dict] = []

    slice_acc: dict[str, dict[str, dict]] = {}

    def _add_slice(field: str, value: str, *, hit5: float | None = None,
                   mrr5: float | None = None, negative: bool = False,
                   fp: bool = False) -> None:
        bucket = slice_acc.setdefault(field, {}).setdefault(
            value, {"n": 0, "pos": 0, "neg": 0, "_hit5": 0.0, "_mrr5": 0.0, "_fp": 0}
        )
        bucket["n"] += 1
        if negative:
            bucket["neg"] += 1
            bucket["_fp"] += 1 if fp else 0
        else:
            bucket["pos"] += 1
            bucket["_hit5"] += hit5 or 0.0
            bucket["_mrr5"] += mrr5 or 0.0

    slice_k = 5 if 5 in ks else ks[-1]

    for case in cases:
        chunks = _chunks_of(search_fn(case["question"], case.get("filter"), max_k))
        segment = case.get("segment") or {}
        if case["must_abstain"]:
            negative_count += 1
            fp = bool(chunks)
            neg_fp += 1 if fp else 0
            detail = {
                "id": case["id"],
                "question": case["question"],
                "filter": case.get("filter"),
                "segment": segment,
                "negative": True,
                "false_positive": fp,
                "abstain_ok": not fp,
                "retrieved": [
                    str(getattr(c, "metadata", {}).get("source") or "") for c in chunks
                ],
            }
            for field, value in _slice_values(segment):
                _add_slice(field, value, negative=True, fp=fp)
        else:
            positive_count += 1
            scored = _positive_scores(chunks, case["expect_files"], ks)
            for k in ks:
                sums[f"hit@{k}"] += scored["hit"][k]
                sums[f"mrr@{k}"] += scored["mrr"][k]
                sums[f"recall@{k}"] += scored["recall"][k]
            detail = {
                "id": case["id"],
                "question": case["question"],
                "filter": case.get("filter"),
                "segment": segment,
                "negative": False,
                "expected": list(case["expect_files"]),
                "rank": scored["rank"],
                "hit": {f"hit@{k}": scored["hit"][k] for k in ks},
                "mrr": {f"mrr@{k}": scored["mrr"][k] for k in ks},
                "retrieved": scored["sources"][:max_k],
            }
            hit5 = float(scored["hit"][slice_k]) if slice_k in scored["hit"] else 0.0
            mrr5 = float(scored["mrr"][slice_k]) if slice_k in scored["mrr"] else 0.0
            for field, value in _slice_values(segment):
                _add_slice(field, value, hit5=hit5, mrr5=mrr5)
        details.append(detail)

    metrics: dict[str, float] = {}
    for k in ks:
        metrics[f"hit@{k}"] = sums[f"hit@{k}"] / positive_count if positive_count else 0.0
        metrics[f"mrr@{k}"] = sums[f"mrr@{k}"] / positive_count if positive_count else 0.0
        metrics[f"recall@{k}"] = sums[f"recall@{k}"] / positive_count if positive_count else 0.0
    metrics["negative_fp_rate"] = (neg_fp / negative_count) if negative_count else 0.0

    slices: dict[str, dict[str, dict]] = {}
    for field, values in slice_acc.items():
        out_values = {}
        for value, b in values.items():
            row = {"n": b["n"], "positives": b["pos"], "negatives": b["neg"]}
            if b["pos"]:
                row[f"hit@{slice_k}"] = round(b["_hit5"] / b["pos"], 4)
                row[f"mrr@{slice_k}"] = round(b["_mrr5"] / b["pos"], 4)
            if b["neg"]:
                row["negative_fp_rate"] = round(b["_fp"] / b["neg"], 4)
            out_values[value] = row
        slices[field] = out_values

    return {
        "summary": {
            "cases": len(cases),
            "positives": positive_count,
            "negatives": negative_count,
            "ks": ks,
        },
        "metrics": {k: round(v, 4) for k, v in metrics.items()},
        "slices": slices,
        "details": details,
    }


def _slice_values(segment: dict) -> list[tuple[str, str]]:
    """【功能】把 segment 字典压平成 (字段, 字符串值) 列表，过滤空值"""
    out: list[tuple[str, str]] = []
    for key, value in (segment or {}).items():
        if value is None or value == "":
            continue
        out.append((str(key), str(value)))
    return out


def lower_is_better(metric: str) -> bool:
    """【功能】判断指标方向：负例误答率越低越好，其余数值指标越高越好"""
    return metric.startswith("negative")


def compare_baseline(
    report: dict,
    baseline: dict,
    *,
    floors: dict[str, float] | None = None,
    max_regression: float = 0.03,
) -> dict:
    """
    【功能】把当前报告与基线对比，返回是否通过、逐项 delta 与失败原因
    【参数】
      report: evaluate_retrieval 返回值
      baseline: 基线（至少含 metrics 字段；可直接是报告或摘要 JSON）
      floors: 指标硬阈值，如 {"hit@5": 0.85, "mrr@5": 0.7, "negative_fp_rate": 0.1}
              对越低越好的指标，floor 按“上限”解释
      max_regression: 相对基线允许的最大回退（绝对值，默认 0.03）
    【返回】{"ok": bool, "deltas": {...}, "failures": [...]}
    """
    cur_metrics = report.get("metrics") or {}
    base_metrics = baseline.get("metrics") or {}
    floors = floors or {}
    failures: list[str] = []
    deltas: dict[str, dict] = {}

    for name, cur in cur_metrics.items():
        cur_v = float(cur)
        base_v = float(base_metrics[name]) if name in base_metrics else None
        lower = lower_is_better(name)
        row = {"current": round(cur_v, 4), "baseline": round(base_v, 4) if base_v is not None else None}
        status = "ok"
        if name in floors:
            floor = float(floors[name])
            row["floor"] = floor
            if lower and cur_v > floor:
                status = "floor_failed"
                failures.append(f"{name}={cur_v:.4f} 高于上限 {floor:.4f}")
            elif not lower and cur_v < floor:
                status = "floor_failed"
                failures.append(f"{name}={cur_v:.4f} 低于下限 {floor:.4f}")
        if base_v is not None and name in base_metrics:
            delta = cur_v - base_v
            row["delta"] = round(delta, 4)
            if lower:
                if delta > max_regression + 1e-9 and status == "ok":
                    status = "regressed"
                    failures.append(f"{name} 回退 {delta:+.4f}（允许 {max_regression:.4f}）")
            else:
                if delta < -max_regression - 1e-9 and status == "ok":
                    status = "regressed"
                    failures.append(f"{name} 回退 {delta:+.4f}（允许 {max_regression:.4f}）")
        row["status"] = status
        deltas[name] = row

    return {"ok": not failures, "deltas": deltas, "failures": failures}
