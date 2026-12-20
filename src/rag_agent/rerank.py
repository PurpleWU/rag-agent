"""轻量确定性重排序：强化证券代码/数字等“强词项”命中，不改动原融合顺序太多。

【为什么存在】向量/BM25/混合 RRF 在股票代码、精确数字这类 token 上仍可能被模板化
  同报告期文档淹没（评估集里 sz002142 曾排第 6）。这里在融合后用确定性规则做一次
  小幅重排：查询里的强词项（6 位代码、带小数的数字/百分比）若出现在候选 chunk 中，
  直接加分。零外部依赖、零延迟、可单测。
【功能】
  - strong_tokens(query): 提取代码/精确数字/百分比
  - rerank(query, results, top_k): 对 [(Chunk, score)] 重排并截断
"""

from __future__ import annotations

import re
from typing import Sequence

from .splitter import Chunk

_STRONG_RE = re.compile(r"(?:sh|sz|bj)\d{6}|\d+\.\d+%?|\d{4,6}%?|\d+%")
_CODE_RE = re.compile(r"^(?:sh|sz|bj)\d{6}$")
_DECIMAL_RE = re.compile(r"^\d+\.\d+%?$")


def strong_tokens(query: str) -> list[str]:
    """【功能】抽取查询中需要精确匹配的强词项（代码、年份/数字、小数、百分比）"""
    seen: list[str] = []
    for tok in _STRONG_RE.findall((query or "").lower()):
        if tok not in seen:
            seen.append(tok)
    return seen


def _token_weight(tok: str) -> float:
    """【功能】不同强词项权重：证券代码 > 小数/百分比 > 普通年份数字"""
    if _CODE_RE.match(tok):
        return 0.06
    if _DECIMAL_RE.match(tok):
        return 0.04
    return 0.02


def rerank(
    query: str,
    results: Sequence[tuple[Chunk, float]],
    *,
    top_k: int | None = None,
) -> list[tuple[Chunk, float]]:
    """
    【功能】基于强词项命中的确定性重排
    【参数】
      query: 用户问题
      results: [(Chunk, base_score)]，通常为 RRF 融合结果
      top_k: 截断条数
    【返回】按新分数降序；同分保持原相对顺序（稳定排序）
    【为什么可解释】每个强词项命中加分固定，便于在评估失败用例里复盘
    """
    if not results:
        return []
    tokens = strong_tokens(query)
    if not tokens:
        return list(results[:top_k] if top_k is not None else results)
    scored: list[tuple[float, int, Chunk]] = []
    for pos, (chunk, base) in enumerate(results):
        haystack = (chunk.text + " " + " ".join(str(v) for v in chunk.metadata.values())).lower()
        bonus = sum(_token_weight(tok) for tok in tokens if tok in haystack)
        scored.append((float(base) + bonus, pos, chunk))
    scored.sort(key=lambda x: (-x[0], x[1]))
    out = [(chunk, score) for score, _, chunk in scored]
    return out[:top_k] if top_k is not None else out
