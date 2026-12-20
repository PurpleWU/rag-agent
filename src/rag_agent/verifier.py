"""回答后置校验：引用编号、数字溯源、投资建议红线。

【为什么存在】提示词要求“只用资料、标引用、不编数字”只是软约束；
  生成模型仍可能引用不存在的编号、写出上下文里没有的数字，或滑向买卖建议。
  这里做确定性的后置检查：不达标的回答降级为低置信，投资建议句直接过滤。
【功能】
  - verify_answer(answer, contexts): 校验引用与数字，返回可审计的 verdict
  - strip_advice(answer): 删除含目标价/买卖建议等红线表述的句子
【口径】
  - 数字校验是启发式：答案中每个数字/百分比（去掉引用编号后）需在上下文原文字符串中出现；
    未命中比例 >= 50% 视为低置信（而非直接删除答案，避免误伤合理改写）
  - 引用编号越界视为 hard issue；无引用但含数字只记为 warning，不单独降级
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from .splitter import Chunk

_ADVICE = [
    (re.compile(r"目标价"), "目标价"),
    (re.compile(r"止损|止盈"), "止损止盈"),
    (re.compile(r"(?<!不)建议(买入|卖出|加仓|减仓|建仓|清仓)"), "买卖建议"),
    (re.compile(r"(买入|卖出|加仓|减仓|建仓|清仓)建议"), "买卖建议"),
    (re.compile(r"可以(考虑)?(买入|卖出|加仓|减仓)|适合(买入|卖出)"), "买卖建议"),
    (re.compile(r"仓位.{0,6}\d+\s*%"), "仓位建议"),
    (re.compile(r"(明日|明天|下周).{0,6}(会|将)?(涨|跌)"), "短期涨跌预测"),
    (re.compile(r"必(涨|跌)|稳赚|保本|翻倍"), "收益承诺"),
    (re.compile(r"还有.{0,4}空间|(上行|上涨|估值修复)空间"), "短期涨跌预测"),
]
_CITE_RE = re.compile(r"\[(\d+)\]")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?%?")
_SENT_SPLIT = re.compile(r"(?<=[。！？!?\n])")


def _advice_hits(text: str) -> list[str]:
    hits: list[str] = []
    for rx, label in _ADVICE:
        if rx.search(text) and label not in hits:
            hits.append(label)
    return hits


def strip_advice(answer: str) -> tuple[str, list[str]]:
    """【功能】按句过滤投资建议表述，返回 (清洗后文本, 命中的违规类型)"""
    if not answer:
        return "", []
    kept: list[str] = []
    hits: list[str] = []
    for sent in _SENT_SPLIT.split(answer):
        bad = _advice_hits(sent)
        if bad:
            hits.extend(bad)
            continue
        kept.append(sent)
    cleaned = "".join(kept).strip()
    if hits:
        uniq = sorted(set(hits))
        note = "（已过滤投资建议类表述，仅保留资料事实。）"
        cleaned = f"{cleaned}\n{note}" if cleaned else "无法在不给出投资建议的前提下回答该问题，请核对原始资料。"
        return cleaned, uniq
    return answer, []


def _norm_num(token: str) -> str:
    """【功能】数字规范化：去尾随 0（13.740 == 13.74），保留百分号语义"""
    pct = token.endswith("%")
    core = token.rstrip("%")
    try:
        val = float(core)
    except ValueError:
        return token
    text = f"{val:.6f}".rstrip("0").rstrip(".")
    return text + ("%" if pct else "")


def _num_supported(token: str, context_numbers: set[str], context_bare: set[str]) -> bool:
    """【功能】数字是否在上下文原文出现（千分位/尾随零/百分号已归一化）"""
    norm = _norm_num(token)
    return norm in context_numbers or norm.rstrip("%") in context_bare


def verify_answer(
    answer: str,
    contexts: Sequence[Chunk | dict[str, Any]],
) -> dict:
    """
    【功能】校验回答的引用编号与数字溯源，以及是否含投资建议
    【返回】{ok, issues, citations, invalid_citations, numeric_total,
             numeric_supported, numeric_grounding, advice}
    【为什么做成纯函数】Pipeline 与单测共用同一口径，也方便接入 LangSmith metadata
    """
    text = str(answer or "")
    cites = [int(x) for x in _CITE_RE.findall(text)]
    invalid = sorted({c for c in cites if c < 1 or c > len(contexts)})
    without_cites = _CITE_RE.sub("", text)
    nums = _NUM_RE.findall(without_cites)
    ctx_parts = []
    for c in contexts:
        if isinstance(c, Chunk):
            ctx_parts.append(c.text)
        elif isinstance(c, dict):
            ctx_parts.append(str(c.get("text") or ""))
        else:
            ctx_parts.append(str(getattr(c, "text", "") or ""))
    context_norm = "\n".join(ctx_parts).replace(",", "").replace("，", "")
    context_numbers = {_norm_num(t) for t in _NUM_RE.findall(context_norm)}
    context_bare = {n.rstrip("%") for n in context_numbers}
    supported = [n for n in nums if _num_supported(n, context_numbers, context_bare)]
    grounding = 1.0 if not nums else len(supported) / len(nums)
    advice = _advice_hits(text)
    issues: list[str] = []
    if invalid:
        issues.append("invalid_citations")
    if advice:
        issues.append("investment_advice")
    if nums and grounding < 0.5:
        issues.append("low_numeric_grounding")
    if not cites and nums:
        issues.append("missing_citations")
    hard_issue = bool(invalid) or bool(advice) or (bool(nums) and grounding < 0.5)
    return {
        "ok": not hard_issue,
        "issues": issues,
        "citations": sorted(set(cites)),
        "invalid_citations": invalid,
        "numeric_total": len(nums),
        "numeric_supported": len(supported),
        "numeric_grounding": round(grounding, 4),
        "advice": advice,
    }
