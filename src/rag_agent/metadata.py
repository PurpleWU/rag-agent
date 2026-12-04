"""元数据三层打标：文件名规则 → 章节关键词表 → LLM 兜底。

设计约束（见 spec 第五章）：
- 规则层必须零成本、毫秒级，覆盖 90% 场景
- LLM 只在字段缺失时调用，且只补缺失字段，不覆盖规则层已确定的结论
- 任何 LLM 异常/脏输出都不能让索引流程中断，最差退化为"字段留空"
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

DOC_TYPE_KEYWORDS: dict[str, str] = {
    "年报": "annual_report",
    "中报": "interim_report",
    "半年报": "interim_report",
    "季报": "quarterly_report",
    "研报": "research_report",
    "新闻": "news",
}

# 顺序即优先级：匹配到第一个就返回
SECTION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "财务数据": ("营业收入", "净利润", "毛利率", "资产负债表", "现金流"),
    "风险提示": ("风险", "不确定性", "警示"),
    "业务分析": ("主营业务", "业务概要", "经营情况"),
    "管理层讨论": ("管理层讨论", "MD&A", "董事会报告"),
}

_YEAR_RE = re.compile(r"(20\d{2})")
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)
_LLM_FIELDS = ("company", "year", "doc_type")


def _strip_suffixes(stem: str) -> str:
    """取下划线前的那一段作为公司名；没有下划线时才按年份/类型关键词回剥。

    下划线是显式分隔符，比语义词可靠：``行业新闻_2025.txt`` 的公司名就是"行业新闻"，
    不能被"新闻"关键词误剥掉。
    """
    if "_" in stem:
        return stem.split("_", 1)[0].strip()

    head = _YEAR_RE.sub("", stem)
    for kw in DOC_TYPE_KEYWORDS:
        head = head.replace(kw, "")
    return head.strip(" -_.·")


def parse_filename(filename: str) -> dict:
    """第一层：从文件名提取 company / year / doc_type。

    约定格式 ``{公司}_{年份}{文档类型}.pdf``，但下划线只是可选分隔符：
    ``五粮液2022季报.pdf`` 也要能剥出公司名。
    """
    stem = Path(filename).stem
    company = _strip_suffixes(stem) or None

    m = _YEAR_RE.search(stem)
    year = m.group(1) if m else None

    doc_type = "unknown"
    for kw, dt in DOC_TYPE_KEYWORDS.items():
        if kw in stem:
            doc_type = dt
            break

    return {"company": company, "year": year, "doc_type": doc_type}


def detect_section(text: str) -> str:
    """第二层：按关键词表判断 chunk 属于哪个章节，未命中返回“其他”。"""
    for section, keywords in SECTION_KEYWORDS.items():
        if any(kw in text for kw in keywords):
            return section
    return "其他"


def fill_missing_by_llm(text: str, metadata: dict, llm: Callable[[str], str]) -> dict:
    """第三层：仅对缺失字段调用 LLM 兜底。

    ``llm`` 是 ``prompt -> str`` 的可调用对象（便于注入假实现做测试）。
    解析失败或调用异常时静默保留原值——索引流程不能因为一次 LLM 抖动而失败。
    """
    missing = [f for f in _LLM_FIELDS if not metadata.get(f)]
    if not missing:
        return metadata

    prompt = (
        "从下文中提取这些字段："
        + "、".join(missing)
        + "。只返回 JSON 对象，键名用英文（company/year/doc_type），不要解释。\n\n"
        + f"正文：\n{text[:800]}"
    )

    try:
        raw = llm(prompt)
        payload = json.loads(_FENCE_RE.sub("", raw or "").strip())
    except Exception:
        return metadata

    if not isinstance(payload, dict):
        return metadata

    for field in missing:
        value = payload.get(field)
        if value:
            metadata[field] = str(value)
    return metadata


def extract_metadata(
    pdf_path: str, text: str, llm: Callable[[str], str] | None = None
) -> dict:
    """三层组合入口，返回给 chunk 用的元数据字典。"""
    meta = parse_filename(pdf_path)
    meta["section"] = detect_section(text)
    meta["source"] = str(pdf_path)

    if llm is not None:
        meta = fill_missing_by_llm(text, meta, llm)

    return meta
