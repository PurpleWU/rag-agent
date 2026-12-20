"""
【为什么存在】封装元数据打标的三层策略，让每个 chunk 在上游就带上"是谁、哪年、什么类型、哪一章"。
  投研检索的瓶颈不是"找不到"，而是"找错了公司或找错了年份"；
  有了标签就能在算相似度之前先过滤，候选集砍掉大半而准确率不降。
  但全量数据的打标若都走 LLM，成本和耗时都不划算，所以规则优先、LLM 只兜底。
【功能】
  - parse_filename(): 第一层，从文件名解析公司 / 年份 / 文档类型（零成本、毫秒级）
  - detect_section(): 第二层，按章节关键词表判断 chunk 属于财务/风险/业务/管理层讨论
  - fill_missing_by_llm(): 第三层，仅对缺失字段调用 LLM，且不覆盖规则层已确定的结论
  - extract_metadata(): 三层组合入口，返回可直接塞进 chunk.metadata 的 dict
【使用方法】
  from rag_agent.metadata import extract_metadata
  meta = extract_metadata("贵州茅台_2024年报.pdf", text)
  # 返回 {"company": "贵州茅台", "year": "2024", "doc_type": "annual_report",
  #       "section": "财务数据", "source": "贵州茅台_2024年报.pdf"}
  # 命名无规律时传 llm 兜底：
  meta = extract_metadata("无规律命名.pdf", text, llm=qwen_call)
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
    "工作台摘要": "workspace_summary",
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
    """
    【功能】从去掉扩展名的文件名里剥出公司名
    【为什么这样写】下划线是显式分隔符，比语义词可靠：
      行业新闻_2025.txt 若按"新闻"关键词剥离，公司名会变成"行业"。
      所以有下划线就取整段，没有下划线才按年份/类型关键词回剥。
    【使用方法】内部调用，无需直接使用
    """
    if "_" in stem:
        return stem.split("_", 1)[0].strip()

    head = _YEAR_RE.sub("", stem)
    for kw in DOC_TYPE_KEYWORDS:
        head = head.replace(kw, "")
    return head.strip(" -_.·")


def parse_filename(filename: str) -> dict:
    """
    【功能】第一层：从文件名提取 company / year / doc_type
    【参数】
      filename: 文件名或完整路径，约定格式 {公司}_{年份}{文档类型}.pdf
                下划线是可选分隔符，五粮液2022季报.pdf 也要能剥出公司名
    【返回】dict，包含 company / year / doc_type（缺失的字段为 None 或 "unknown"）
    【使用方法】
      parse_filename("贵州茅台_2024年报.pdf")
      # → {"company": "贵州茅台", "year": "2024", "doc_type": "annual_report"}
    """
    stem = Path(filename).stem
    company = _strip_suffixes(stem) or None

    m = _YEAR_RE.search(stem)
    year = m.group(1) if m else None  # 只认 20xx，1999 这种不会被误当成年份

    doc_type = "unknown"
    for kw, dt in DOC_TYPE_KEYWORDS.items():
        if kw in stem:
            doc_type = dt
            break

    return {"company": company, "year": year, "doc_type": doc_type}


def detect_section(text: str) -> str:
    """
    【功能】第二层：按关键词表判断这段文本属于哪个章节
    【参数】text: chunk 正文
    【返回】str，财务数据 / 风险提示 / 业务分析 / 管理层讨论 / 其他
    【使用方法】
      detect_section("本报告期内营业收入为 1741 亿元")  # → "财务数据"
    """
    for section, keywords in SECTION_KEYWORDS.items():
        if any(kw in text for kw in keywords):
            return section
    return "其他"


def fill_missing_by_llm(text: str, metadata: dict, llm: Callable[[str], str]) -> dict:
    """
    【功能】第三层：仅对缺失字段调用 LLM 兜底
    【为什么这样写】索引是批量任务，一次 API 抖动不能让整批失败，
      所以异常与脏 JSON 全部静默吞掉，最差退化为"字段留空"。
      同时只补 missing 字段、不覆盖规则层已确定的结论，避免 LLM 把对的值改错。
    【参数】
      text: 正文（只截前 800 字，够判断公司/年份了，省钱）
      metadata: 已打好的元数据（会被原地更新）
      llm: prompt -> str 的可调用对象，注入以便测试时换假实现
    【返回】补充完整后的 metadata
    【使用方法】
      fill_missing_by_llm("正文", {"company": None, "year": "2024"}, my_llm)
    """
    missing = [f for f in _LLM_FIELDS if not metadata.get(f)]
    if not missing:
        return metadata  # 字段齐了就不花钱调 LLM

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
        return metadata  # 调用失败或返回非 JSON：保留原值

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
    """
    【功能】三层组合入口，返回给 chunk 用的元数据字典
    【参数】
      pdf_path: 文件路径（用于解析命名 + 记录 source）
      text: 正文（用于章节识别 + LLM 兜底）
      llm: 可选的 LLM 兜底函数，不传就纯规则运行
    【返回】dict：company / year / doc_type / section / source
    【使用方法】
      meta = extract_metadata("贵州茅台_2024年报.pdf", text)
    """
    meta = parse_filename(pdf_path)
    meta["section"] = detect_section(text)
    meta["source"] = str(pdf_path)

    if llm is not None:
        meta = fill_missing_by_llm(text, meta, llm)

    return meta
