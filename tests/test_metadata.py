"""元数据提取（spec 3.5 / 第五章）单测。

覆盖三层：文件名规则、章节关键词表、LLM 兜底。
LLM 一律用 fake，不打真实 API。
"""

import pytest

from rag_agent.metadata import (
    detect_section,
    extract_metadata,
    fill_missing_by_llm,
    parse_filename,
)


class FakeLLM:
    """记录调用次数并返回固定 JSON 的假 LLM。"""

    def __init__(self, payload: str = '{"company": "宁德时代", "year": "2023"}'):
        self.payload = payload
        self.calls: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.calls.append(prompt)
        return self.payload


# ---------- 第一层：文件名规则 ----------

@pytest.mark.parametrize(
    "filename, expected",
    [
        ("贵州茅台_2024年报.pdf", {"company": "贵州茅台", "year": "2024", "doc_type": "annual_report"}),
        ("宁德时代_2023研报.pdf", {"company": "宁德时代", "year": "2023", "doc_type": "research_report"}),
        ("五粮液2022季报.pdf", {"company": "五粮液", "year": "2022", "doc_type": "quarterly_report"}),
        ("某券商_2024中报.pdf", {"company": "某券商", "year": "2024", "doc_type": "interim_report"}),
        ("三花智控_2026工作台摘要.txt", {"company": "三花智控", "year": "2026", "doc_type": "workspace_summary"}),
        ("行业新闻_2025.txt", {"company": "行业新闻", "year": "2025", "doc_type": "news"}),
    ],
)
def test_parse_filename_happy_path(filename, expected):
    assert parse_filename(filename) == expected


def test_parse_filename_missing_year_and_type():
    result = parse_filename("随便一个文件.pdf")
    assert result["company"] == "随便一个文件"
    assert result["year"] is None
    assert result["doc_type"] == "unknown"


def test_parse_filename_year_must_be_20xx():
    """1999 这种不应被当成年份。"""
    assert parse_filename("老文件1999版.pdf")["year"] is None


def test_parse_filename_accepts_path():
    """传完整路径也要能提取。"""
    assert parse_filename("/tmp/foo/贵州茅台_2024年报.pdf")["company"] == "贵州茅台"


# ---------- 第二层：章节识别 ----------

@pytest.mark.parametrize(
    "text, expected",
    [
        ("本报告期内营业收入为 1741 亿元", "财务数据"),
        ("公司面临的主要风险包括行业竞争加剧", "风险提示"),
        ("主营业务方面，白酒业务继续保持增长", "业务分析"),
        ("管理层讨论与分析部分说明如下", "管理层讨论"),
        ("这是一段无关内容", "其他"),
    ],
)
def test_detect_section(text, expected):
    assert detect_section(text) == expected


def test_detect_section_first_match_wins():
    """财务数据和风险提示同时出现时，按关键词表顺序返回第一个。"""
    assert detect_section("营业收入下降，存在风险") == "财务数据"


# ---------- 第三层：LLM 兜底 ----------

def test_fill_missing_skipped_when_complete():
    llm = FakeLLM()
    meta = {"company": "A", "year": "2024", "doc_type": "annual_report"}
    assert fill_missing_by_llm("正文", meta, llm) == meta
    assert llm.calls == [], "字段齐了就不该调 LLM"


def test_fill_missing_calls_llm_when_incomplete():
    llm = FakeLLM()
    meta = {"company": None, "year": None, "doc_type": "unknown"}
    filled = fill_missing_by_llm("正文", meta, llm)
    assert len(llm.calls) == 1
    assert filled["company"] == "宁德时代"
    assert filled["year"] == "2023"
    # 规则层已确定的字段不被覆盖
    assert filled["doc_type"] == "unknown"


def test_fill_missing_survives_bad_json():
    """LLM 返回非 JSON 时不能炸，保留原值。"""
    llm = FakeLLM(payload="抱歉我不确定")
    meta = {"company": None, "year": "2024", "doc_type": "annual_report"}
    assert fill_missing_by_llm("正文", meta, llm)["company"] is None


def test_fill_missing_survives_llm_exception():
    def boom(prompt):
        raise RuntimeError("api down")

    meta = {"company": None, "year": "2024", "doc_type": "annual_report"}
    assert fill_missing_by_llm("正文", meta, boom)["company"] is None


def test_fill_missing_strips_json_code_fence():
    """LLM 常把 JSON 包在 ```json 里，要能解析。"""
    llm = FakeLLM(payload='```json\n{"company": "比亚迪"}\n```')
    meta = {"company": None, "year": "2024", "doc_type": "annual_report"}
    assert fill_missing_by_llm("正文", meta, llm)["company"] == "比亚迪"


# ---------- 组合入口 ----------

def test_extract_metadata_no_llm_needed():
    llm = FakeLLM()
    meta = extract_metadata("贵州茅台_2024年报.pdf", "营业收入 1741 亿元", llm=llm)
    assert meta["company"] == "贵州茅台"
    assert meta["year"] == "2024"
    assert meta["doc_type"] == "annual_report"
    assert meta["section"] == "财务数据"
    assert meta["source"] == "贵州茅台_2024年报.pdf"
    assert llm.calls == []


def test_extract_metadata_falls_back_to_llm():
    llm = FakeLLM()
    meta = extract_metadata("无规律命名.pdf", "正文", llm=llm)
    assert meta["company"] == "无规律命名"
    assert len(llm.calls) == 1


def test_extract_metadata_works_without_llm():
    """不传 llm 时纯规则运行，缺失字段留空不报错。"""
    meta = extract_metadata("贵州茅台_2024年报.pdf", "正文")
    assert meta["company"] == "贵州茅台"
    assert "section" in meta
