"""回答校验器单测：引用编号、数字溯源、投资建议过滤与 Pipeline 低置信联动。"""

from __future__ import annotations

from rag_agent.faq import FAQChecker
from rag_agent.pipeline import Pipeline
from rag_agent.splitter import Chunk
from rag_agent.verifier import strip_advice, verify_answer
from rag_agent.embedder import HashEmbedder
from rag_agent.vectordb import VectorStore


def _ctx(*texts):
    return [Chunk(text=t, start=0, metadata={"source": f"f{i}.txt"})
            for i, t in enumerate(texts, 1)]


def test_valid_citation_and_grounded_numbers_pass():
    v = verify_answer("研发费用为13.74亿元 [1]。", _ctx("三花智控研发费用：13.74亿元"))
    assert v["ok"] is True
    assert v["invalid_citations"] == []
    assert v["numeric_grounding"] == 1.0
    assert v["citations"] == [1]


def test_out_of_range_citation_is_invalid():
    v = verify_answer("收入1708亿元 [3]。", _ctx("营业收入1708亿元"))
    assert v["ok"] is False
    assert v["invalid_citations"] == [3]
    assert "invalid_citations" in v["issues"]


def test_hallucinated_number_downgrades_confidence():
    v = verify_answer("净利润为 999.99 亿元 [1]。", _ctx("净利润：10.22亿元"))
    assert v["ok"] is False
    assert v["numeric_grounding"] == 0.0
    assert "low_numeric_grounding" in v["issues"]


def test_thousands_separator_normalized():
    v = verify_answer("营业收入 1741.44 亿元 [1]。", _ctx("营业收入：1,741.44亿元"))
    assert v["ok"] is True and v["numeric_grounding"] == 1.0


def test_investment_advice_is_stripped():
    cleaned, hits = strip_advice("营业收入增长10%。建议买入，目标价50元。")
    assert "建议买入" not in cleaned and "目标价" not in cleaned
    assert "营业收入增长10%" in cleaned
    assert "买卖建议" in hits and "目标价" in hits
    v = verify_answer("建议买入该股票。", _ctx("营业收入10亿元"))
    assert v["ok"] is False and "investment_advice" in v["issues"]


def test_pipeline_marks_verification_and_filters_advice(tmp_path):
    store = VectorStore(embed_fn=HashEmbedder(dim=32).embed)
    store.add([Chunk(text="三花智控研发费用13.74亿元", start=0,
                     metadata={"company": "三花智控", "source": "a.txt"})])
    faq_path = tmp_path / "faq.jsonl"
    faq_path.write_text("", encoding="utf-8")
    badge = {}

    def gen(q, c):
        return f"研发费用13.74亿元 [1]。建议买入，目标价20元。"

    p = Pipeline(store=store, faq=FAQChecker(faq_path, embed_fn=lambda a, b: 0), generate_fn=gen)
    ans = p.ask("三花智控研发费用", filter={"company": "三花智控"})
    badge = ans.extra["verification"]
    assert ans.confidence == "low"
    assert "建议买入" not in ans.answer and "目标价" not in ans.answer
    assert "买卖建议" in badge.get("advice_filtered", [])
    # 缓存命中保留校验信息与低置信
    again = p.ask("三花智控研发费用", filter={"company": "三花智控"})
    assert again.source == "cache" and again.confidence == "low"
    assert again.extra.get("verification", {}).get("ok") is False
