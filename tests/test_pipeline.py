"""Pipeline 编排（spec 3.7）集成测试。

全链路：FAQ 直出 → 缓存 → 检索 → 生成，LLM 用 fake 统计调用次数。
"""

import pytest

from rag_agent.embedder import HashEmbedder
from rag_agent.faq import FAQChecker
from rag_agent.pipeline import Pipeline, contexts_payload
from rag_agent.splitter import Chunk
from rag_agent.vectordb import VectorStore


class FakeGenerator:
    def __init__(self, answer="mock 回答 [1]"):
        self.answer = answer
        self.calls = 0

    def __call__(self, query, contexts):
        self.calls += 1
        return self.answer


@pytest.fixture
def pipe(tmp_path):
    store = VectorStore(embed_fn=HashEmbedder(dim=64).embed)
    store.add([
        Chunk(text="贵州茅台2024年营业收入1741亿元", start=0,
              metadata={"company": "贵州茅台", "year": "2024", "doc_type": "annual_report", "source": "贵州茅台_2024年报.pdf"}),
        Chunk(text="宁德时代2023年营收4009亿元", start=0,
              metadata={"company": "宁德时代", "year": "2023", "doc_type": "annual_report", "source": "宁德时代_2023年报.pdf"}),
    ])
    faq_path = tmp_path / "faq.jsonl"
    faq_path.write_text("", encoding="utf-8")
    faq = FAQChecker(faq_path, embed_fn=lambda a, b: 1.0 if a == b else 0.0, threshold=0.9)
    faq.add(question="茅台营收", answer="1741亿元", sources=[{"file": "贵州茅台_2024年报.pdf", "page": 1}])
    gen = FakeGenerator()
    return Pipeline(store=store, faq=faq, generate_fn=gen), gen, faq


def test_faq_hit_skips_llm(pipe):
    p, gen, _ = pipe
    res = p.ask("茅台营收")
    assert res.source == "faq"
    assert res.answer == "1741亿元"
    assert gen.calls == 0
    assert res.sources


def test_normal_query_uses_retrieval_and_llm(pipe):
    p, gen, _ = pipe
    res = p.ask("宁德时代2023年营收")
    assert res.source == "rag"
    assert gen.calls == 1
    assert len(res.contexts) >= 1


def test_cache_hit_skips_second_llm_call(pipe):
    p, gen, _ = pipe
    p.ask("宁德时代2023年营收")
    res = p.ask("宁德时代2023年营收")
    assert gen.calls == 1
    assert res.source == "cache"


def test_metadata_filter_applied(pipe):
    p, _, _ = pipe
    res = p.ask("营收是多少", filter={"company": "宁德时代"})
    assert all(c.metadata["company"] == "宁德时代" for c in res.contexts)


def test_answer_always_carries_sources(pipe):
    p, _, _ = pipe
    for q in ["茅台营收", "宁德时代2023年营收"]:
        assert p.ask(q).sources, q


def test_no_context_still_answers_but_flags_low_confidence(tmp_path):
    store = VectorStore(embed_fn=HashEmbedder(dim=16).embed)
    faq_path = tmp_path / "faq.jsonl"
    faq_path.write_text("", encoding="utf-8")
    p = Pipeline(
        store=store,
        faq=FAQChecker(faq_path, embed_fn=lambda a, b: 0.0),
        generate_fn=FakeGenerator("资料不足"),
    )
    res = p.ask("库里没有的问题", filter={"company": "不存在"})
    assert res.sources == []
    assert res.confidence == "low"


def test_stats_track_sources(pipe):
    p, _, _ = pipe
    p.ask("茅台营收")
    p.ask("宁德时代2023年营收")
    p.ask("宁德时代2023年营收")
    stats = p.stats()
    assert stats["faq"] == 1
    assert stats["rag"] == 1
    assert stats["cache"] == 1


def test_contexts_payload_aligns_with_citation_index():
    """[n] 引用定位：contexts 编号从 1 起、与 answer 的 [n] 对齐，且带原文 text。"""
    chunks = [
        Chunk(text="贵州茅台2024年营业收入1741亿元", start=0,
              metadata={"source": "贵州茅台_2024年报.pdf", "section": "财务摘要"}),
        Chunk(text="宁德时代2023年营收4009亿元", start=0,
              metadata={"source": "宁德时代_2023年报.pdf"}),
    ]
    out = contexts_payload(chunks)
    assert len(out) == 2
    assert [c["n"] for c in out] == [1, 2]
    assert out[0]["file"] == "贵州茅台_2024年报.pdf"
    assert out[0]["section"] == "财务摘要"
    assert "1741亿元" in out[0]["text"]
    assert out[1]["section"] == ""
