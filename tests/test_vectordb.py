"""向量库与检索（spec 3.3 / 3.6）单测。

用确定性的假 embedding（字符 hash），保证结果可复现、不依赖网络。
"""

import pytest

from rag_agent.embedder import HashEmbedder
from rag_agent.splitter import Chunk
from rag_agent.vectordb import VectorStore


def chunk(text, **meta):
    return Chunk(text=text, start=0, metadata=meta)


@pytest.fixture
def store():
    emb = HashEmbedder(dim=64)
    s = VectorStore(embed_fn=emb.embed)
    s.add([
        chunk("贵州茅台2024年营业收入1741亿元同比增长15.6%", company="贵州茅台", year="2024", doc_type="annual_report"),
        chunk("贵州茅台的风险提示包括行业竞争加剧和渠道库存压力", company="贵州茅台", year="2024", doc_type="annual_report", section="风险提示"),
        chunk("宁德时代2023年营收4009亿元", company="宁德时代", year="2023", doc_type="annual_report"),
        chunk("白酒行业整体增速放缓", company="行业", year="2024", doc_type="news"),
    ])
    return s


def test_search_returns_top_k(store):
    results = store.search("营业收入", top_k=2)
    assert len(results) == 2
    assert all(isinstance(r, tuple) and len(r) == 2 for r in results)


def test_search_scores_descending(store):
    scores = [sc for _, sc in store.search("白酒 茅台", top_k=4)]
    assert scores == sorted(scores, reverse=True)


def test_filter_by_company(store):
    results = store.search("营收", top_k=10, filter={"company": "宁德时代"})
    assert len(results) == 1
    assert results[0][0].metadata["company"] == "宁德时代"


def test_filter_by_multiple_fields(store):
    results = store.search("风险", top_k=10, filter={"company": "贵州茅台", "section": "风险提示"})
    assert len(results) == 1


def test_filter_with_list_value_is_or(store):
    results = store.search("营收", top_k=10, filter={"company": ["贵州茅台", "宁德时代"]})
    assert len(results) == 3


def test_empty_filter_matches_all(store):
    assert len(store.search("营收", top_k=10)) == 4


def test_filter_no_match_returns_empty(store):
    assert store.search("营收", top_k=10, filter={"company": "不存在"}) == []


def test_size_and_metadata(store):
    assert store.size == 4
    assert store.metadata_values("company") == {"贵州茅台", "宁德时代", "行业"}


def test_search_empty_store():
    s = VectorStore(embed_fn=HashEmbedder(dim=8).embed)
    assert s.search("任意", top_k=3) == []


def test_add_keeps_metadata_copy(store):
    """改动原 chunk 的 metadata 不应影响库里已存的。"""
    c = chunk("独立测试内容", company="A")
    s = VectorStore(embed_fn=HashEmbedder(dim=16).embed)
    s.add([c])
    c.metadata["company"] = "B"
    assert s.search("独立测试内容", top_k=1)[0][0].metadata["company"] == "A"
