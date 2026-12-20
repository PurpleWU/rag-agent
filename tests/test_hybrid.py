"""混合召回逻辑单测：RRF 融合、BM25 补召回、阈值拒答、过滤一致性。"""

from __future__ import annotations

import numpy as np
import pytest

from rag_agent.bm25 import BM25Index
from rag_agent.faq import FAQChecker
from rag_agent.pipeline import Pipeline, rrf_fuse
from rag_agent.splitter import Chunk
from rag_agent.vectordb import VectorStore


class FakeGen:
    def __init__(self):
        self.calls = 0

    def __call__(self, query, contexts):
        self.calls += 1
        return "mock [1]"


def _make_pipe(tmp_path, chunks, vectors, *, embed_fn=None, bm25=None, **kw):
    embed_fn = embed_fn or (lambda q: [1.0, 0.0])
    store = VectorStore(embed_fn=embed_fn)
    store.add_with_vectors(chunks, np.asarray(vectors, dtype=np.float32))
    faq_path = tmp_path / "faq.jsonl"
    if not faq_path.exists():
        faq_path.write_text("", encoding="utf-8")
    faq = FAQChecker(faq_path, embed_fn=lambda a, b: 0.0)
    gen = FakeGen()
    pipe = Pipeline(store=store, faq=faq, generate_fn=gen, top_k=2,
                    bm25=bm25, recall_k=5, rrf_k=60, **kw)
    return pipe, gen


def test_rrf_fuse_orders_by_both_ranks():
    dense = [(0, None, 0.9), (1, None, 0.8), (2, None, 0.7)]
    lex = [(2, 5.0), (1, 4.0)]
    fused = rrf_fuse(dense, lex, rrf_k=60)
    # idx2: dense#3 + lex#1 略高于 idx1: dense#2 + lex#2；idx0: 仅 dense#1
    assert [i for i, _ in fused] == [2, 1, 0]
    assert all(score > 0 for _, score in fused)


def test_hybrid_promotes_lexical_exact_match_above_dense(tmp_path):
    chunks = [
        Chunk(text="贵州茅台营业收入1708亿元", start=0,
              metadata={"company": "贵州茅台", "source": "贵州茅台.txt"}),
        Chunk(text="宁德时代净利润400亿元", start=0,
              metadata={"company": "宁德时代", "source": "宁德时代.txt"}),
        Chunk(text="三花智控研发费用13.74亿元", start=0,
              metadata={"company": "三花智控", "source": "三花智控.txt"}),
    ]
    # 向量：chunk0 最相似，chunk1 次之，chunk2 第三；BM25 精确匹配 chunk2 的“研发费用”
    vectors = [[1.0, 0.0], [0.8, 0.2], [0.5, 0.5]]
    bm25 = BM25Index.from_texts([c.text for c in chunks])
    pipe, _ = _make_pipe(tmp_path, chunks, vectors, bm25=bm25)
    results, info = pipe.retrieve_detail("三花智控研发费用", top_k=1)
    assert info["mode"] == "hybrid"
    assert info["dense_candidates"] == 3 and info["lexical_candidates"] >= 1
    assert results[0][0].metadata["source"] == "三花智控.txt"


def test_hybrid_metadata_filter_applies_to_both_branches(tmp_path):
    chunks = [
        Chunk(text="三花智控研发费用13.74亿元", start=0,
              metadata={"company": "三花智控", "source": "a.txt"}),
        Chunk(text="贵州茅台研发费用18亿元", start=0,
              metadata={"company": "贵州茅台", "source": "b.txt"}),
    ]
    bm25 = BM25Index.from_texts([c.text for c in chunks])
    pipe, _ = _make_pipe(tmp_path, chunks, [[1.0, 0.0], [0.5, 0.5]], bm25=bm25)
    results = pipe.retrieve("研发费用", filter={"company": "贵州茅台"}, top_k=5)
    assert results and all(c.metadata["company"] == "贵州茅台" for c, _ in results)
    # filter 不命中时两路都为空
    results, info = pipe.retrieve_detail("研发费用", filter={"company": "不存在"}, top_k=5)
    assert results == [] and info["fused"] == 0


def test_min_score_threshold_abstains_without_llm(tmp_path):
    chunks = [Chunk(text="贵州茅台营业收入1708亿元", start=0,
                    metadata={"company": "贵州茅台", "source": "a.txt"})]
    # 查询向量与文档向量正交 → 余弦 0；BM25 也无词项命中
    pipe, gen = _make_pipe(
        tmp_path, chunks, [[1.0, 0.0]],
        embed_fn=lambda q: [0.0, 1.0],
        bm25=BM25Index.from_texts([c.text for c in chunks]),
        min_score=0.5,
    )
    ans = pipe.ask("完全无关的问题")
    assert ans.source == "rag" and ans.confidence == "low"
    assert ans.contexts == [] and ans.sources == []
    assert gen.calls == 0
    assert ans.extra["retrieval"]["fused"] == 0


def test_dense_mode_still_works_without_bm25(tmp_path):
    chunks = [Chunk(text="贵州茅台营业收入1708亿元", start=0,
                    metadata={"company": "贵州茅台", "source": "a.txt"})]
    pipe, _ = _make_pipe(tmp_path, chunks, [[1.0, 0.0]], bm25=None)
    results, info = pipe.retrieve_detail("营收", top_k=1)
    assert info["mode"] == "dense"
    assert results and results[0][0].metadata["source"] == "a.txt"
