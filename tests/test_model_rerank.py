"""模型重排（DashScope gte-rerank，fail-open）单测：HTTP 契约、降级与 Pipeline 集成。"""

from __future__ import annotations

import numpy as np
import pytest

from rag_agent.bm25 import BM25Index
from rag_agent.faq import FAQChecker
from rag_agent.pipeline import Pipeline
from rag_agent.rerank import DashScopeReranker
from rag_agent.splitter import Chunk
from rag_agent.vectordb import VectorStore


def _chunks():
    return [
        Chunk(text="贵州茅台营业收入1708亿元", start=0, metadata={"source": "a.txt"}),
        Chunk(text="宁德时代营收4009亿元", start=0, metadata={"source": "b.txt"}),
        Chunk(text="三花智控研发费用13.74亿元", start=0, metadata={"source": "c.txt"}),
    ]


def _pipe(tmp_path, reranker):
    chunks = _chunks()
    store = VectorStore(embed_fn=lambda q: [1.0, 0.0])
    store.add_with_vectors(chunks, np.asarray([[1.0, 0.0], [0.8, 0.2], [0.5, 0.5]], dtype=np.float32))
    faq = tmp_path / "faq.jsonl"
    faq.write_text("", encoding="utf-8")
    return Pipeline(
        store=store, faq=FAQChecker(faq, embed_fn=lambda a, b: 0),
        generate_fn=lambda q, c: "ok [1]", top_k=2,
        bm25=BM25Index.from_texts([c.text for c in chunks]),
        model_reranker=reranker,
    )


def test_dashscope_reranker_maps_scores_and_sorts():
    captured = {}

    def transport(url, body, headers, timeout):
        captured.update({"url": url, "body": body, "headers": headers, "timeout": timeout})
        return {"output": {"results": [
            {"index": 2, "relevance_score": 0.95},
            {"index": 0, "relevance_score": 0.20},
            {"index": 1, "relevance_score": 0.40},
        ]}}

    rr = DashScopeReranker(api_key="k", base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                           timeout=5, transport=transport)
    results = [(c, 1.0 - i * 0.1) for i, c in enumerate(_chunks())]
    out = rr.rerank("三花研发费用", results)
    assert [c.metadata["source"] for c, _ in out] == ["c.txt", "b.txt", "a.txt"]
    assert out[0][1] == pytest.approx(0.95)
    assert "text-rerank/text-rerank" in captured["url"]
    assert captured["headers"]["Authorization"] == "Bearer k"
    assert captured["body"]["model"] == "gte-rerank"
    assert captured["body"]["input"]["query"] == "三花研发费用"
    assert len(captured["body"]["input"]["documents"]) == 3


def test_dashscope_reranker_fail_open_on_error_or_empty():
    calls = {"n": 0}

    def boom(*_a, **_k):
        calls["n"] += 1
        raise OSError("network down")

    rr = DashScopeReranker(api_key="k", transport=boom)
    results = [(c, 0.1) for c in _chunks()]
    assert rr.rerank("q", results) is None
    # 失败后进入冷却期：第二次直接返回 None，不再白跑外部调用
    assert rr.rerank("q", results) is None
    assert calls["n"] == 1
    assert DashScopeReranker(api_key="k", transport=lambda *a: {"output": {}}).rerank("q", results) is None
    assert DashScopeReranker(api_key="k", transport=boom).rerank("q", []) == []


def test_from_env_switch_and_key_requirement(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    # 默认不启用，需显式配置 RAG_RERANK_MODEL
    monkeypatch.delenv("RAG_RERANK_MODEL", raising=False)
    assert DashScopeReranker.from_env() is None

    monkeypatch.setenv("RAG_RERANK_MODEL", "gte-rerank")
    rr = DashScopeReranker.from_env()
    assert rr is not None and rr.model == "gte-rerank"
    assert rr.endpoint.startswith("https://dashscope.aliyuncs.com/")

    monkeypatch.setenv("RAG_RERANK_BASE_URL", "https://example.com")
    assert DashScopeReranker(api_key="k").endpoint.startswith("https://example.com/api/v1/services/rerank")
    monkeypatch.delenv("RAG_RERANK_BASE_URL", raising=False)

    monkeypatch.setenv("RAG_RERANK_MODEL", "off")
    assert DashScopeReranker.from_env() is None

    monkeypatch.setenv("RAG_RERANK_MODEL", "gte-rerank")
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    assert DashScopeReranker.from_env() is None


def test_pipeline_uses_model_reranker_and_records_info(tmp_path):
    class PromoteLast:
        def rerank(self, query, results):
            # 把最后一条候选（三花）提到最前
            idx = next(i for i, (c, _) in enumerate(results) if "三花" in c.text)
            order = [idx] + [i for i in range(len(results)) if i != idx]
            return [(results[i][0], 1.0 - n * 0.1) for n, i in enumerate(order)]

    pipe = _pipe(tmp_path, PromoteLast())
    results, info = pipe.retrieve_detail("三花智控研发费用", top_k=1)
    assert results[0][0].metadata["source"] == "c.txt"
    assert info["model_rerank"] is True


def test_pipeline_falls_back_when_model_reranker_fails(tmp_path):
    class Failing:
        def rerank(self, query, results):
            return None

    pipe = _pipe(tmp_path, Failing())
    results, info = pipe.retrieve_detail("三花智控研发费用", top_k=1)
    assert info["model_rerank"] is False
    # 失败后保留确定性排序结果，仍有结果可返回
    assert results and results[0][0].metadata["source"] in ("a.txt", "b.txt", "c.txt")
