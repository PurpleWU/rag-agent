"""实体图谱解析、强词项重排、map-reduce 编排单测（不访问网络）。"""

from __future__ import annotations

import numpy as np
import pytest

from rag_agent.bm25 import BM25Index
from rag_agent.faq import FAQChecker
from rag_agent.graph import EntityGraph
from rag_agent.mapreduce import map_reduce_answer
from rag_agent.pipeline import Pipeline
from rag_agent.rerank import rerank, strong_tokens
from rag_agent.splitter import Chunk
from rag_agent.vectordb import VectorStore


def test_entity_graph_resolves_code_and_single_company():
    rows = [
        {"text": "# 宁波银行（sz002142）2025年三季报\n证券代码：sz002142\n营业收入：100亿元",
         "metadata": {"company": "宁波银行", "year": "2025", "doc_type": "quarterly_report",
                      "source": "宁波银行_2025三季报.txt"}},
        {"text": "# 三六零（sh601360）2025年三季报\n营业收入：50亿元",
         "metadata": {"company": "三六零", "year": "2025", "doc_type": "quarterly_report",
                      "source": "三六零_2025三季报.txt"}},
    ]
    g = EntityGraph.from_rows(rows)
    assert g.info()["companies"] == 2 and g.info()["codes"] == 2
    eff, info = g.resolve_query("sz002142 2025年三季报营业收入", {"year": "2025"})
    assert eff["company"] == "宁波银行" and eff["year"] == "2025"
    assert info["company_from"] == "code"
    # 显式 filter 优先
    eff2, _ = g.resolve_query("sz002142", {"company": "三六零"})
    assert eff2["company"] == "三六零"
    # 单一公司名自动补过滤；多公司对比不收窄
    eff3, info3 = g.resolve_query("宁波银行2025年营业收入", None)
    assert eff3 == {"company": "宁波银行"} and info3["company_from"] == "name"
    eff4, info4 = g.resolve_query("宁波银行和三六零对比", None)
    assert eff4 is None and len(info4["companies_mentioned"]) == 2


def test_rerank_boosts_code_match():
    chunks = [
        Chunk(text="三六零_2025三季报 营业收入 50亿", start=0, metadata={"source": "三六零.txt"}),
        Chunk(text="宁波银行 证券代码 sz002142 营业收入 100亿", start=0, metadata={"source": "宁波银行.txt"}),
    ]
    results = [(chunks[0], 0.033), (chunks[1], 0.016)]
    assert strong_tokens("sz002142 2025年") == ["sz002142", "2025"]
    out = rerank("sz002142 2025年营业收入", results, top_k=2)
    assert out[0][0].metadata["source"] == "宁波银行.txt"


def test_pipeline_graph_and_rerank_promote_code_result(tmp_path):
    chunks = [
        Chunk(text="三六零（sh601360）2025年三季报营业收入50亿元", start=0,
              metadata={"company": "三六零", "year": "2025", "doc_type": "quarterly_report", "source": "三六零.txt"}),
        Chunk(text="宁波银行（sz002142）2025年三季报营业收入100亿元", start=0,
              metadata={"company": "宁波银行", "year": "2025", "doc_type": "quarterly_report", "source": "宁波银行.txt"}),
    ]
    graph = EntityGraph.from_rows([
        {"text": c.text, "metadata": c.metadata} for c in chunks
    ])
    store = VectorStore(embed_fn=lambda q: [1.0, 0.0])
    store.add_with_vectors(chunks, np.asarray([[1.0, 0.0], [0.5, 0.5]], dtype=np.float32))
    faq = tmp_path / "faq.jsonl"
    faq.write_text("", encoding="utf-8")
    pipe = Pipeline(
        store=store, faq=FAQChecker(faq, embed_fn=lambda a, b: 0), generate_fn=lambda q, c: "ok [1]",
        bm25=BM25Index.from_texts([c.text for c in chunks]), graph=graph, use_rerank=True,
    )
    results, info = pipe.retrieve_detail("sz002142 2025年三季报营业收入", top_k=1)
    assert results and results[0][0].metadata["company"] == "宁波银行"
    assert info["entity"]["company_from"] == "code"


def test_map_reduce_groups_extract_then_reduce():
    calls = []

    def fake_llm(system, user):
        calls.append((system, user))
        if "抽取" in system:
            if "13.74" in user:
                return "[1] 研发费用 13.74亿元"
            if "1708" in user:
                return "[2] 营业收入 1708亿元"
            return "无"
        return "研发费用13.74亿元 [1]，营业收入1708亿元 [2]"

    ctx = [
        Chunk(text="三花智控研发费用13.74亿元", start=0, metadata={"source": "a.txt"}),
        Chunk(text="时间 2025", start=0, metadata={"source": "a.txt"}),
        Chunk(text="贵州茅台营业收入1708亿元", start=0, metadata={"source": "b.txt"}),
        Chunk(text="其他无关内容", start=0, metadata={"source": "c.txt"}),
    ]
    ans = map_reduce_answer("对比研发费用和营业收入", ctx, fake_llm, group_size=2)
    assert "13.74" in ans and "1708" in ans
    assert len(calls) == 3  # 2 个 map 分组（第 2 组无事实被丢弃）+ 1 次 reduce


def test_map_reduce_no_facts_abstains():
    ans = map_reduce_answer("问题", [Chunk(text="无关", start=0, metadata={})],
                            lambda s, u: "无", group_size=2)
    assert "资料不足" in ans
