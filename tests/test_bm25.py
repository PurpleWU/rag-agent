"""BM25 稀疏索引单测：分词、排序、过滤、sidecar 读写与校验。"""

from __future__ import annotations

import gzip
import json

import pytest

from rag_agent.bm25 import BM25Index, build_sidecar, tokenize, validate_sidecar


def test_tokenize_keeps_cjk_bigrams_and_numbers():
    toks = tokenize("三花智控2025年研发费用13.74亿元，毛利率30.54%")
    assert "三花" in toks and "智控" in toks
    assert "2025" in toks
    assert "研发" in toks and "费用" in toks
    assert "13.74" in toks and "30.54%" in toks
    # 疑问词 bigram 被过滤，不影响召回精度
    assert "多少" not in tokenize("研发费用是多少")


def test_search_ranks_exact_keyword_match_first():
    idx = BM25Index.from_texts([
        "贵州茅台2024年营业收入1741亿元",
        "宁德时代2023年营收4009亿元",
        "贵州茅台风险提示：行业竞争加剧",
    ])
    hits = idx.search("宁德时代营收", top_k=3)
    assert hits and hits[0][0] == 1
    assert hits[0][1] > 0
    # 同分/降序规则：分数单调不增
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)


def test_search_respects_allowed_filter_set():
    idx = BM25Index.from_texts(["A公司营业收入10亿元", "B公司营业收入20亿元"])
    hits = idx.search("营业收入", top_k=5, allowed={0})
    assert [i for i, _ in hits] == [0]
    assert idx.search("营业收入", top_k=5, allowed=set()) == []


def test_save_load_roundtrip(tmp_path):
    idx = BM25Index.from_texts(["三花智控研发费用13.74亿元", "贵州茅台营业收入1708亿元"])
    path = tmp_path / "bm25.json.gz"
    idx.save(path)
    loaded = BM25Index.load(path)
    assert loaded.info()["n_docs"] == 2
    assert loaded.info()["terms"] == idx.info()["terms"]
    assert loaded.search("研发费用", top_k=2) == idx.search("研发费用", top_k=2)


def test_load_rejects_bad_version_and_tokenizer(tmp_path):
    path = tmp_path / "bad.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump({"version": 99, "tokenizer": "cjk_bigram_v1"}, fh)
    with pytest.raises(ValueError, match="版本"):
        BM25Index.load(path)

    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump({"version": 1, "tokenizer": "other"}, fh)
    with pytest.raises(ValueError, match="tokenizer"):
        BM25Index.load(path)


def test_build_and_validate_sidecar(tmp_path):
    index = tmp_path / "index.jsonl"
    index.write_text(
        json.dumps({"text": "三花智控研发费用13.74亿元", "metadata": {}}, ensure_ascii=False) + "\n"
        + json.dumps({"text": "贵州茅台营业收入1708亿元", "metadata": {}}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    sidecar = tmp_path / "bm25.json.gz"
    info = build_sidecar(index, sidecar)
    assert info["n_docs"] == 2 and sidecar.exists()
    assert validate_sidecar(index, sidecar)["ok"] is True
    with index.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"text": "新增文档", "metadata": {}}, ensure_ascii=False) + "\n")
    assert validate_sidecar(index, sidecar)["ok"] is False
