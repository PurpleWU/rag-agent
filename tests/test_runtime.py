"""常驻服务运行时（runtime.py）单测：一次性加载、缺向量 fail-fast、离线可问。"""

from __future__ import annotations

import json

import numpy as np
import pytest

from rag_agent import vectors as v
from rag_agent.embedder import HashEmbedder
from rag_agent.runtime import build_runtime


def _make_release(tmp_path, dim=8):
    rel = tmp_path / "releases" / "v1"
    rel.mkdir(parents=True)
    rows = [
        {"text": "三花智控2025年研发费用13.74亿元", "start": 0,
         "metadata": {"company": "三花智控", "year": "2025", "doc_type": "annual_report",
                      "section": "财务数据", "source": "三花智控_2025年报.txt"}},
        {"text": "贵州茅台2024年营业收入1708.99亿元", "start": 0,
         "metadata": {"company": "贵州茅台", "year": "2024", "doc_type": "annual_report",
                      "section": "财务数据", "source": "贵州茅台_2024年报.txt"}},
    ]
    (rel / "index.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    emb = HashEmbedder(dim=dim)
    keys = [v.text_key(r["text"]) for r in rows]
    mat = np.asarray([emb.embed(r["text"]) for r in rows], dtype=np.float32)
    v.save_vectors(rel / "vectors.npz", keys, mat)
    (rel / "manifest.json").write_text(
        json.dumps({"version": "v1", "chunks": 2, "total_docs": 2}), encoding="utf-8"
    )
    return rel


def test_build_runtime_offline_and_ask(tmp_path):
    rel = _make_release(tmp_path)
    rt = build_runtime(rel, data_dir=tmp_path, offline=True, dim=8, top_k=1)
    info = rt.info()
    assert info["version"] == "v1"
    assert info["chunks"] == 2 and info["docs"] == 2
    assert info["vectors_ready"] is True
    assert info["hybrid"] is True and info["bm25_ready"] is True
    assert info["bm25_docs"] == 2
    assert info["graph_ready"] is True and info["graph_companies"] == 2
    assert info["rerank"] is True

    ans = rt.ask("三花智控研发费用", filter={"company": "三花智控"}, top_k=1)
    assert ans.source == "rag"
    assert ans.sources[0]["file"] == "三花智控_2025年报.txt"
    # 第二问走 Pipeline 内存缓存（不再检索/生成）
    again = rt.ask("三花智控研发费用", filter={"company": "三花智控"}, top_k=1)
    assert again.source == "cache"


def test_build_runtime_missing_vectors_fails_fast(tmp_path):
    rel = _make_release(tmp_path)
    (rel / "vectors.npz").unlink()
    with pytest.raises(FileNotFoundError, match="vectors"):
        build_runtime(rel, data_dir=tmp_path, offline=True, dim=8)


def test_resolve_release_dir_prefers_current_symlink(tmp_path, monkeypatch):
    rel = _make_release(tmp_path)
    (tmp_path / "current").symlink_to("releases/v1")
    monkeypatch.delenv("RAG_RELEASE_DIR", raising=False)
    from rag_agent.runtime import resolve_release_dir

    assert resolve_release_dir(tmp_path) == rel.resolve()
