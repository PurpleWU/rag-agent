"""runtime 对缺失/损坏 BM25 sidecar 的回退测试。"""

from __future__ import annotations

import json

import numpy as np

from rag_agent import vectors as v
from rag_agent.embedder import HashEmbedder
from rag_agent.runtime import build_runtime


def _release(tmp_path):
    rel = tmp_path / "releases" / "v1"
    rel.mkdir(parents=True)
    rows = [
        {"text": "三花智控2025年研发费用13.74亿元", "start": 0,
         "metadata": {"company": "三花智控", "year": "2025", "doc_type": "annual_report",
                      "source": "a.txt"}},
    ]
    (rel / "index.jsonl").write_text(json.dumps(rows[0], ensure_ascii=False) + "\n", encoding="utf-8")
    emb = HashEmbedder(dim=8)
    v.save_vectors(rel / "vectors.npz", [v.text_key(rows[0]["text"])],
                   np.asarray([emb.embed(rows[0]["text"])], dtype=np.float32))
    (rel / "manifest.json").write_text(json.dumps({"version": "v1"}), encoding="utf-8")
    return rel


def test_runtime_rebuilds_bm25_when_sidecar_missing_or_corrupt(tmp_path):
    rel = _release(tmp_path)
    rt = build_runtime(rel, data_dir=tmp_path, offline=True, dim=8)
    assert rt.info()["bm25_ready"] is True
    # 损坏 sidecar：不阻断启动，内存重建
    (rel / "bm25.json.gz").write_bytes(b"not-gzip")
    rt2 = build_runtime(rel, data_dir=tmp_path, offline=True, dim=8)
    assert rt2.info()["bm25_ready"] is True

    # 显式关闭混合：只用向量且不加载 BM25
    rt3 = build_runtime(rel, data_dir=tmp_path, offline=True, dim=8, use_hybrid=False)
    assert rt3.info()["hybrid"] is False and rt3.info()["bm25_ready"] is False
