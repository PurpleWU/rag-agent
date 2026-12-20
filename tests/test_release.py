"""版本目录发布（release.py）单测：原子切 current、坏版本拒绝发布。"""

from __future__ import annotations

import json

import numpy as np
import pytest

from rag_agent import release as relmod
from rag_agent import vectors as v


def _base(tmp_path):
    index = tmp_path / "index.jsonl"
    index.write_text(json.dumps({"text": "A", "metadata": {}}, ensure_ascii=False) + "\n", encoding="utf-8")
    v.save_vectors(tmp_path / "vectors.npz", [v.text_key("A")], np.array([[1.0, 0.0]], dtype=np.float32))
    (tmp_path / "_manifest.json").write_text(json.dumps({"total_docs": 1, "companies": 1}), encoding="utf-8")
    (tmp_path / "faq.jsonl").write_text('{"id":"q1","question":"A","answer":"a"}\n', encoding="utf-8")
    return tmp_path


def test_publish_creates_release_and_switches_current(tmp_path):
    base = _base(tmp_path)
    m = relmod.publish_release(base, version="v1")
    assert m["version"] == "v1" and m["chunks"] == 1 and m["total_docs"] == 1
    cur = base / "current"
    assert cur.is_symlink()
    assert cur.resolve() == (base / "releases" / "v1").resolve()
    release_manifest = json.loads((base / "releases" / "v1" / "manifest.json").read_text(encoding="utf-8"))
    assert release_manifest["version"] == "v1"
    assert (base / "releases" / "v1" / "faq.jsonl").exists()
    # BM25 sidecar 随 release 生成并写入 manifest
    assert (base / "releases" / "v1" / "bm25.json.gz").exists()
    assert release_manifest["bm25"]["docs"] == 1
    assert m["bm25"]["tokenizer"] == "cjk_bigram_v1"
    assert (base / "releases" / "v1" / "graph.json.gz").exists()
    assert release_manifest["graph"]["companies"] == 0  # 测试行没有 company 元数据


def test_publish_rejects_missing_vectors_and_keeps_old_current(tmp_path):
    base = _base(tmp_path)
    relmod.publish_release(base, version="v1")
    # 弄坏新版本的 vectors 再发布
    v.save_vectors(base / "vectors.npz", [v.text_key("OTHER")], np.array([[1.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="缺少"):
        relmod.publish_release(base, version="v2")
    assert not (base / "releases" / "v2").exists()
    assert (base / "current").resolve() == (base / "releases" / "v1").resolve()


def test_publish_rejects_duplicate_version(tmp_path):
    base = _base(tmp_path)
    relmod.publish_release(base, version="v1")
    with pytest.raises(FileExistsError):
        relmod.publish_release(base, version="v1")
