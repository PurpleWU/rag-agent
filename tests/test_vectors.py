"""紧凑向量缓存（vectors.py）单测：npz 读写、校验缺失、按索引对齐。"""

from __future__ import annotations

import json

import numpy as np
import pytest

from rag_agent import vectors as v


def _write_index(path, texts):
    with path.open("w", encoding="utf-8") as fh:
        for i, t in enumerate(texts):
            fh.write(json.dumps({"text": t, "start": 0, "metadata": {"company": "A"}}, ensure_ascii=False) + "\n")


def test_save_load_and_validate(tmp_path):
    index = tmp_path / "index.jsonl"
    _write_index(index, ["营收一", "营收二"])
    keys = [v.text_key("营收一"), v.text_key("营收二")]
    mat = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    npz = tmp_path / "vectors.npz"
    v.save_vectors(npz, keys, mat)

    vm = v.load_vectors(npz)
    assert set(vm) == set(keys)
    assert np.allclose(vm[keys[0]], [1.0, 0.0])

    info = v.validate_vectors(index, npz)
    assert info["ok"] is True
    assert info["missing"] == []
    assert info["dims"] == [2]


def test_matrix_for_index_aligns_rows_and_duplicates(tmp_path):
    index = tmp_path / "index.jsonl"
    _write_index(index, ["A", "B", "A"])
    keys = [v.text_key("A"), v.text_key("B")]
    npz = tmp_path / "vectors.npz"
    v.save_vectors(npz, keys, np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))

    matrix, rows, dim = v.matrix_for_index(index, npz)
    assert dim == 2
    assert len(rows) == 3
    assert matrix.shape == (3, 2)
    assert np.allclose(matrix[0], [1, 2])
    assert np.allclose(matrix[1], [3, 4])
    assert np.allclose(matrix[2], [1, 2])


def test_validate_reports_missing_vectors(tmp_path):
    index = tmp_path / "index.jsonl"
    _write_index(index, ["A", "B"])
    npz = tmp_path / "vectors.npz"
    v.save_vectors(npz, [v.text_key("A")], np.array([[1.0, 2.0]], dtype=np.float32))
    info = v.validate_vectors(index, npz)
    assert info["ok"] is False
    assert info["missing"] == [v.text_key("B")]
    with pytest.raises(ValueError, match="缺少"):
        v.matrix_for_index(index, npz)


def test_build_from_json_cache(tmp_path):
    index = tmp_path / "index.jsonl"
    _write_index(index, ["A", "B"])
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({v.text_key("A"): [1, 0], v.text_key("B"): [0, 1], "old": [9, 9]}), encoding="utf-8")
    out = tmp_path / "vectors.npz"
    info = v.build_from_cache(cache, index, out)
    assert info["unique_chunks"] == 2 and info["dim"] == 2
    vm = v.load_vectors(out)
    # 旧缓存里不在当前索引的 key 不写进新向量文件
    assert "old" not in vm
