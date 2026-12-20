"""检索评估指标、基线与脚本入口测试（不访问外部 API）。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rag_agent import vectors as v
from rag_agent.evaluation import (
    compare_baseline,
    evaluate_retrieval,
    load_qa_cases,
)
from rag_agent.splitter import Chunk

ROOT = Path(__file__).resolve().parents[1]


def _chunk(source: str) -> Chunk:
    return Chunk(text="x", start=0, metadata={"source": source})


def _cases():
    return [
        {"id": "p1", "question": "q1", "filter": None, "expect_files": ["a.txt"],
         "must_abstain": False, "segment": {"query_type": "fact"}},
        {"id": "p2", "question": "q2", "filter": None, "expect_files": ["c.txt"],
         "must_abstain": False, "segment": {"query_type": "fact"}},
        {"id": "n1", "question": "q3", "filter": None, "expect_files": [],
         "must_abstain": True, "segment": {"query_type": "negative"}},
        {"id": "n2", "question": "q4", "filter": None, "expect_files": [],
         "must_abstain": True, "segment": {"query_type": "negative"}},
    ]


def test_evaluate_retrieval_metrics_and_slices():
    table = {
        "q1": [_chunk("b.txt"), _chunk("a.txt")],
        "q2": [_chunk("c.txt")],
        "q3": [],
        "q4": [_chunk("z.txt")],
    }
    rep = evaluate_retrieval(lambda q, f, k: table[q], _cases(), ks=(1, 3, 5))
    m = rep["metrics"]
    assert rep["summary"] == {"cases": 4, "positives": 2, "negatives": 2, "ks": [1, 3, 5]}
    assert m["hit@1"] == 0.5 and m["hit@3"] == 1.0
    assert m["mrr@1"] == 0.5 and m["mrr@3"] == 0.75
    assert m["recall@1"] == 0.5 and m["recall@3"] == 1.0
    assert m["negative_fp_rate"] == 0.5
    assert rep["slices"]["query_type"]["fact"]["hit@5"] == 1.0
    assert rep["slices"]["query_type"]["negative"]["negative_fp_rate"] == 0.5
    assert rep["details"][0]["rank"] == 2


def test_load_qa_cases_supports_expect_file_and_rejects_duplicate(tmp_path):
    p = tmp_path / "qa.jsonl"
    p.write_text(
        json.dumps({"id": "1", "question": "Q", "expect_file": "a.txt"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    cases = load_qa_cases(p)
    assert cases[0]["expect_files"] == ["a.txt"]
    assert cases[0]["must_abstain"] is False

    dupe = tmp_path / "dupe.jsonl"
    line = json.dumps({"id": "1", "question": "Q", "expect_files": ["a"]}) + "\n"
    dupe.write_text(line + line, encoding="utf-8")
    with pytest.raises(ValueError, match="id 重复"):
        load_qa_cases(dupe)

    with pytest.raises(ValueError, match="为空"):
        evaluate_retrieval(lambda q, f, k: [], [], ks=(1,))


def test_compare_baseline_floors_and_regression_and_direction():
    report = {"metrics": {"hit@5": 0.80, "mrr@5": 0.78, "negative_fp_rate": 0.20}}
    baseline = {"metrics": {"hit@5": 0.85, "mrr@5": 0.80, "negative_fp_rate": 0.10}}
    cmp_ = compare_baseline(report, baseline, max_regression=0.03)
    assert cmp_["ok"] is False
    failed = " ".join(cmp_["failures"])
    assert "hit@5" in failed and "negative_fp_rate" in failed

    # 提高 mrr 但触发硬阈值
    good = {"metrics": {"hit@5": 0.90, "mrr@5": 0.85, "negative_fp_rate": 0.05}}
    ok = compare_baseline(good, baseline, floors={"hit@5": 0.85, "mrr@5": 0.80,
                                                  "negative_fp_rate": 0.10}, max_regression=0.03)
    assert ok["ok"] is True
    bad_floor = compare_baseline(good, baseline, floors={"hit@5": 0.95}, max_regression=0.03)
    assert bad_floor["ok"] is False and "下限" in bad_floor["failures"][0]


def _tiny_release(tmp_path: Path) -> Path:
    rel = tmp_path / "data" / "releases" / "v1"
    rel.mkdir(parents=True)
    rows = [
        {"text": "三花智控2025年研发费用13.74亿元", "start": 0,
         "metadata": {"company": "三花智控", "year": "2025", "doc_type": "annual_report",
                      "source": "三花智控_2025年报.txt"}},
        {"text": "贵州茅台2024年营业收入1708亿元", "start": 0,
         "metadata": {"company": "贵州茅台", "year": "2024", "doc_type": "annual_report",
                      "source": "贵州茅台_2024年报.txt"}},
    ]
    (rel / "index.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    mat = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    v.save_vectors(rel / "vectors.npz", [v.text_key(r["text"]) for r in rows], mat)
    (rel / "manifest.json").write_text(json.dumps({"version": "v1", "chunks": 2}), encoding="utf-8")
    (tmp_path / "data" / "current").symlink_to("releases/v1")
    return rel


def test_cli_offline_builds_baseline_and_enforces_floor(tmp_path):
    _tiny_release(tmp_path)
    qa = tmp_path / "qa.jsonl"
    qa.write_text(
        json.dumps({"id": "p1", "question": "三花智控研发费用是多少？",
                    "filter": {"company": "三花智控"},
                    "expect_files": ["三花智控_2025年报.txt"]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    baseline = tmp_path / "baseline.json"
    cmd = [
        sys.executable, str(ROOT / "scripts" / "retrieval_eval.py"),
        "--offline", "--qa", str(qa), "--data-dir", str(tmp_path / "data"),
        "--ks", "1,3,5", "--update-baseline", str(baseline),
    ]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert baseline.exists()
    data = json.loads(baseline.read_text(encoding="utf-8"))
    assert data["config"]["mode"] == "hybrid"
    assert data["metrics"]["hit@5"] == 1.0 and data["metrics"]["mrr@5"] == 1.0

    # 硬阈值不达标 → 退出码 1
    fail_cmd = [
        sys.executable, str(ROOT / "scripts" / "retrieval_eval.py"),
        "--offline", "--qa", str(qa), "--data-dir", str(tmp_path / "data"),
        "--ks", "1,3,5", "--baseline", str(baseline), "--fail-under", "hit@5=1.01",
    ]
    r2 = subprocess.run(fail_cmd, cwd=ROOT, capture_output=True, text=True)
    assert r2.returncode == 1, r2.stdout + r2.stderr
