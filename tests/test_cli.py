"""CLI 单测：参数解析、索引构建、提问输出（全程离线）。"""

import json

import pytest

from rag_agent import cli


@pytest.fixture
def corpus(tmp_path):
    d = tmp_path / "pdfs"
    d.mkdir()
    (d / "贵州茅台_2024年报.txt").write_text(
        "一、财务摘要\n本报告期内公司实现营业收入1,741.44亿元，同比增长15.6%。\n", encoding="utf-8"
    )
    (d / "宁德时代_2023年报.txt").write_text(
        "一、财务摘要\n2023年公司营业收入4,009.17亿元。\n", encoding="utf-8"
    )
    return d


def run(argv):
    return cli.main(argv)


def test_index_writes_chunks_and_reports_metadata(corpus, tmp_path, capsys):
    out = tmp_path / "index.jsonl"
    code = run(["--offline", "--dim", "32", "index", "--dir", str(corpus), "--out", str(out)])
    assert code == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows and all("metadata" in r and "text" in r for r in rows)
    assert rows[0]["metadata"]["company"] in {"贵州茅台", "宁德时代"}
    assert "元数据规则层完全命中：2/2" in capsys.readouterr().out


def test_index_rejects_empty_dir(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit):
        run(["--offline", "index", "--dir", str(empty)])


def test_ask_outputs_answer_and_sources(corpus, tmp_path, capsys):
    out = tmp_path / "index.jsonl"
    faq = tmp_path / "faq.jsonl"
    faq.write_text("", encoding="utf-8")
    run(["--offline", "--dim", "32", "index", "--dir", str(corpus), "--out", str(out)])
    capsys.readouterr()

    code = run([
        "--offline", "--dim", "32", "--index", str(out), "--faq", str(faq),
        "ask", "营收是多少", "--company", "宁德时代",
    ])
    printed = capsys.readouterr().out
    assert code == 0
    assert "出处" in printed
    assert "宁德时代_2023年报.txt" in printed
    assert "贵州茅台" not in printed  # 元数据过滤生效


def test_ask_json_prints_parseable_payload(corpus, tmp_path, capsys):
    """给 04 MCP / qframe 用的结构化输出：单行 JSON，带出处与置信度。"""
    out = tmp_path / "index.jsonl"
    faq = tmp_path / "faq.jsonl"
    faq.write_text("", encoding="utf-8")
    run(["--offline", "--dim", "32", "index", "--dir", str(corpus), "--out", str(out)])
    capsys.readouterr()

    code = run([
        "--offline", "--dim", "32", "--index", str(out), "--faq", str(faq),
        "ask", "营收是多少", "--company", "宁德时代", "--json",
    ])
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert code == 0 and len(lines) == 1
    data = json.loads(lines[0])
    assert data["ok"] is True
    assert data["confidence"] in {"high", "low"}
    assert data["source"] in {"faq", "cache", "rag"}
    assert any("宁德时代_2023年报.txt" in (s.get("file") or "") for s in data["sources"])
    # P1.8 引用定位：contexts 带原文 text，编号从 1 起且与 answer 的 [n] 对齐
    ctxs = data["contexts"]
    assert isinstance(ctxs, list) and ctxs
    assert all(c["n"] == i + 1 for i, c in enumerate(ctxs))
    assert all(c["text"].strip() for c in ctxs)
    assert any("宁德时代_2023年报.txt" in (c.get("file") or "") for c in ctxs)


def test_ask_filters_by_year(corpus, tmp_path, capsys):
    out = tmp_path / "index.jsonl"
    faq = tmp_path / "faq.jsonl"
    faq.write_text("", encoding="utf-8")
    run(["--offline", "--dim", "32", "index", "--dir", str(corpus), "--out", str(out)])
    capsys.readouterr()
    run([
        "--offline", "--dim", "32", "--index", str(out), "--faq", str(faq),
        "ask", "营收", "--filter", "year=2023",
    ])
    printed = capsys.readouterr().out
    assert "宁德时代" in printed and "贵州茅台" not in printed


def test_stats_lists_faq_entries(tmp_path, capsys):
    faq = tmp_path / "faq.jsonl"
    faq.write_text(
        json.dumps({"id": "faq_1", "question": "茅台营收", "answer": "1741",
                    "sources": [{"file": "a.txt"}], "hits": 3}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    run(["--faq", str(faq), "stats"])
    printed = capsys.readouterr().out
    assert "FAQ 条目：1" in printed
    assert "茅台营收" in printed


def test_ask_without_index_returns_low_confidence(tmp_path, capsys):
    faq = tmp_path / "faq.jsonl"
    faq.write_text("", encoding="utf-8")
    run([
        "--offline", "--dim", "16", "--index", str(tmp_path / "none.jsonl"), "--faq", str(faq),
        "ask", "库里没有的问题", "--company", "不存在",
    ])
    printed = capsys.readouterr().out
    assert "confidence=low" in printed
