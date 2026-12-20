"""从 index.jsonl 生成检索评估集（eval/qa_set.jsonl）。

【为什么存在】README/spec 里提到的 hit@5 之前缺少可复现的 QA 测试集；
  本项目语料是 qframe 导出的结构化财务摘要，天然可以按“公司+年份+指标+报告期”
  构造带明确期望出处的问题，再补同义改写与负例，形成可持续回归的 golden set。
【功能】
  - 按报告类型分层抽样文件，抽取文本中真实存在的指标行生成事实类问题
  - 生成同义改写类（fact paraphrase）、无过滤检索类与负例（must_abstain）
  - 固定输出到 eval/qa_set.jsonl，可提交版本库；不依赖网络/LLM
【使用方法】
  .venv/bin/python scripts/build_eval_set.py
  .venv/bin/python scripts/build_eval_set.py --index data/index.jsonl --out eval/qa_set.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_INDEX = ROOT / "data" / "index.jsonl"
DEFAULT_OUT = ROOT / "eval" / "qa_set.jsonl"

# 指标行形如：- 研发费用：0.49亿元
_LINE_RE = re.compile(r"^-\s*([^：\n]{1,30})：(.+)$", re.MULTILINE)

# (文本里的指标名, 问题里使用的指标名, 同义改写词)
METRICS: list[tuple[str, str, str | None]] = [
    ("营业收入", "营业收入", "营收"),
    ("归属于母公司所有者的净利润", "归母净利润", "归母净利润"),
    ("净利润", "净利润", "净利"),
    ("研发费用", "研发费用", "研发投入"),
    ("毛利率（按营业收入计算）", "毛利率", "毛利率"),
    ("经营活动产生的现金流量净额", "经营现金流净额", "经营现金流净额"),
    ("资产总计", "总资产", "总资产"),
    ("资产负债率（计算）", "资产负债率", "资产负债率"),
]
METRIC_SET = {m[0] for m in METRICS}


def period_label(source: str) -> str:
    """【功能】从文件名判断报告期标签：一季报/中报/三季报/年报"""
    name = Path(source).name
    for label in ("一季报", "三季报", "中报", "半年报", "年报"):
        if label in name:
            return "中报" if label == "半年报" else label
    return ""


def _group_docs(rows: list[dict]) -> list[dict]:
    """【功能】按 source 合并 chunk，收集可出题的指标"""
    by_source: dict[str, dict] = {}
    for row in rows:
        meta = row.get("metadata") or {}
        source = str(meta.get("source") or "")
        if not source or not meta.get("company") or not meta.get("year"):
            continue
        doc = by_source.setdefault(source, {
            "source": source,
            "company": meta["company"],
            "year": str(meta["year"]),
            "doc_type": meta.get("doc_type") or "",
            "text": [],
        })
        doc["text"].append(str(row.get("text") or ""))
    docs = []
    for doc in by_source.values():
        text = "\n".join(doc.pop("text"))
        code_match = re.search(r"证券代码：([a-z]{2}\d{6})", text)
        doc["code"] = code_match.group(1) if code_match else ""
        present = {}
        for name, _display, _syn in METRICS:
            m = re.search(rf"^-\s*{re.escape(name)}：(.+)$", text, re.MULTILINE)
            if m:
                present[name] = m.group(1).strip()
        if present:
            doc["metrics"] = present
            docs.append(doc)
    return docs


def _fact_case(idx: int, doc: dict, metric_name: str, *,
               query_metric: str, query_type: str, with_filter: bool) -> dict:
    period = period_label(doc["source"])
    question = f"{doc['company']}{doc['year']}年{period}{query_metric}是多少？"
    case = {
        "id": f"ret_{idx:04d}",
        "question": question,
        "filter": {
            "company": doc["company"],
            "year": doc["year"],
            "doc_type": doc["doc_type"],
        } if with_filter else None,
        "expect_files": [doc["source"]],
        "must_abstain": False,
        "segment": {
            "query_type": query_type,
            "doc_type": doc["doc_type"] or "unknown",
            "company": doc["company"],
        },
    }
    return case


def build_cases(rows: list[dict]) -> list[dict]:
    """【功能】按分层抽样生成完整 QA 集合（确定性：排序后等距抽样，无随机数）"""
    docs = _group_docs(rows)
    cases: list[dict] = []
    used_source_metric: set[tuple[str, str]] = set()
    counter = 0

    def add_fact(doc: dict, metric_name: str, query_metric: str, query_type: str,
                 *, with_filter: bool = True) -> None:
        nonlocal counter
        if (doc["source"], metric_name) in used_source_metric:
            return
        if len(cases) >= 70:
            return
        used_source_metric.add((doc["source"], metric_name))
        counter += 1
        cases.append(_fact_case(counter, doc, metric_name, query_metric=query_metric,
                                query_type=query_type, with_filter=with_filter))

    # 1) 锚点公司：覆盖常见的三花/茅台/宁德/美的（最新年报 + 最新一份非年报）
    anchors = ["三花智控", "贵州茅台", "宁德时代", "美的集团"]
    for company in anchors:
        picked = [d for d in docs if d["company"] == company and "研发费用" in d["metrics"]]
        picked.sort(key=lambda d: (d["year"], d["doc_type"], d["source"]))
        annual = [d for d in picked if d["doc_type"] == "annual_report"]
        other = [d for d in picked if d["doc_type"] != "annual_report"]
        for doc in (annual[-1:] + other[-1:]):
            add_fact(doc, "研发费用", "研发费用", "fact")

    # 2) 事实类：每个报告类型等距抽 12 份文件
    by_type: dict[str, list[dict]] = {}
    for doc in docs:
        by_type.setdefault(doc["doc_type"], []).append(doc)
    for doc_type in ("annual_report", "quarterly_report", "interim_report"):
        pool = sorted(by_type.get(doc_type, []), key=lambda d: (d["year"], d["company"], d["source"]))
        if not pool:
            continue
        step = max(1, len(pool) // 12)
        chosen = pool[::step][:12]
        for i, doc in enumerate(chosen):
            metric_name = METRICS[i % len(METRICS)][0]
            if metric_name not in doc["metrics"]:
                metric_name = next(iter(doc["metrics"]))
            display = next((m[1] for m in METRICS if m[0] == metric_name), metric_name)
            add_fact(doc, metric_name, display, "fact")

    # 3) 同义改写：换指标说法，期望同一出处
    paraphrase_pool = sorted(docs, key=lambda d: (d["doc_type"], d["year"], d["company"]))
    step = max(1, len(paraphrase_pool) // 40)
    added_para = 0
    for doc in paraphrase_pool[::step]:
        if added_para >= 12:
            break
        options = [
            (name, syn) for name, _display, syn in METRICS
            if syn and syn != name and name in doc["metrics"]
            and (doc["source"], name) not in used_source_metric
        ]
        if not options:
            continue
        metric_name, syn = options[0]
        add_fact(doc, metric_name, syn, "paraphrase")
        added_para += 1

    # 4) 无过滤检索：不带 filter，考验原始语义 + 词法召回
    added_no_filter = 0
    for doc in paraphrase_pool:
        if added_no_filter >= 5:
            break
        options = [
            (name, display) for name, display, _syn in METRICS
            if name in doc["metrics"] and (doc["source"], name) not in used_source_metric
        ]
        if not options:
            continue
        metric_name, display = options[0]
        add_fact(doc, metric_name, display, "no_filter", with_filter=False)
        added_no_filter += 1

    # 4.5) 证券代码查询：向量对代码不敏感，词法精确匹配应能补召回
    added_code = 0
    code_pool = [d for d in sorted(docs, key=lambda d: d["source"]) if d.get("code")]
    code_step = max(1, len(code_pool) // 5)
    for doc in code_pool[::code_step]:
        if added_code >= 5 or len(cases) >= 70:
            break
        options = [
            (name, display) for name, display, _syn in METRICS
            if name in doc["metrics"] and (doc["source"], name) not in used_source_metric
        ]
        if not options:
            continue
        metric_name, display = options[0]
        counter += 1
        question = f"{doc['code']} {doc['year']}年{period_label(doc['source'])}{display}是多少？"
        used_source_metric.add((doc["source"], metric_name))
        cases.append({
            "id": f"code_{counter:04d}",
            "question": question,
            "filter": {"year": doc["year"], "doc_type": doc["doc_type"]} if doc["doc_type"] else None,
            "expect_files": [doc["source"]],
            "must_abstain": False,
            "segment": {
                "query_type": "code_lookup",
                "doc_type": doc["doc_type"] or "unknown",
                "company": doc["company"],
            },
        })
        added_code += 1

    # 4.6) 跨公司对比：同年同报告类型、两个公司同一指标，期望两个出处都进 top5
    compare_groups: dict[tuple[str, str], dict[str, dict]] = {}
    for doc in docs:
        if doc["doc_type"] != "annual_report":
            continue
        for metric_name, _display, _syn in METRICS:
            if metric_name in doc["metrics"]:
                compare_groups.setdefault((doc["year"], metric_name), {}).setdefault(
                    doc["company"], doc
                )
    added_compare = 0
    pair_used: set[tuple[str, str]] = set()
    for (year, metric_name), comp_map in sorted(compare_groups.items()):
        if added_compare >= 6:
            break
        names = sorted(comp_map)
        if len(names) < 2:
            continue
        # 优先选尚未出现过的公司组合，避免 6 道题全落在同一对概公司上
        chosen = None
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                key = (names[i], names[j])
                if key not in pair_used:
                    chosen = (comp_map[names[i]], comp_map[names[j]], key)
                    break
            if chosen:
                break
        if chosen is None:
            continue
        a, b, key = chosen
        pair_used.add(key)
        display = next(m[1] for m in METRICS if m[0] == metric_name)
        counter += 1
        cases.append({
            "id": f"cmp_{counter:04d}",
            "question": f"对比{a['company']}和{b['company']}{year}年的{display}",
            "filter": {"year": year, "doc_type": "annual_report"},
            "expect_files": [a["source"], b["source"]],
            "must_abstain": False,
            "segment": {
                "query_type": "compare",
                "doc_type": "annual_report",
                "company": f"{a['company']}/{b['company']}",
            },
        })
        added_compare += 1

    # 4.7) 同公司跨年趋势：同一公司相邻两个年报的同一指标，期望两个出处都进 top5
    by_company_year: dict[str, dict[str, dict]] = {}
    for doc in docs:
        if doc["doc_type"] == "annual_report" and "研发费用" in doc["metrics"]:
            by_company_year.setdefault(doc["company"], {})[doc["year"]] = doc
    added_trend = 0
    for company in sorted(by_company_year, key=lambda c: (-len(by_company_year[c]), c)):
        if added_trend >= 4:
            break
        year_map = by_company_year[company]
        years = sorted(year_map)
        if len(years) < 2:
            continue
        y1, y2 = years[-2], years[-1]
        a, b = year_map[y1], year_map[y2]
        counter += 1
        cases.append({
            "id": f"trend_{counter:04d}",
            "question": f"{company}{y1}年和{y2}年研发费用对比",
            "filter": {"company": company, "doc_type": "annual_report"},
            "expect_files": [a["source"], b["source"]],
            "must_abstain": False,
            "segment": {
                "query_type": "trend",
                "doc_type": "annual_report",
                "company": company,
            },
        })
        added_trend += 1

    # 5) 负例
    negatives = [
        ("不存在公司2025年研发费用是多少？", {"company": "不存在公司"}, "bad_filter"),
        ("火星科技2024年营业收入是多少？", {"company": "火星科技"}, "bad_filter"),
        ("量子纠缠对烹饪火候有什么影响？", None, "unrelated"),
        ("足球世界杯历届冠军列表是什么？", None, "unrelated"),
        ("钢琴考级曲目有哪些？", None, "unrelated"),
        ("猫咪一天的睡眠时间有多长？", None, "unrelated"),
    ]
    for i, (question, filt, kind) in enumerate(negatives, 1):
        cases.append({
            "id": f"neg_{i:04d}",
            "question": question,
            "filter": filt,
            "expect_files": [],
            "must_abstain": True,
            "segment": {"query_type": "negative", "kind": kind},
        })
    return cases


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="生成检索评估集 eval/qa_set.jsonl")
    ap.add_argument("--index", default=str(DEFAULT_INDEX))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)

    from rag_agent.vectors import read_index_rows

    rows = read_index_rows(args.index)
    cases = build_cases(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n",
        encoding="utf-8",
    )
    kinds: dict[str, int] = {}
    for c in cases:
        key = c["segment"].get("query_type", "?")
        kinds[key] = kinds.get(key, 0) + 1
    print(f"写入 {len(cases)} 条 → {out}  分布={kinds}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
