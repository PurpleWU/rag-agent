#!/usr/bin/env python
"""FAQ 模糊匹配的语义护栏回归测试（真实 embedding）。

背景：纯向量阈值挡不住"营收"vs"净利润"（实测相似度 0.9635 > 0.9），
本脚本用 DashScope 真实 embedding 跑一遍正反例，确认护栏有效。

    .venv/bin/python scripts/eval_faq_guard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env", override=True)

from rag_agent import cli  # noqa: E402

BASE = "贵州茅台2024年营收是多少"

# (query, 期望是否命中, 理由)
CASES = [
    ("贵州茅台2024年营收是多少", True, "原文一致"),
    ("贵州茅台2024年营业收入是多少", True, "同义词"),
    ("茅台2024营收多少", True, "简称"),
    ("贵州茅台2024年净利润是多少", False, "指标不同"),
    ("贵州茅台2024年营收增速是多少", False, "意图不同：增速 vs 绝对值"),
    ("贵州茅台近三年营收趋势如何", False, "意图不同：趋势"),
    ("贵州茅台毛利率多少", False, "指标不同"),
    ("今天天气怎么样", False, "完全无关"),
]


def main() -> int:
    sim = cli._touch_sim
    from rag_agent.faq import _semantically_compatible

    ok = 0
    for query, expect_hit, why in CASES:
        score = sim(query, BASE, offline=False, dim=1024)
        guard = _semantically_compatible(query, BASE)
        hit = score >= 0.9 and guard
        passed = hit == expect_hit
        ok += passed
        flag = "PASS" if passed else "FAIL"
        print(f"[{flag}] score={score:.4f} guard={str(guard):5} 期望命中={str(expect_hit):5} | {why} | {query}")

    print(f"\n{ok}/{len(CASES)} 通过")
    return 0 if ok == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
