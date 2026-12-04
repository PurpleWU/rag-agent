#!/usr/bin/env python
"""
【为什么存在】把"FAQ 模糊匹配串台"这个真实 bug 的修复固化成可重跑的回归脚本。
  纯向量阈值挡不住"营收"vs"净利润"（实测相似度 0.9635 > 0.9），
  单测里注入的是固定分数，验证不了真实 embedding 下的行为，所以单独用真实服务跑一遍。
【功能】
  - 以一条真实 FAQ 问法为基准，跑 4 条正例 + 4 条反例
  - 打印每条的真实相似度、护栏判定、期望命中与实际命中
  - 有任何一条不符即返回非 0 退出码，可直接接进 CI
【使用方法】
  .venv/bin/python scripts/eval_faq_guard.py
  # 输出：8/8 通过；失败时逐条标出 FAIL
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
    """
    【功能】逐条跑回归用例并汇总结果
    【返回】0 表示全部符合预期，1 表示有用例不符合
    【使用方法】python scripts/eval_faq_guard.py
    """
    sim = cli._touch_sim
    from rag_agent.faq import _semantically_compatible

    ok = 0
    for query, expect_hit, why in CASES:
        score = sim(query, BASE, offline=False, dim=1024)
        guard = _semantically_compatible(query, BASE)
        # 与实际命中逻辑保持一致：分数过阈值 且 护栏通过
        hit = score >= 0.9 and guard
        passed = hit == expect_hit
        ok += passed
        flag = "PASS" if passed else "FAIL"
        print(f"[{flag}] score={score:.4f} guard={str(guard):5} 期望命中={str(expect_hit):5} | {why} | {query}")

    print(f"\n{ok}/{len(CASES)} 通过")
    return 0 if ok == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
