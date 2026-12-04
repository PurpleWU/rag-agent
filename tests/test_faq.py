"""预设答案（spec 3.4 / 第六章）单测。

匹配顺序：精确 → 向量模糊（>= 阈值）→ 模板；都未命中原样返回 None。
向量函数一律注入 fake，不依赖真实 embedding。
"""

import json

import pytest

from rag_agent.faq import FAQChecker


def cosine_identity(a, b):
    """同字符串相似度 1，否则 0——用于精确控制模糊层行为。"""
    return 1.0 if a == b else 0.0


def make_faq(path, entries):
    with open(path, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


@pytest.fixture
def faq_file(tmp_path):
    p = tmp_path / "faq.jsonl"
    make_faq(
        p,
        [
            {
                "id": "faq_0001",
                "question": "贵州茅台2024年营收是多少",
                "answer": "1741.44亿元",
                "template": None,
                "sources": [{"file": "贵州茅台_2024年报.pdf", "page": 12}],
                "tags": ["贵州茅台", "营收", "2024"],
            },
            {
                "id": "faq_0002",
                "question": "XX公司的毛利率趋势如何",
                "answer": None,
                "template": "{company}的毛利率从{year1}年的{margin1}%{trend}至{year2}年的{margin2}%。",
                "sources": [{"file": "{company}_{year2}年报.pdf", "page": "财务摘要"}],
                "tags": ["毛利率", "趋势"],
            },
        ],
    )
    return p


# ---------- 精确匹配 ----------

def test_exact_match(faq_file):
    checker = FAQChecker(faq_file, embed_fn=cosine_identity)
    hit = checker.check("贵州茅台2024年营收是多少")
    assert hit is not None
    assert hit["match_type"] == "exact"
    assert hit["answer"] == "1741.44亿元"
    assert hit["sources"][0]["file"] == "贵州茅台_2024年报.pdf"


def test_exact_match_ignores_whitespace_and_punctuation(faq_file):
    checker = FAQChecker(faq_file, embed_fn=cosine_identity)
    hit = checker.check("  贵州茅台2024年营收是多少？ ")
    assert hit is not None and hit["match_type"] == "exact"


def test_miss_returns_none(faq_file):
    checker = FAQChecker(faq_file, embed_fn=cosine_identity)
    assert checker.check("今天天气怎么样") is None


# ---------- 模糊匹配 ----------

def test_fuzzy_match_above_threshold(faq_file):
    checker = FAQChecker(faq_file, embed_fn=lambda a, b: 0.95, threshold=0.9)
    hit = checker.check("茅台2024营收多少")
    assert hit is not None and hit["match_type"] == "fuzzy"
    assert hit["score"] == pytest.approx(0.95)


def test_fuzzy_below_threshold_misses(faq_file):
    checker = FAQChecker(faq_file, embed_fn=lambda a, b: 0.85, threshold=0.9)
    assert checker.check("茅台2024营收多少") is None


def test_fuzzy_skips_template_entries(faq_file):
    """模板条目不能参与模糊匹配，否则会拿模板文本作答。"""
    checker = FAQChecker(faq_file, embed_fn=lambda a, b: 1.0, threshold=0.9)
    hit = checker.check("完全不相干的问题")
    # 精确层没中，模糊层只能命中带 answer 的条目（faq_0001）
    assert hit is None or hit["faq_id"] == "faq_0001"


# ---------- 模糊命中的语义护栏 ----------
# 实测（DashScope text-embedding-v3）："净利润是多少" vs "营收是多少" = 0.9635，
# 比合法变体"茅台2024营收"的 0.9295 还高。纯阈值挡不住，必须加语义校验。

def test_fuzzy_rejects_different_metric(faq_file):
    """问净利润不能命中营收条目——指标不同，答案必然不同。"""
    checker = FAQChecker(faq_file, embed_fn=lambda a, b: 0.99, threshold=0.9)
    assert checker.check("贵州茅台2024年净利润是多少") is None


def test_fuzzy_rejects_different_intent(faq_file):
    """问增速不能命中绝对值条目。"""
    checker = FAQChecker(faq_file, embed_fn=lambda a, b: 0.99, threshold=0.9)
    assert checker.check("贵州茅台2024年营收增速是多少") is None


def test_fuzzy_accepts_synonym_metric(faq_file):
    """营业收入 = 营收，同义词要能命中。"""
    checker = FAQChecker(faq_file, embed_fn=lambda a, b: 0.95, threshold=0.9)
    hit = checker.check("贵州茅台2024年营业收入是多少")
    assert hit is not None and hit["match_type"] == "fuzzy"


def test_fuzzy_accepts_abbreviated_question(faq_file):
    checker = FAQChecker(faq_file, embed_fn=lambda a, b: 0.95, threshold=0.9)
    hit = checker.check("茅台2024营收多少")
    assert hit is not None and hit["match_type"] == "fuzzy"


# ---------- 模板匹配 ----------

def test_template_match_fills_slots(faq_file):
    checker = FAQChecker(faq_file, embed_fn=cosine_identity)
    hit = checker.check(
        "比亚迪的毛利率趋势如何",
        entities={"company": "比亚迪", "year1": "2022", "year2": "2024",
                  "margin1": "18.2", "margin2": "20.1", "trend": "上升"},
    )
    assert hit is not None
    assert hit["match_type"] == "template"
    assert hit["answer"].startswith("比亚迪的毛利率从2022年的18.2%上升至2024年的20.1%。")
    assert hit["sources"][0]["file"] == "比亚迪_2024年报.pdf"


def test_template_missing_slot_does_not_hit(faq_file):
    checker = FAQChecker(faq_file, embed_fn=cosine_identity)
    assert checker.check("比亚迪的毛利率趋势如何", entities={"company": "比亚迪"}) is None


def test_template_requires_entities(faq_file):
    checker = FAQChecker(faq_file, embed_fn=cosine_identity)
    assert checker.check("比亚迪的毛利率趋势如何") is None


# ---------- 库管理 ----------

def test_add_persists_and_is_searchable(tmp_path):
    p = tmp_path / "faq.jsonl"
    checker = FAQChecker(p, embed_fn=cosine_identity)
    fid = checker.add(
        question="五粮液2024年净利润多少",
        answer="318.5亿元",
        sources=[{"file": "五粮液_2024年报.pdf", "page": 8}],
    )
    assert fid.startswith("faq_")
    # 重新加载（模拟进程重启）
    reloaded = FAQChecker(p, embed_fn=cosine_identity)
    hit = reloaded.check("五粮液2024年净利润多少")
    assert hit is not None and hit["answer"] == "318.5亿元"


def test_add_requires_sources(faq_file):
    checker = FAQChecker(faq_file, embed_fn=cosine_identity)
    with pytest.raises(ValueError):
        checker.add(question="无出处的问题", answer="某答案", sources=[])


def test_invalidate_removes_entry(faq_file):
    checker = FAQChecker(faq_file, embed_fn=cosine_identity)
    checker.invalidate("faq_0001")
    assert checker.check("贵州茅台2024年营收是多少") is None


def test_hits_counter_increments(faq_file):
    checker = FAQChecker(faq_file, embed_fn=cosine_identity)
    checker.check("贵州茅台2024年营收是多少")
    checker.check("贵州茅台2024年营收是多少")
    entry = [e for e in checker.entries if e["id"] == "faq_0001"][0]
    assert entry["hits"] == 2


def test_load_skips_broken_lines(tmp_path):
    p = tmp_path / "faq.jsonl"
    p.write_text(
        '{"id":"faq_1","question":"a","answer":"b","sources":[{"file":"f.pdf"}]}\n'
        "这不是json\n"
        "\n",
        encoding="utf-8",
    )
    checker = FAQChecker(p, embed_fn=cosine_identity)
    assert len(checker.entries) == 1
