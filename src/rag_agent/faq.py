"""预设答案（FAQ 直出层）。

命中顺序：精确 → 模糊（向量相似度 >= 阈值）→ 模板填充。

两条投研场景的硬约束（spec 6.3 / 6.4）：
1. 每条都必须带 sources，否则答案不可追溯，入库直接拒绝
2. 模板条目只能参与"模板匹配"，不能进模糊匹配——否则会拿带占位符的
   文本当作答案返回
"""

from __future__ import annotations

import json
import re
import unicodedata
import uuid
from pathlib import Path
from typing import Callable, Sequence

_PUNCT_RE = re.compile(r"[\s？?！!。．,，、；;：:（）()\[\]【】\"'“”‘’]+")
_PLACEHOLDER_RE = re.compile(r"\{(\w+)\}")

# 同义词归一：问"营业收入"与问"营收"是同一件事，必须能互相命中
METRIC_SYNONYMS: dict[str, str] = {
    "营业总收入": "营收",
    "营业收入": "营收",
    "总收入": "营收",
    "归母净利润": "净利润",
    "净利润率": "净利率",
    "毛利率": "毛利率",
    "毛利": "毛利率",
}

# 指标词：同时出现在 query 与条目里才算同一话题
METRIC_TERMS = (
    "营收", "净利润", "净利率", "毛利率", "现金流", "净资产", "总资产",
    "每股收益", "负债率", "市值", "分红", "研发投入", "出货量",
)

# 意图词：增速 vs 绝对值是最容易混淆的一对，必须严格相等
INTENT_TERMS = (
    "增速", "同比", "环比", "增长", "趋势", "预测", "排名", "对比",
    "原因", "风险", "年化", "复合", "占比", "分季度",
)


def _terms(text: str, vocab: tuple[str, ...], synonyms: dict[str, str] | None = None) -> set[str]:
    """抽取词表命中项，并按同义词表归一。"""
    found: set[str] = set()
    for term in vocab:
        if term in text:
            found.add((synonyms or {}).get(term, term))
    # 同义词归一可能产生词表外的标准名，也要收进来
    for alias, canonical in (synonyms or {}).items():
        if canonical in found:
            found.add(canonical)
    return found - {alias for alias in (synonyms or {})}


def metrics_of(text: str) -> set[str]:
    """问题涉及哪些财务指标（已按同义词归一）。"""
    return _terms(text, METRIC_TERMS + tuple(METRIC_SYNONYMS), METRIC_SYNONYMS)


def normalize(text: str) -> str:
    """去掉空白和标点，统一全半角——"茅台营收？" 与 "茅台营收" 视为同一句。"""
    return _PUNCT_RE.sub("", unicodedata.normalize("NFKC", text)).lower()


class FAQChecker:
    """FAQ 库的加载、匹配、维护。"""

    def __init__(
        self,
        path: str | Path,
        embed_fn: Callable[[str, str], float],
        threshold: float = 0.9,
    ):
        """
        Args:
            path: jsonl 文件路径
            embed_fn: (query, question) -> 相似度，注入以便测试和替换实现
            threshold: 模糊匹配阈值，宁漏不错
        """
        self.path = Path(path)
        self._sim = embed_fn
        self.threshold = threshold
        self.entries: list[dict] = self._load()
        self._exact = {normalize(e["question"]): e for e in self.entries if e.get("question")}

    # ---------- 加载与持久化 ----------

    def _load(self) -> list[dict]:
        if not self.path.exists():
            return []
        entries = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue  # 坏行跳过，不能让一条脏数据拖垮整个库
            if entry.get("id") and entry.get("sources"):
                entry.setdefault("hits", 0)
                entries.append(entry)
        return entries

    def _append_to_disk(self, entry: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _rewrite_disk(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in self.entries),
            encoding="utf-8",
        )

    # ---------- 匹配 ----------

    def check(self, query: str, entities: dict | None = None) -> dict | None:
        """三层匹配，命中返回结果字典，未命中返回 None。"""
        hit = self._check_exact(query) or self._check_fuzzy(query) or self._check_template(
            query, entities
        )
        if hit:
            self._bump(hit["faq_id"])
        return hit

    def _result(self, entry: dict, match_type: str, answer: str, sources, score=1.0) -> dict:
        return {
            "faq_id": entry["id"],
            "match_type": match_type,
            "answer": answer,
            "sources": sources,
            "score": score,
        }

    def _check_exact(self, query: str) -> dict | None:
        entry = self._exact.get(normalize(query))
        if not entry:
            return None
        return self._result(entry, "exact", entry["answer"], entry["sources"])

    def _check_fuzzy(self, query: str) -> dict | None:
        best, best_score = None, 0.0
        for entry in self.entries:
            if not entry.get("answer"):  # 模板条目不参与模糊匹配
                continue
            score = self._sim(query, entry["question"])
            if score > best_score:
                best, best_score = entry, score
        if best and best_score >= self.threshold and _semantically_compatible(query, best["question"]):
            return self._result(best, "fuzzy", best["answer"], best["sources"], best_score)
        return None

    def _check_template(self, query: str, entities: dict | None) -> dict | None:
        if not entities:
            return None
        for entry in self.entries:
            template = entry.get("template")
            if not template:
                continue
            # 模板针对"这类问题"命中靠 tags 与 query 的共现，避免把无关问题套模板
            if not all(tag in query for tag in entry.get("tags", [])[:1]):
                continue
            slots = set(_PLACEHOLDER_RE.findall(template))
            if not slots or not slots.issubset(entities):
                continue
            answer = template.format(**{k: entities[k] for k in slots})
            sources = [
                {k: (v.format(**entities) if isinstance(v, str) else v) for k, v in s.items()}
                for s in entry["sources"]
            ]
            return self._result(entry, "template", answer, sources)
        return None

    def _bump(self, faq_id: str) -> None:
        for e in self.entries:
            if e["id"] == faq_id:
                e["hits"] = e.get("hits", 0) + 1
                return

    # ---------- 维护 ----------

    def add(
        self,
        question: str,
        answer: str | None,
        sources: Sequence[dict],
        template: str | None = None,
        tags: Sequence[str] | None = None,
    ) -> str:
        """新增条目。没有 sources 一律拒绝——投研答案必须可追溯。"""
        if not sources:
            raise ValueError("FAQ 条目必须带 sources，投研答案不可无出处")
        if not answer and not template:
            raise ValueError("answer 与 template 至少提供一个")

        entry = {
            "id": f"faq_{uuid.uuid4().hex[:8]}",
            "question": question,
            "answer": answer,
            "template": template,
            "sources": list(sources),
            "tags": list(tags or []),
            "hits": 0,
            "created_at": _today(),
            "updated_at": _today(),
        }
        self.entries.append(entry)
        self._exact[normalize(question)] = entry
        self._append_to_disk(entry)
        return entry["id"]

    def invalidate(self, faq_id: str) -> bool:
        """源文档变更或答案过期时删除条目。"""
        before = len(self.entries)
        self.entries = [e for e in self.entries if e["id"] != faq_id]
        if len(self.entries) == before:
            return False
        self._exact = {normalize(e["question"]): e for e in self.entries if e.get("question")}
        self._rewrite_disk()
        return True

    def hit_report(self) -> list[dict]:
        """给月度维护用：按命中次数升序，长期 0 命中的应淘汰。"""
        return sorted(
            ({"id": e["id"], "question": e["question"], "hits": e.get("hits", 0)} for e in self.entries),
            key=lambda d: d["hits"],
        )


def _semantically_compatible(query: str, question: str) -> bool:
    """模糊命中前的语义护栏。

    向量相似度对"营收是多少"和"净利润是多少"能给出 0.96 的高分（实测），
    因此单靠阈值一定会把不同指标的答案串台。这里要求：
    1. 涉及同一财务指标（同义词已归一，营业收入 ≈ 营收）
    2. 意图完全一致（增速 ≠ 绝对值）

    任一方未涉及指标/意图时放行——护栏只负责挡住"明确不同"的情况，
    不负责判断"足够相似"。
    """
    q_metrics, e_metrics = metrics_of(query), metrics_of(question)
    if q_metrics and e_metrics and not (q_metrics & e_metrics):
        return False

    q_intent = {t for t in INTENT_TERMS if t in query}
    e_intent = {t for t in INTENT_TERMS if t in question}
    return q_intent == e_intent


def _today() -> str:
    from datetime import date

    return date.today().isoformat()
