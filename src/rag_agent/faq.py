"""
【为什么存在】实现"预设答案直出层"，让高频、答案确定的投研问题完全跳过检索与 LLM。
  投研问答的意图空间很小（公司数有限、指标有限、问法有限），
  命中预置答案时不仅快，而且答案经过人工确认，比模型现编更可信。
  但模糊匹配风险极高：向量对"净利润是多少"和"营收是多少"能给 0.9635，
  比合法缩写"茅台2024营收"的 0.9435 还高，只靠阈值必串台，所以必须加语义护栏。
【功能】
  - _load(): 从 jsonl 加载 FAQ 库，坏行跳过、缺 sources 的条目丢弃
  - check(): 三层匹配（精确 → 向量模糊+语义护栏 → 模板填槽），命中自动计数
  - add(): 新增条目（强制带 sources，否则拒绝入库）
  - invalidate(): 源文档变更时删除过期条目
  - hit_report(): 按命中次数排序，筛出长期零命中该淘汰的条目
【使用方法】
  from rag_agent.faq import FAQChecker
  from rag_agent.embedder import CosineEmbedSim, DashScopeEmbedder

  sim = CosineEmbedSim(DashScopeEmbedder().embed_batch)
  checker = FAQChecker("data/faq.jsonl", embed_fn=sim, threshold=0.9)

  hit = checker.check("贵州茅台2024年营收是多少")
  # → {"faq_id": "faq_0001", "match_type": "exact", "answer": "...",
  #    "sources": [...], "score": 1.0}；未命中返回 None

  checker.add(question="五粮液2024年净利润多少", answer="318.5亿元",
              sources=[{"file": "五粮液_2024年报.pdf", "page": 8}])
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
    """
    【功能】抽取文本中命中的词表项，并按同义词表归一到标准名
    【参数】
      text: 待抽取文本
      vocab: 词表
      synonyms: 同义词映射（别名 -> 标准名）
    【返回】set[str]，已归一的词集合
    【使用方法】内部调用，无需直接使用
    """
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
    """
    【功能】判断一段文本涉及哪些财务指标（已按同义词归一）
    【参数】text: 用户问题或 FAQ 条目里的问题
    【返回】set[str]，如 {"营收"} 或 {"净利润"}
    【使用方法】
      metrics_of("贵州茅台2024年营业收入是多少")  # → {"营收"}
      metrics_of("贵州茅台2024年净利润是多少")    # → {"净利润"}
    """
    return _terms(text, METRIC_TERMS + tuple(METRIC_SYNONYMS), METRIC_SYNONYMS)


def normalize(text: str) -> str:
    """
    【功能】去掉空白和标点、统一全半角，用于精确匹配
    【参数】text: 原始问题
    【返回】str
    【使用方法】
      normalize("茅台营收？")  # → "茅台营收"
    【为什么这样写】用户多打一个问号或空格，不该导致 FAQ 失效
    """
    return _PUNCT_RE.sub("", unicodedata.normalize("NFKC", text)).lower()


class FAQChecker:
    """
    【功能】FAQ 库的加载、三层匹配与维护
    【为什么这样写】把相似度函数做成参数注入：
      生产用真实 embedding，测试用固定分数，阈值分支才能被精确验证
    【使用方法】
      checker = FAQChecker("data/faq.jsonl", embed_fn=sim_fn, threshold=0.9)
      hit = checker.check("茅台营收")
    """

    def __init__(
        self,
        path: str | Path,
        embed_fn: Callable[[str, str], float],
        threshold: float = 0.9,
    ):
        """
        【功能】加载 FAQ 库并建好精确匹配索引
        【参数】
          path: jsonl 文件路径（不存在不报错，从空库开始）
          embed_fn: (query, question) -> 相似度，注入以便测试与替换实现
          threshold: 模糊匹配阈值，默认 0.9，宁漏不错
        【使用方法】
          FAQChecker("data/faq.jsonl", embed_fn=CosineEmbedSim(emb.embed_batch))
        """
        self.path = Path(path)
        self._sim = embed_fn
        self.threshold = threshold
        self.entries: list[dict] = self._load()
        self._exact = {normalize(e["question"]): e for e in self.entries if e.get("question")}

    # ---------- 加载与持久化 ----------

    def _load(self) -> list[dict]:
        """
        【功能】从 jsonl 加载全部条目
        【为什么这样写】逐行解析，坏行跳过、缺 id 或缺 sources 的条目直接丢弃：
          一条脏数据不能让整个库加载失败，也不能让无出处的答案混进来
        【使用方法】内部调用，构造时自动执行
        """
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
        """【功能】追加一条到 jsonl，O(1) 写不重写全库【使用方法】内部调用"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _rewrite_disk(self) -> None:
        """【功能】重写整个 jsonl（删除条目时用）【使用方法】内部调用"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in self.entries),
            encoding="utf-8",
        )

    # ---------- 匹配 ----------

    def check(self, query: str, entities: dict | None = None) -> dict | None:
        """
        【功能】三层匹配入口：精确 → 向量模糊（+语义护栏）→ 模板填槽
        【参数】
          query: 用户问题
          entities: 模板填充所需实体，如 {"company": "比亚迪", "year1": "2022", ...}
        【返回】dict（faq_id / match_type / answer / sources / score）或 None
        【使用方法】
          checker.check("茅台营收")
          checker.check("比亚迪的毛利率趋势如何", entities={"company": "比亚迪", ...})
        【为什么这样写】用 or 串联，短路求值天然实现"前一层命中就不走下一层"
        """
        hit = self._check_exact(query) or self._check_fuzzy(query) or self._check_template(
            query, entities
        )
        if hit:
            self._bump(hit["faq_id"])
        return hit

    def _result(self, entry: dict, match_type: str, answer: str, sources, score=1.0) -> dict:
        """【功能】统一结果结构，保证任何一层命中都带 sources【使用方法】内部调用"""
        return {
            "faq_id": entry["id"],
            "match_type": match_type,
            "answer": answer,
            "sources": sources,
            "score": score,
        }

    def _check_exact(self, query: str) -> dict | None:
        """【功能】第一层：归一化后字典查找，O(1)【使用方法】check() 内部调用"""
        entry = self._exact.get(normalize(query))
        if not entry:
            return None
        return self._result(entry, "exact", entry["answer"], entry["sources"])

    def _check_fuzzy(self, query: str) -> dict | None:
        """
        【功能】第二层：向量模糊匹配 + 语义护栏
        【为什么这样写】同一意图的问法太多，精确匹配覆盖率不够；
          但只用阈值一定会串台（见 _semantically_compatible 的实测数据），
          所以阈值只是第一道闸，语义护栏才是决定性的那一道
        【使用方法】check() 内部调用
        """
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
        """
        【功能】第三层：模板填槽
        【参数】
          query: 用户问题
          entities: 填充模板用的实体字典
        【返回】dict 或 None
        【使用方法】check() 内部调用
        【为什么这样写】只在槽位齐全时命中：
          缺一个槽就返回 None 交给正常 RAG，绝不用半成品模板糊弄用户
        """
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
        """【功能】命中计数 +1，供 hit_report() 淘汰零命中条目【使用方法】内部调用"""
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
        """
        【功能】新增一条 FAQ
        【参数】
          question: 标准问法
          answer: 答案正文（模板条目可为 None）
          sources: 出处列表，如 [{"file": "x.pdf", "page": 12}]，必填
          template: 答案模板（含 {company} 等占位符），与 answer 二选一
          tags: 标签，模板匹配时拿第一个 tag 判断问题类型
        【返回】新增条目的 id
        【使用方法】
          checker.add("五粮液2024净利润", "318.5亿元", sources=[{"file": "五粮液_2024年报.pdf"}])
        【为什么这样写】没有 sources 一律 raise：投研场景里无出处的答案等于错误答案，
          这个约束放在写入端，比事后检查更可靠
        """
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
        """
        【功能】删除一条 FAQ（源文档更新后旧答案必须失效）
        【参数】faq_id: 条目 id
        【返回】bool，是否真的删掉了
        【使用方法】
          checker.invalidate("faq_0001")
        """
        before = len(self.entries)
        self.entries = [e for e in self.entries if e["id"] != faq_id]
        if len(self.entries) == before:
            return False
        self._exact = {normalize(e["question"]): e for e in self.entries if e.get("question")}
        self._rewrite_disk()
        return True

    def hit_report(self) -> list[dict]:
        """
        【功能】按月维护用：列出所有条目及命中次数，升序排列
        【返回】list[dict]，每项含 id / question / hits
        【使用方法】
          for row in checker.hit_report()[:5]:
              print(row)   # 排最前的是长期零命中，考虑淘汰
        """
        return sorted(
            ({"id": e["id"], "question": e["question"], "hits": e.get("hits", 0)} for e in self.entries),
            key=lambda d: d["hits"],
        )


def _semantically_compatible(query: str, question: str) -> bool:
    """
    【功能】模糊命中前的语义护栏
    【参数】
      query: 用户问题
      question: 候选 FAQ 条目的标准问法
    【返回】bool，True 表示语义上可以复用这条答案
    【使用方法】_check_fuzzy() 内部调用
    【为什么这样写】实测 DashScope text-embedding-v3：
      "净利润是多少" vs "营收是多少" = 0.9635
      "茅台2024营收" vs "营收是多少" = 0.9435
      阈值无法同时满足"拦住前者"和"放过后者"，所以拆成两个正交条件：
        1. 指标必须同类（同义词归一后相交，营业收入 ≈ 营收）
        2. 意图必须完全相等（增速 ≠ 绝对值）
      任一方未出现指标/意图时放行——护栏只负责挡"明确不同"，不判断"足够相似"
    """
    q_metrics, e_metrics = metrics_of(query), metrics_of(question)
    if q_metrics and e_metrics and not (q_metrics & e_metrics):
        return False

    q_intent = {t for t in INTENT_TERMS if t in query}
    e_intent = {t for t in INTENT_TERMS if t in question}
    return q_intent == e_intent


def _today() -> str:
    """【功能】返回今天日期字符串（写 created_at / updated_at 用）"""
    from datetime import date

    return date.today().isoformat()
