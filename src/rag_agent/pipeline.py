"""
【为什么存在】把 FAQ、缓存、向量检索、LLM 生成串成一条问答流水线，
  并统一返回结构，让上层（CLI / Web）不需要知道任何组件细节。
  顺序本身就是设计决策：FAQ 放最前，因为它是唯一能做到"零 token 且答案确定"的路径；
  缓存紧随其后，比 FAQ 便宜但只覆盖重复问题。
【功能】
  - Answer: 统一返回结构（答案 / 出处 / 上下文 / 来源 / 置信度 / 耗时）
  - Pipeline.ask(): 执行 FAQ → 缓存 → 过滤检索 → 生成
  - Pipeline.stats(): 各路径命中计数，用于量化 FAQ 拦截率与缓存命中率
  - Pipeline.clear_cache(): 清空内存缓存（文档更新后调用）
【使用方法】
  from rag_agent.pipeline import Pipeline

  pipeline = Pipeline(store=store, faq=checker, generate_fn=QwenGenerator(), top_k=5)
  ans = pipeline.ask("宁德时代2023年营收", filter={"company": "宁德时代"})
  print(ans.answer, ans.sources, ans.source, ans.elapsed_ms)
  # ans.source: "faq" / "cache" / "rag"；ans.confidence: "high" / "low"
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

from . import observability as obs
from .faq import FAQChecker, normalize
from .splitter import Chunk
from .vectordb import VectorStore


@dataclass
class Answer:
    """
    【功能】问答的统一返回结构
    【字段】
      answer: 回答正文（带 [n] 引用编号）
      sources: 出处列表，如 [{"file": "x.pdf", "page": 12, "section": "财务数据"}]
      contexts: 本次喂给 LLM 的 chunk（FAQ/缓存命中时为空）
      source: 走了哪条路径，faq / cache / rag
      confidence: high 表示检索到了依据，low 表示知识库里没有相关内容
      elapsed_ms: 端到端耗时（毫秒）
      extra: 附加信息，如 FAQ 的 match_type
    【使用方法】
      ans = pipeline.ask("茅台营收")
      if ans.confidence == "low":
          print("知识库缺这块资料")
    """

    answer: str
    sources: list[dict]
    contexts: list[Chunk]
    source: str  # faq / cache / rag
    confidence: str = "high"
    elapsed_ms: float = 0.0
    extra: dict = field(default_factory=dict)


def _source_of(chunk: Chunk) -> dict:
    """【功能】从 chunk 元数据提炼一条出处记录【使用方法】内部调用"""
    meta = chunk.metadata
    ref = {"file": meta.get("source", ""), "page": meta.get("page", "")}
    if meta.get("section"):
        ref["section"] = meta["section"]
    return ref


class Pipeline:
    """
    【功能】问答流水线编排器
    【为什么这样写】所有外部依赖（store / faq / generate_fn）都从构造函数注入：
      换成假实现就能跑集成测试，换真实实现就是生产链路，代码完全同一套
    【使用方法】
      p = Pipeline(store=store, faq=checker, generate_fn=gen, top_k=5, cache_ttl=3600)
      p.ask("茅台营收")
    """

    def __init__(
        self,
        store: VectorStore,
        faq: FAQChecker,
        generate_fn: Callable[[str, Sequence[Chunk]], str],
        top_k: int = 5,
        cache_ttl: int = 3600,
    ):
        """
        【功能】组装流水线
        【参数】
          store: 向量库
          faq: 预设答案检查器
          generate_fn: (query, contexts) -> answer，生产用 QwenGenerator
          top_k: 检索返回条数
          cache_ttl: 缓存有效期（秒），默认 1 小时
        【使用方法】
          Pipeline(store=store, faq=checker, generate_fn=QwenGenerator())
        """
        self.store = store
        self.faq = faq
        self._generate = generate_fn
        self.top_k = top_k
        self.cache_ttl = cache_ttl
        self._cache: dict[str, tuple[float, Answer]] = {}
        self._stats = {"faq": 0, "cache": 0, "rag": 0}

    def ask(
        self,
        query: str,
        filter: dict | None = None,
        entities: dict | None = None,
        top_k: int | None = None,
    ) -> Answer:
        """
        【功能】回答一个问题。执行顺序 FAQ → 缓存 → 检索 → 生成，不可调换
        【参数】
          query: 用户问题
          filter: 元数据过滤条件，如 {"company": "贵州茅台"}
          entities: 模板填充所需实体，如 {"company": "比亚迪", "year2": "2024"}
          top_k: 可选覆盖本次检索条数；不传用实例默认值
        【返回】Answer
        【使用方法】
          pipeline.ask("宁德时代2023年营收", filter={"company": "宁德时代"})
        【为什么这样写】FAQ 放最前：命中即零 token；
          缓存其次：无需人工维护但只对重复问题有效；
          检索必须带 filter：在算相似度之前缩小候选集
        """
        started = time.perf_counter()
        with obs.observe(
            "rag.pipeline", run_type="chain",
            inputs={"query": query, "filter": filter, "top_k": top_k},
            metadata={"default_top_k": self.top_k},
            tags=["rag"],
        ) as span:
            # ① 预设答案直出
            faq_hit = self.faq.check(query, entities=entities)
            if faq_hit:
                self._stats["faq"] += 1
                ans = Answer(
                    answer=faq_hit["answer"],
                    sources=list(faq_hit["sources"]),
                    contexts=[],
                    source="faq",
                    elapsed_ms=_ms(started),
                    extra={"match_type": faq_hit["match_type"]},
                )
                span.update(outputs={"answer": ans.answer, "source": "faq",
                                     "sources": ans.sources},
                            metadata={"path": "faq", "match_type": faq_hit["match_type"]})
                return ans

            # ② 缓存（key 里含 filter/top_k，同问题不同过滤或条数是不同查询）
            key = _cache_key(query, filter, top_k)
            cached = self._cache.get(key)
            if cached and time.time() - cached[0] < self.cache_ttl:
                self._stats["cache"] += 1
                prev = cached[1]
                ans = Answer(
                    answer=prev.answer,
                    sources=prev.sources,
                    contexts=prev.contexts,
                    source="cache",
                    confidence=prev.confidence,
                    elapsed_ms=_ms(started),
                )
                span.update(outputs={"answer": ans.answer, "source": "cache",
                                     "sources": ans.sources},
                            metadata={"path": "cache", "confidence": ans.confidence})
                return ans

            # ③ 过滤检索 + ④ 生成
            k = top_k if top_k is not None else self.top_k
            with obs.observe(
                "rag.retrieve", run_type="retriever",
                inputs={"query": query, "top_k": k, "filter": filter},
                tags=["rag"],
            ) as rspan:
                results = self.store.search(query, top_k=k, filter=filter)
                contexts = [c for c, _ in results]
                sources = _dedupe_sources([_source_of(c) for c in contexts])
                rspan.update(outputs={"chunks": len(contexts),
                                      "sources": [s.get("file") for s in sources[:8]]},
                             metadata={"chunks": len(contexts)})
            answer = self._generate(query, contexts)

            confidence = "high" if contexts else "low"  # 没检索到就必须降级标注
            if not contexts:
                answer = answer or "资料不足，未在知识库中找到依据。"

            result = Answer(
                answer=answer,
                sources=sources,
                contexts=contexts,
                source="rag",
                confidence=confidence,
                elapsed_ms=_ms(started),
            )
            self._cache[key] = (time.time(), result)
            self._stats["rag"] += 1
            span.update(outputs={"answer": answer, "source": "rag",
                                 "confidence": confidence, "sources": sources},
                        metadata={"path": "rag", "confidence": confidence,
                                  "chunks": len(contexts)})
            return result

    def stats(self) -> dict:
        """
        【功能】返回各路径命中次数
        【返回】dict，如 {"faq": 10, "cache": 3, "rag": 7}
        【使用方法】
          s = pipeline.stats()
          total = sum(s.values())
          print(f"FAQ 拦截率 {s['faq'] / total:.0%}")
        """
        return dict(self._stats)

    def clear_cache(self) -> None:
        """
        【功能】清空内存缓存
        【使用方法】pipeline.clear_cache()   # 源文档更新后调用
        """
        self._cache.clear()


def _ms(started: float) -> float:
    """【功能】从 perf_counter 起点算到现在的毫秒数【使用方法】内部调用"""
    return round((time.perf_counter() - started) * 1000, 1)


def _cache_key(query: str, filter: dict | None, top_k: int | None = None) -> str:
    """
    【功能】生成缓存键
    【为什么这样写】filter/top_k 必须进 key：同一问题配不同过滤或条数是不同查询；
      顺序要固定（先排序再序列化），否则 dict 顺序不同会算出两个 key
    【使用方法】内部调用
    """
    raw = (
        normalize(query)
        + "|"
        + repr(sorted((filter or {}).items(), key=lambda kv: kv[0]))
        + f"|k={top_k if top_k is not None else ''}"
    )
    return hashlib.md5(raw.encode()).hexdigest()


def _dedupe_sources(refs: list[dict]) -> list[dict]:
    """
    【功能】出处去重并剔除空项
    【为什么这样写】同一文件同一章节多个 chunk 命中有很常见，
      全列出来会让用户看到一长串重复出处；空 file 更是无意义记录
    【使用方法】内部调用
    """
    seen, out = set(), []
    for ref in refs:
        key = (ref.get("file"), ref.get("page"), ref.get("section"))
        if key in seen or not ref.get("file"):
            continue
        seen.add(key)
        out.append({k: v for k, v in ref.items() if v not in (None, "")})
    return out
