"""问询编排：FAQ 直出 → 缓存 → 元数据过滤检索 → 生成。

顺序有讲究（spec 2.4 / 第六章）：
- 缓存放在 FAQ 之后，因为缓存更便宜且不需要人工维护；
- FAQ 放最前面，命中就彻底绕开检索和 LLM，这是唯一能做到"零 token 且答案确定"的路径。
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .faq import FAQChecker, normalize
from .splitter import Chunk
from .vectordb import VectorStore


@dataclass
class Answer:
    """统一返回结构。sources 为空即表示没有检索到依据。"""

    answer: str
    sources: list[dict]
    contexts: list[Chunk]
    source: str  # faq / cache / rag
    confidence: str = "high"
    elapsed_ms: float = 0.0
    extra: dict = field(default_factory=dict)


def _source_of(chunk: Chunk) -> dict:
    meta = chunk.metadata
    ref = {"file": meta.get("source", ""), "page": meta.get("page", "")}
    if meta.get("section"):
        ref["section"] = meta["section"]
    return ref


class Pipeline:
    """把各组件串成一条问答流水线，所有外部依赖都可注入。"""

    def __init__(
        self,
        store: VectorStore,
        faq: FAQChecker,
        generate_fn: Callable[[str, Sequence[Chunk]], str],
        top_k: int = 5,
        cache_ttl: int = 3600,
    ):
        self.store = store
        self.faq = faq
        self._generate = generate_fn
        self.top_k = top_k
        self.cache_ttl = cache_ttl
        self._cache: dict[str, tuple[float, Answer]] = {}
        self._stats = {"faq": 0, "cache": 0, "rag": 0}

    def ask(self, query: str, filter: dict | None = None, entities: dict | None = None) -> Answer:
        """回答一个问题。

        Args:
            query: 用户问题
            filter: 元数据过滤条件，如 ``{"company": "贵州茅台"}``
            entities: 模板填充所需的实体，如 ``{"company": "...", "year2": "2024"}``
        """
        started = time.perf_counter()

        faq_hit = self.faq.check(query, entities=entities)
        if faq_hit:
            self._stats["faq"] += 1
            return Answer(
                answer=faq_hit["answer"],
                sources=list(faq_hit["sources"]),
                contexts=[],
                source="faq",
                elapsed_ms=_ms(started),
                extra={"match_type": faq_hit["match_type"]},
            )

        key = _cache_key(query, filter)
        cached = self._cache.get(key)
        if cached and time.time() - cached[0] < self.cache_ttl:
            self._stats["cache"] += 1
            prev = cached[1]
            return Answer(
                answer=prev.answer,
                sources=prev.sources,
                contexts=prev.contexts,
                source="cache",
                confidence=prev.confidence,
                elapsed_ms=_ms(started),
            )

        results = self.store.search(query, top_k=self.top_k, filter=filter)
        contexts = [c for c, _ in results]
        sources = _dedupe_sources([_source_of(c) for c in contexts])
        answer = self._generate(query, contexts)

        confidence = "high" if contexts else "low"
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
        return result

    def stats(self) -> dict:
        """各路径命中次数，用来量化 FAQ 拦截率与缓存命中率。"""
        return dict(self._stats)

    def clear_cache(self) -> None:
        self._cache.clear()


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def _cache_key(query: str, filter: dict | None) -> str:
    raw = normalize(query) + "|" + repr(sorted((filter or {}).items(), key=lambda kv: kv[0]))
    return hashlib.md5(raw.encode()).hexdigest()


def _dedupe_sources(refs: list[dict]) -> list[dict]:
    seen, out = set(), []
    for ref in refs:
        key = (ref.get("file"), ref.get("page"), ref.get("section"))
        if key in seen or not ref.get("file"):
            continue
        seen.add(key)
        out.append({k: v for k, v in ref.items() if v not in (None, "")})
    return out
