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
from .bm25 import BM25Index
from .faq import FAQChecker, normalize
from .graph import EntityGraph
from .rerank import rerank
from .splitter import Chunk
from .vectordb import VectorStore
from .verifier import strip_advice, verify_answer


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


def contexts_payload(contexts: Sequence[Chunk]) -> list[dict]:
    """
    【功能】把 contexts 序列化成可展示的引用段落，编号与 answer 里的 [n] 对齐
    【参数】contexts: 本次喂给 LLM 的 chunk（按相关度降序）
    【返回】list[dict]，每项 {"n","file","section","text"}
    【为什么这样写】answer 里的 [n] 是 build_prompt 用 enumerate(contexts, 1)
      生成的，所以 [n] 严格对应 contexts[n-1]。sources 是去重后的元数据，
      不含原文 text，无法支撑"点击跳转原文段落并高亮"；contexts 才带 text。
      这里把 text 一起序列化，前端拿到就能定位原文，不必再回索引查一次。
    """
    out: list[dict] = []
    for i, c in enumerate(contexts, 1):
        meta = c.metadata
        out.append({
            "n": i,
            "file": meta.get("source", ""),
            "section": meta.get("section", ""),
            "text": c.text,
        })
    return out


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
        *,
        bm25: BM25Index | None = None,
        use_hybrid: bool = True,
        recall_k: int = 20,
        rrf_k: int = 60,
        min_score: float = 0.0,
        graph: EntityGraph | None = None,
        use_rerank: bool = True,
        map_reduce: bool = False,
        map_reduce_min_chunks: int = 8,
        model_reranker=None,
    ):
        """
        【功能】组装流水线
        【参数】
          store: 向量库
          faq: 预设答案检查器
          generate_fn: (query, contexts) -> answer，生产用 QwenGenerator
          top_k: 检索返回条数
          cache_ttl: 缓存有效期（秒），默认 1 小时
          bm25: 可选 BM25 稀疏索引；与 use_hybrid 同时成立时启用混合召回
          recall_k: 混合召回时每路粗召回条数（默认 20），最终仍截断到 top_k
          rrf_k: RRF 融合常数（默认 60）
          min_score: 向量路最低余弦分阈值；<=0 表示不过滤（阈值校准前保持关闭）
          graph: 轻量实体图谱（代码/公司名解析过滤条件）
          use_rerank: 是否在召回后做强词项确定性重排
          map_reduce: 上下文很多时是否启用 map-reduce 生成
          map_reduce_min_chunks: 触发 map-reduce 的最少上下文条数
        【使用方法】
          Pipeline(store=store, faq=checker, generate_fn=QwenGenerator())
          Pipeline(store=store, faq=checker, generate_fn=QwenGenerator(), bm25=idx)
        """
        self.store = store
        self.faq = faq
        self._generate = generate_fn
        self.top_k = top_k
        self.cache_ttl = cache_ttl
        self.bm25 = bm25
        self.use_hybrid = bool(use_hybrid and bm25 is not None)
        self.recall_k = max(1, int(recall_k))
        self.rrf_k = max(1, int(rrf_k))
        self.min_score = float(min_score)
        self.graph = graph
        self.use_rerank = bool(use_rerank)
        self.map_reduce = bool(map_reduce)
        self.map_reduce_min_chunks = max(2, int(map_reduce_min_chunks))
        self.model_reranker = model_reranker
        self._cache: dict[str, tuple[float, Answer]] = {}
        self._stats = {"faq": 0, "cache": 0, "rag": 0}

    def retrieve(
        self,
        query: str,
        filter: dict | None = None,
        top_k: int | None = None,
    ) -> list[tuple[Chunk, float]]:
        """【功能】只做检索（不经过 FAQ/缓存/生成），供评估与上游复用"""
        results, _ = self.retrieve_detail(query, filter=filter, top_k=top_k)
        return results

    def retrieve_detail(
        self,
        query: str,
        filter: dict | None = None,
        top_k: int | None = None,
    ) -> tuple[list[tuple[Chunk, float]], dict]:
        """
        【功能】检索并返回诊断信息
        【返回】(results, info)
          results: list[(Chunk, score)]，混合模式下 score 为 RRF 融合分
          info: mode / dense_candidates / lexical_candidates / fused / min_score 等
        【为什么这样写】把“纯检索”从 Pipeline.ask 中拆出来：
          评估脚本能绕开 FAQ/缓存/生成直接量 Hit@k/MRR，同时与线上检索保持同一路径
        """
        k = self.top_k if top_k is None else int(top_k)
        if k <= 0:
            return [], {"mode": "hybrid" if self.use_hybrid else "dense", "fused": 0}

        # 轻量图谱解析：查询含代码/单一公司名且未显式指定公司时，补公司过滤
        effective_filter = filter
        entity_info: dict = {}
        if self.graph is not None:
            effective_filter, entity_info = self.graph.resolve_query(query, filter)

        if not self.use_hybrid or self.bm25 is None:
            dense = self.store.search_with_index(query, top_k=max(k, 1), filter=effective_filter)
            if self.min_score > 0:
                dense = [d for d in dense if d[2] >= self.min_score]
            results = [(chunk, score) for _, chunk, score in dense[:k]]
            if self.use_rerank:
                results = rerank(query, results, top_k=k)
            return results, {
                "mode": "dense",
                "dense_candidates": len(dense),
                "lexical_candidates": 0,
                "fused": len(results),
                "min_score": self.min_score,
                "rerank": self.use_rerank,
                "entity": entity_info or None,
            }

        allowed = self.store.filter_indices(effective_filter)
        if allowed is not None and not allowed:
            return [], {
                "mode": "hybrid",
                "dense_candidates": 0,
                "lexical_candidates": 0,
                "fused": 0,
                "min_score": self.min_score,
                "rrf_k": self.rrf_k,
                "recall_k": max(k, self.recall_k),
                "rerank": self.use_rerank,
                "entity": entity_info or None,
            }

        recall_k = max(k, self.recall_k)
        dense = self.store.search_with_index(query, top_k=recall_k, filter=effective_filter)
        if self.min_score > 0:
            dense = [d for d in dense if d[2] >= self.min_score]
        lexical = self.bm25.search(query, top_k=recall_k, allowed=allowed)
        fused_pairs = rrf_fuse(dense, lexical, rrf_k=self.rrf_k, top_k=recall_k)
        results = [(self.store.chunk_at(idx), score) for idx, score in fused_pairs]
        if self.use_rerank:
            results = rerank(query, results, top_k=recall_k)
        # 模型重排（如有）：对融合+确定性重排后的候选重新打分；失败 fail-open 保留原顺序
        model_reranked = False
        if self.model_reranker is not None and results:
            candidates = results[: max(recall_k, k)]
            reranked = self.model_reranker.rerank(query, candidates)
            if reranked:
                results = list(reranked)
                model_reranked = True
        results = results[:k]
        return results, {
            "mode": "hybrid",
            "dense_candidates": len(dense),
            "lexical_candidates": len(lexical),
            "fused": len(results),
            "min_score": self.min_score,
            "rrf_k": self.rrf_k,
            "recall_k": recall_k,
            "rerank": self.use_rerank,
            "model_rerank": model_reranked,
            "entity": entity_info or None,
        }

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
                    extra=dict(prev.extra or {}),
                )
                span.update(outputs={"answer": ans.answer, "source": "cache",
                                     "sources": ans.sources},
                            metadata={"path": "cache", "confidence": ans.confidence})
                return ans

            # ③ 过滤检索（混合召回/阈值） + ④ 生成
            k = top_k if top_k is not None else self.top_k
            with obs.observe(
                "rag.retrieve", run_type="retriever",
                inputs={"query": query, "top_k": k, "filter": filter},
                tags=["rag"],
            ) as rspan:
                results, rinfo = self.retrieve_detail(query, filter=filter, top_k=k)
                contexts = [c for c, _ in results]
                sources = _dedupe_sources([_source_of(c) for c in contexts])
                rspan.update(outputs={"chunks": len(contexts),
                                      "sources": [s.get("file") for s in sources[:8]],
                                      "retrieval": rinfo},
                             metadata={"chunks": len(contexts), **rinfo})
            verification: dict = {}
            used_map_reduce = False
            if contexts:
                if (
                    self.map_reduce
                    and len(contexts) >= self.map_reduce_min_chunks
                    and hasattr(self._generate, "generate_map_reduce")
                ):
                    answer = self._generate.generate_map_reduce(query, contexts)
                    used_map_reduce = True
                else:
                    answer = self._generate(query, contexts)
                answer, advice_hits = strip_advice(answer)
                verdict = verify_answer(answer, contexts)
                if advice_hits:
                    verdict["advice_filtered"] = advice_hits
                    verdict["ok"] = False
                    if "investment_advice" not in verdict["issues"]:
                        verdict["issues"].append("investment_advice")
                verification = verdict
                confidence = "high" if verdict["ok"] else "low"
            else:
                # 没检索到（或全部低于阈值）不调 LLM，直接降级拒答
                answer = "资料不足，未在知识库中找到依据。"
                confidence = "low"

            result = Answer(
                answer=answer,
                sources=sources,
                contexts=contexts,
                source="rag",
                confidence=confidence,
                elapsed_ms=_ms(started),
                extra={"retrieval": {**rinfo, "map_reduce": used_map_reduce},
                       "verification": verification},
            )
            self._cache[key] = (time.time(), result)
            self._stats["rag"] += 1
            span.update(outputs={"answer": answer, "source": "rag",
                                 "confidence": confidence, "sources": sources},
                        metadata={"path": "rag", "confidence": confidence,
                                  "chunks": len(contexts),
                                  "verification_ok": bool(verification.get("ok", True)),
                                  "verification_issues": verification.get("issues") or [],
                                  **rinfo})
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


def rrf_fuse(
    dense_results: Sequence[tuple[int, Chunk, float]],
    lexical_results: Sequence[tuple[int, float]],
    *,
    rrf_k: int = 60,
    top_k: int | None = None,
) -> list[tuple[int, float]]:
    """
    【功能】Reciprocal Rank Fusion：把向量召回与 BM25 召回按排名融合
    【参数】
      dense_results: [(idx, Chunk, dense_score)]（按 dense_score 降序）
      lexical_results: [(idx, bm25_score)]（按 bm25_score 降序）
      rrf_k: 融合常数，通常 60；越大两路排名差异影响越小
      top_k: 截断条数
    【返回】[(idx, rrf_score)]，按 rrf_score 降序；同分按下标升序，保证可复现
    【为什么用 RRF】向量余弦分与 BM25 分尺度完全不同，RRF 只看排名，
      无需归一化或调权重，是混合检索最稳的默认融合方式
    """
    kk = max(1, int(rrf_k))
    scores: dict[int, float] = {}
    for rank, item in enumerate(dense_results, 1):
        idx = int(item[0])
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (kk + rank)
    for rank, item in enumerate(lexical_results, 1):
        idx = int(item[0])
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (kk + rank)
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return ordered[:top_k] if top_k is not None else ordered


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
