"""
【为什么存在】提供带元数据预过滤的向量检索，是整套系统最直接的性能杠杆。
  过滤放在相似度计算之前，意味着算力只花在候选子集上：
  过滤掉 80% 就省掉 80% 的计算，而结果与"全量检索后再过滤"完全等价。
  用纯内存实现而非 FAISS，是为了让每个方法都能被单测精确验证；
  真实数据量上来后再替换，接口不变。
【功能】
  - VectorStore.add(): chunk 入库，同时算出向量与深拷贝元数据
  - VectorStore.search(): 先按 filter 缩小候选集，再算余弦并排序取 top_k
  - VectorStore.metadata_values(): 列出某字段的全部取值，供构建过滤下拉选项
【使用方法】
  from rag_agent.vectordb import VectorStore
  from rag_agent.embedder import HashEmbedder

  store = VectorStore(embed_fn=HashEmbedder(dim=64).embed)
  store.add(chunks)
  results = store.search("营收", top_k=5, filter={"company": "贵州茅台"})
  # 返回 [(Chunk, score), ...]，score 降序
"""

from __future__ import annotations

import copy
from typing import Callable, Iterable, Sequence

from .embedder import cosine
from .splitter import Chunk


class VectorStore:
    """
    【功能】内存向量库：存向量与 chunk，支持带元数据过滤的相似度检索
    【为什么这样写】单机、数据量在万级时，纯 Python 足够；
      换来的是零依赖、可精确单测，以及 filter 语义完全可控
    【使用方法】
      store = VectorStore(embed_fn=emb.embed)
      store.add(chunks)
      store.search("营收", top_k=5)
    """

    def __init__(self, embed_fn: Callable[[str], Sequence[float]]):
        """
        【功能】初始化空库
        【参数】embed_fn: text -> 向量，注入以便测试和替换实现
        【使用方法】VectorStore(embed_fn=HashEmbedder(dim=64).embed)
        """
        self._embed = embed_fn
        self._vectors: list[list[float]] = []
        self._chunks: list[Chunk] = []

    @property
    def size(self) -> int:
        """【功能】当前库内 chunk 数量，日志与测试断言常用"""
        return len(self._chunks)

    def add(self, chunks: Iterable[Chunk]) -> None:
        """
        【功能】批量入库，同时计算每个 chunk 的向量
        【参数】chunks: Chunk 可迭代对象
        【使用方法】store.add(split_text(text))
        【为什么这样写】metadata 必须深拷贝：
          调用方事后修改原 chunk 的 metadata，不应影响已入库的数据
        """
        for c in chunks:
            self._chunks.append(
                Chunk(text=c.text, start=c.start, metadata=copy.deepcopy(c.metadata))
            )
            self._vectors.append(list(self._embed(c.text)))

    def search(
        self,
        query: str,
        top_k: int = 20,
        filter: dict | None = None,
    ) -> list[tuple[Chunk, float]]:
        """
        【功能】带元数据过滤的相似度检索
        【参数】
          query: 用户问题
          top_k: 返回条数上限
          filter: 元数据过滤条件，如 {"company": "贵州茅台", "year": "2024"}
                  value 为 list/tuple/set 时按"任一命中"处理（OR）
        【返回】list[(Chunk, score)]，按 score 降序；空库或 top_k<=0 返回 []
        【使用方法】
          store.search("营收", top_k=5, filter={"company": ["贵州茅台", "宁德时代"]})
        【为什么这样写】continue 放在算向量之前，是本项目的核心优化：
          不匹配的 chunk 连余弦都不用算
        """
        if not self._chunks or top_k <= 0:
            return []

        qvec = self._embed(query)
        scored: list[tuple[Chunk, float]] = []
        for chunk, vec in zip(self._chunks, self._vectors):
            if filter and not _matches(chunk.metadata, filter):
                continue  # 先过滤：不匹配的连向量都不用算
            scored.append((chunk, cosine(qvec, vec)))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    def metadata_values(self, field: str) -> set:
        """
        【功能】列出某元数据字段在库里的全部取值
        【参数】field: 字段名，如 "company"
        【返回】set；不存在的字段或空值会被跳过
        【使用方法】store.metadata_values("company")  # → {"贵州茅台", "宁德时代"}
        """
        return {c.metadata[field] for c in self._chunks if c.metadata.get(field) is not None}


def _matches(metadata: dict, filter: dict) -> bool:
    """
    【功能】判断元数据是否满足过滤条件
    【为什么这样写】多个字段之间是 AND（同时满足），
      单个字段给列表时是 OR（命中任一即可）——符合"公司选了多家"的直觉
    【使用方法】内部调用，无需直接使用
    """
    for key, expected in filter.items():
        actual = metadata.get(key)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True
