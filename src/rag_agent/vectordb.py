"""向量库：内存索引 + 元数据预过滤。

先按 filter 缩小候选集，再算相似度——这是 spec 2.5.1 的核心优化，
准确率不变但计算量随过滤比例线性下降。
"""

from __future__ import annotations

import copy
from typing import Callable, Iterable, Sequence

from .embedder import cosine
from .splitter import Chunk


class VectorStore:
    """极简内存向量库，为可测试性和可读性优先于吞吐量。"""

    def __init__(self, embed_fn: Callable[[str], Sequence[float]]):
        self._embed = embed_fn
        self._vectors: list[list[float]] = []
        self._chunks: list[Chunk] = []

    @property
    def size(self) -> int:
        return len(self._chunks)

    def add(self, chunks: Iterable[Chunk]) -> None:
        """入库。metadata 深拷贝，避免调用方事后改动影响索引。"""
        for c in chunks:
            self._chunks.append(Chunk(text=c.text, start=c.start, metadata=copy.deepcopy(c.metadata)))
            self._vectors.append(list(self._embed(c.text)))

    def search(
        self,
        query: str,
        top_k: int = 20,
        filter: dict | None = None,
    ) -> list[tuple[Chunk, float]]:
        """带元数据过滤的相似度检索。

        filter 的 value 为 list/tuple/set 时按"任一命中"处理（OR）。
        """
        if not self._chunks or top_k <= 0:
            return []

        qvec = self._embed(query)
        scored: list[tuple[Chunk, float]] = []
        for chunk, vec in zip(self._chunks, self._vectors):
            if filter and not _matches(chunk.metadata, filter):
                continue
            scored.append((chunk, cosine(qvec, vec)))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    def metadata_values(self, field: str) -> set:
        """某元数据字段的全部取值，便于构建 filter 选项。"""
        return {c.metadata[field] for c in self._chunks if c.metadata.get(field) is not None}


def _matches(metadata: dict, filter: dict) -> bool:
    for key, expected in filter.items():
        actual = metadata.get(key)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True
