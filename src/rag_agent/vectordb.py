"""
【为什么存在】提供带元数据预过滤的向量检索，是整套系统最直接的性能杠杆。
  过滤放在相似度计算之前，意味着算力只花在候选子集上：
  过滤掉 80% 就省掉 80% 的计算，而结果与"全量检索后再过滤"完全等价。
  用纯内存实现而非 FAISS，是为了让每个方法都能被单测精确验证；
  真实数据量上来后再替换，接口不变。
【功能】
  - VectorStore.add(): chunk 入库，同时算出向量与深拷贝元数据
  - VectorStore.search(): 先按 filter 缩小候选集，再算余弦并排序取 top_k
  - VectorStore.search_with_index(): 同 search，但同时返回库内下标，供混合召回与 BM25 融合
  - VectorStore.filter_indices(): 返回满足元数据过滤的下标集合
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

import numpy as np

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
        # 用 float32 矩阵存向量：4543×1024 约 19MB，避免 100MB+ 的 Python float 列表
        self._matrix: np.ndarray | None = None
        self._chunks: list[Chunk] = []

    @property
    def size(self) -> int:
        """【功能】当前库内 chunk 数量，日志与测试断言常用"""
        return len(self._chunks)

    def chunk_at(self, index: int) -> Chunk:
        """【功能】按库内下标取 chunk（混合召回按 index 融合后需要回查原文）"""
        return self._chunks[index]

    def filter_indices(self, filter: dict | None) -> set[int] | None:
        """
        【功能】返回满足元数据过滤条件的 chunk 下标集合
        【返回】filter 为空时返回 None（表示不过滤，避免复制全量下标集合）
        【为什么这样写】混合召回里 BM25 与向量必须用同一套过滤语义（AND/OR）
        """
        if not filter:
            return None
        return {i for i, c in enumerate(self._chunks) if _matches(c.metadata, filter)}

    def add(self, chunks: Iterable[Chunk]) -> None:
        """
        【功能】批量入库，同时计算每个 chunk 的向量
        【参数】chunks: Chunk 可迭代对象
        【使用方法】store.add(split_text(text))
        【为什么这样写】metadata 必须深拷贝：
          调用方事后修改原 chunk 的 metadata，不应影响已入库的数据
        """
        new_chunks: list[Chunk] = []
        new_vecs: list[np.ndarray] = []
        for c in chunks:
            new_chunks.append(
                Chunk(text=c.text, start=c.start, metadata=copy.deepcopy(c.metadata))
            )
            new_vecs.append(np.asarray(self._embed(c.text), dtype=np.float32))
        self._append(new_chunks, new_vecs)

    def add_with_vectors(self, chunks: Iterable[Chunk], vectors: np.ndarray) -> None:
        """
        【功能】直接注入已算好的向量矩阵（常驻服务从 vectors.npz 加载时用，避免重算/调 API）
        【参数】
          chunks: Chunk 可迭代对象（顺序必须与 vectors 行顺序一致）
          vectors: shape=(n, dim) 的二维数组
        【为什么这样写】离线预计算的向量要原样复用；同时仍然深拷贝 metadata，
          保证后面调用方改 chunk 不会污染库内数据
        """
        vec = np.asarray(vectors, dtype=np.float32)
        if vec.ndim != 2:
            raise ValueError("vectors 必须是二维矩阵")
        new_chunks = [
            Chunk(text=c.text, start=c.start, metadata=copy.deepcopy(c.metadata))
            for c in chunks
        ]
        if len(new_chunks) != vec.shape[0]:
            raise ValueError(f"chunks 数量 {len(new_chunks)} 与向量行数 {vec.shape[0]} 不一致")
        new_vecs = [vec[i] for i in range(vec.shape[0])]
        self._append(new_chunks, new_vecs)

    def _append(self, new_chunks: list[Chunk], new_vecs: list[np.ndarray]) -> None:
        """【功能】把一批 chunk 与向量追加到内存库（内部统一入口）"""
        if not new_chunks:
            return
        self._chunks.extend(new_chunks)
        arr = np.stack(new_vecs, axis=0).astype(np.float32, copy=False)
        if self._matrix is None:
            self._matrix = arr
        else:
            self._matrix = np.concatenate([self._matrix, arr], axis=0)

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
        【为什么这样写】先用 filter 选行再做一次矩阵乘法：
          不匹配的 chunk 连余弦都不用算；内存也从 Python float 列表降到 float32 矩阵
        """
        indexed = self.search_with_index(query, top_k=top_k, filter=filter)
        return [(chunk, score) for _, chunk, score in indexed]

    def search_with_index(
        self,
        query: str,
        top_k: int = 20,
        filter: dict | None = None,
    ) -> list[tuple[int, Chunk, float]]:
        """
        【功能】同 search，但额外返回 chunk 在库内的全局下标
        【返回】list[(idx, Chunk, score)]，按 score 降序
        【为什么这样写】混合召回要把向量结果与 BM25 结果按同一下标做 RRF 融合；
          BM25 的下标与入库顺序（index.jsonl 行序）一一对应
        """
        if not self._chunks or self._matrix is None or top_k <= 0:
            return []

        idxs = self.filter_indices(filter)
        if idxs is not None and not idxs:
            return []

        qvec = np.asarray(self._embed(query), dtype=np.float32)
        if idxs is not None:
            cand_indices = sorted(idxs)
            mat = self._matrix[cand_indices]
            cand_chunks = [self._chunks[i] for i in cand_indices]
        else:
            cand_indices = None
            mat = self._matrix
            cand_chunks = self._chunks

        if mat.shape[1] != qvec.shape[0]:
            raise ValueError(f"向量维度不一致：库 {mat.shape[1]} vs 查询 {qvec.shape[0]}")
        denom = np.linalg.norm(mat, axis=1) * float(np.linalg.norm(qvec))
        scores = np.zeros(mat.shape[0], dtype=np.float32)
        np.divide(mat @ qvec, denom, out=scores, where=denom > 0)
        # 用 Python sorted 保留稳定排序，分数相同时按入库顺序，结果可复现
        order = sorted(range(len(cand_chunks)), key=lambda i: float(scores[i]), reverse=True)
        out: list[tuple[int, Chunk, float]] = []
        for i in order[:top_k]:
            global_idx = cand_indices[i] if cand_indices is not None else i
            out.append((global_idx, cand_chunks[i], float(scores[i])))
        return out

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
