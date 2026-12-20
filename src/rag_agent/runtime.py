"""常驻服务运行时：一次性加载索引/向量/FAQ/LLM，热加载新 release。

【为什么存在】原来每次提问都起子进程 + 解析 103MB JSON 向量缓存，
  多用户并发时内存和延迟都不可接受。这里把“加载一次、请求复用”的逻辑从 CLI 抽出来：
  - 支持版本目录：`<data>/releases/<ts>/` + `<data>/current` 软链（原子切换）
  - 启动只读 `index.jsonl` + `vectors.npz`（float32 矩阵，约 19MB）
  - 同时兼容旧的平铺目录（没有 current 时直接用 data 目录）
【功能】
  - resolve_release_dir(): 定位当前生效的 release 目录
  - build_runtime(): 组装 Pipeline / FAQ / 生成器 / 紧凑向量库
  - RagRuntime: ask/info/stats 的统一封装
【口径】
  - 缺少向量文件或存在缺失 chunk 时直接报错（fail-fast），不在请求时临时批量 embedding
  - 生成器/embedder 均可注入，测试不访问外部 API
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .embedder import CosineEmbedSim, DashScopeEmbedder, HashEmbedder
from .faq import FAQChecker, normalize
from .generator import QwenGenerator
from .pipeline import Answer, Pipeline
from .splitter import Chunk
from .vectordb import VectorStore
from .vectors import matrix_for_index, validate_vectors

ROOT = Path(__file__).resolve().parents[2]


def default_data_dir() -> Path:
    """【功能】rag-agent 数据根目录；可用 RAG_DATA_DIR 覆盖（测试/迁机器）"""
    env = os.environ.get("RAG_DATA_DIR")
    return Path(env) if env else ROOT / "data"


def resolve_release_dir(data_dir: str | Path | None = None) -> Path:
    """
    【功能】返回当前生效的数据目录
    【顺序】RAG_RELEASE_DIR 显式指定 → <data>/current 软链 → <data> 平铺目录（兼容旧部署）
    """
    if os.environ.get("RAG_RELEASE_DIR"):
        return Path(os.environ["RAG_RELEASE_DIR"])
    base = Path(data_dir) if data_dir else default_data_dir()
    cur = base / "current"
    if cur.exists():
        return cur.resolve()
    return base


def _faq_embed_fn(embedder, offline: bool):
    """【功能】FAQ 模糊匹配相似度函数：离线用重合字比例，生产走 embedding 余弦"""
    if offline:
        def sim(a: str, b: str) -> float:
            na, nb = normalize(a), normalize(b)
            if not na or not nb:
                return 0.0
            common = len(set(na) & set(nb))
            return common / max(len(set(na)), len(set(nb)))
        return sim
    return CosineEmbedSim(embedder.embed_batch)


def _read_manifest(release_dir: Path) -> dict:
    p = release_dir / "manifest.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@dataclass
class RagRuntime:
    """【功能】常驻服务的不可变运行时快照（热加载时整体替换）"""

    pipeline: Pipeline
    version: str
    release_dir: Path
    docs: int
    chunks: int
    vector_count: int
    dim: int
    index_mtime: float
    loaded_at: str

    def ask(self, question: str, filter: dict | None = None, top_k: int | None = None) -> Answer:
        """【功能】执行一次问答；内部走 Pipeline（含 FAQ / 缓存 / 检索 / 生成）"""
        return self.pipeline.ask(question, filter=filter, top_k=top_k)

    def info(self) -> dict:
        """【功能】健康信息（不含路径/密钥等敏感字段）"""
        return {
            "version": self.version,
            "docs": self.docs,
            "chunks": self.chunks,
            "vector_count": self.vector_count,
            "dim": self.dim,
            "vectors_ready": True,
            "index_mtime": self.index_mtime,
            "loaded_at": self.loaded_at,
        }

    def stats(self) -> dict:
        """【功能】各路径命中统计"""
        return self.pipeline.stats()


def build_runtime(
    release_dir: str | Path | None = None,
    *,
    data_dir: str | Path | None = None,
    offline: bool = False,
    dim: int = 1024,
    top_k: int = 5,
    faq_threshold: float = 0.9,
    generator=None,
    embedder=None,
    faq: FAQChecker | None = None,
) -> RagRuntime:
    """
    【功能】加载一个 release 目录，构建可直接服务的 RagRuntime
    【参数】
      release_dir: 指定 release 目录（默认按 resolve_release_dir()）
      data_dir: 数据根目录（含 faq.jsonl / current），测试可注入
      offline: 离线模式（不调 embedding/LLM，仅测试/演示）
      dim: 向量维度，默认 1024（与 vectors.npz 一致）
      top_k / faq_threshold: 检索条数与 FAQ 阈值
      generator / embedder / faq: 测试注入，避免真实 API
    【返回】RagRuntime
    【为什么 fail-fast】缺 vectors.npz 或缺任意 chunk 向量时直接抛错，
      上线/重载阶段就暴露问题，而不是让第一个用户请求超时
    """
    base = Path(data_dir) if data_dir else default_data_dir()
    rel = Path(release_dir) if release_dir else resolve_release_dir(base)
    index_path = rel / "index.jsonl"
    vectors_path = rel / "vectors.npz"
    if not index_path.exists():
        raise FileNotFoundError(f"缺少索引文件：{index_path}")
    if not vectors_path.exists():
        raise FileNotFoundError(
            f"缺少向量文件：{vectors_path}（先执行 python -m rag_agent.vectors from-cache ...）"
        )

    check = validate_vectors(index_path, vectors_path)
    if not check["ok"]:
        raise ValueError(f"vectors.npz 缺少 {len(check['missing'])} 个 chunk 向量，拒绝加载")

    matrix, rows, dim_actual = matrix_for_index(index_path, vectors_path)
    if dim_actual != dim:
        # 向量文件实际维度优先，避免环境变量写错导致矩阵乘法报错难查
        dim = dim_actual

    chunks = [
        Chunk(
            text=str(r.get("text") or ""),
            start=int(r.get("start") or 0),
            metadata=dict(r.get("metadata") or {}),
        )
        for r in rows
    ]

    if embedder is None:
        embedder = HashEmbedder(dim=dim) if offline else DashScopeEmbedder(dim=dim)

    store = VectorStore(embed_fn=embedder.embed)
    store.add_with_vectors(chunks, matrix)

    if faq is None:
        faq_path = rel / "faq.jsonl"
        if not faq_path.exists():
            faq_path = base / "faq.jsonl"
        faq = FAQChecker(faq_path, embed_fn=_faq_embed_fn(embedder, offline), threshold=faq_threshold)

    if generator is None:
        if offline:
            generator = lambda q, c: "（offline 模式不调用 LLM）"  # noqa: E731
        else:
            generator = QwenGenerator()

    pipeline = Pipeline(store=store, faq=faq, generate_fn=generator, top_k=top_k)
    manifest = _read_manifest(rel)
    docs = manifest.get("total_docs") or manifest.get("docs")
    if not docs:
        docs = len({c.metadata.get("source") for c in chunks if c.metadata.get("source")})
    version = str(manifest.get("version") or rel.name)
    return RagRuntime(
        pipeline=pipeline,
        version=version,
        release_dir=rel,
        docs=int(docs),
        chunks=len(chunks),
        vector_count=len(matrix),
        dim=dim,
        index_mtime=index_path.stat().st_mtime,
        loaded_at=datetime.now().isoformat(timespec="seconds"),
    )
