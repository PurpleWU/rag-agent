"""Embedding 实现。

生产用 DashScope ``text-embedding-v3``（OpenAI 兼容模式），
另提供确定性的 ``HashEmbedder`` 供单测使用——测试不应依赖网络，
也不能因为外部服务抖动而红。
"""

from __future__ import annotations

import hashlib
import math
import os
from typing import Sequence

_DEFAULT_MODEL = "text-embedding-v3"
_DEFAULT_DIM = 1024


class HashEmbedder:
    """字符级 hash 向量，纯本地、可复现。

    故意保持极简：只需在"同词应比异词更近"这一层性质上正确即可支撑单测。
    """

    def __init__(self, dim: int = 64):
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for ch in text:
            h = hashlib.md5(ch.encode()).digest()
            idx = int.from_bytes(h[:4], "big") % self.dim
            sign = 1.0 if h[4] % 2 == 0 else -1.0
            vec[idx] += sign
        return _normalize(vec)

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class DashScopeEmbedder:
    """DashScope text-embedding-v3，走 OpenAI 兼容端点。

    base_url 里若带私有 MaaS 路径（``/api/v1``），要换成 ``/compatible-mode/v1``，
    否则 SDK 不认（踩过的坑）。
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = _DEFAULT_MODEL,
        dim: int = _DEFAULT_DIM,
        batch_size: int = 10,
        client=None,
    ):
        self.model = model
        self.dim = dim
        self.batch_size = batch_size
        if client is not None:
            self._client = client
            return

        from openai import OpenAI

        api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        base_url = base_url or os.getenv(
            "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        if not api_key:
            raise ValueError("缺少 DASHSCOPE_API_KEY")
        self._client = OpenAI(
            api_key=api_key, base_url=base_url.replace("/api/v1", "/compatible-mode/v1")
        )

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = list(texts[i : i + self.batch_size])
            resp = self._client.embeddings.create(
                model=self.model, input=batch, dimensions=self.dim, encoding_format="float"
            )
            ordered = sorted(resp.data, key=lambda d: d.index)
            out.extend([list(d.embedding) for d in ordered])
        return out


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """两个已归一化向量的余弦相似度。"""
    return sum(x * y for x, y in zip(a, b))


class CosineEmbedSim:
    """把 embedding 函数包装成 ``(text_a, text_b) -> 相似度``，供 FAQ 模糊匹配使用。"""

    def __init__(self, embed_batch):
        self._embed_batch = embed_batch

    def __call__(self, a: str, b: str) -> float:
        va, vb = self._embed_batch([a, b])
        return cosine(va, vb)

