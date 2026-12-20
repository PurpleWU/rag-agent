"""
【为什么存在】把 embedding 抽成可注入的 callable，让同一套业务代码能跑两种模式：
  生产用 DashScope 的真实向量，单测用本地确定性向量。
  若测试直接打真实 API，会又慢又因网络抖动变红，测试就失去"出红灯即代码有问题"的意义。
【功能】
  - HashEmbedder: 字符级 hash 向量，纯本地可复现，供单测使用
  - DashScopeEmbedder: 生产实现，调用 DashScope text-embedding-v3（OpenAI 兼容模式）
  - cosine(): 两个已归一化向量的余弦相似度
  - CosineEmbedSim: 把 embedding 函数包成 (text_a, text_b) -> 相似度，供 FAQ 模糊匹配用
【使用方法】
  from rag_agent.embedder import DashScopeEmbedder, HashEmbedder
  emb = DashScopeEmbedder()          # 读 .env 的 DASHSCOPE_API_KEY
  vec = emb.embed("营收是多少")       # → list[float]，长度 = dim，已归一化
  # 测试或离线调试：
  vec = HashEmbedder(dim=64).embed("营收是多少")
"""

from __future__ import annotations

import hashlib
import math
import os
from typing import Sequence

_DEFAULT_MODEL = "text-embedding-v3"
_DEFAULT_DIM = 1024


class HashEmbedder:
    """
    【功能】字符级 hash 向量，纯本地、可复现，专供单测
    【为什么这样写】测试只需"同词比异词更近"这一层性质就够；
      追求语义质量反而会引入外部依赖，让测试不可控
    【使用方法】
      emb = HashEmbedder(dim=64)
      v1, v2 = emb.embed("营收"), emb.embed("营收")
      # v1 == v2；与 emb.embed("风险") 的余弦明显更低
    """

    def __init__(self, dim: int = 64):
        """
        【功能】初始化 hash 向量维度
        【参数】dim: 向量维度，测试里常用 16~128 以加快速度
        【使用方法】HashEmbedder(dim=64)
        """
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        """
        【功能】把文本映射成 dim 维向量
        【参数】text: 任意文本
        【返回】list[float]，已 L2 归一化，可直接用点积算余弦
        【使用方法】vector = HashEmbedder().embed("营收")
        """
        vec = [0.0] * self.dim
        for ch in text:
            h = hashlib.md5(ch.encode()).digest()
            idx = int.from_bytes(h[:4], "big") % self.dim
            sign = 1.0 if h[4] % 2 == 0 else -1.0  # 符号抖动，减少不同字撞桶后的干扰
            vec[idx] += sign
        return _normalize(vec)

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """【功能】批量版 embed，与 DashScopeEmbedder 接口保持一致，便于直接替换"""
        return [self.embed(t) for t in texts]


class DashScopeEmbedder:
    """
    【功能】生产用 embedding：DashScope text-embedding-v3
    【为什么这样写】复用现有通义千问账号，无需另开向量服务；
      走 OpenAI 兼容端点，SDK 可复用
    【使用方法】
      emb = DashScopeEmbedder()                       # 读环境变量
      emb = DashScopeEmbedder(api_key="k", dim=1024)  # 显式指定
      vectors = emb.embed_batch(["营收", "净利润"])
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
        """
        【功能】初始化客户端
        【参数】
          api_key: 不传则读环境变量 DASHSCOPE_API_KEY
          base_url: 不传则读 DASHSCOPE_BASE_URL，缺省用官方兼容端点
          model: embedding 模型名，默认 text-embedding-v3
          dim: 向量维度，默认 1024
          batch_size: 单次请求条数，DashScope 上限 10，不要调大
          client: 注入已构造的 OpenAI 客户端（测试用）
        【使用方法】
          DashScopeEmbedder()
        【为什么这样写】私有 MaaS 端点以 /api/v1 结尾时 SDK 不认，
          必须替换成 /compatible-mode/v1，这一步在构造时就做掉，避免每次都踩
        """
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
        try:
            timeout = max(5.0, float(os.getenv("RAG_EMBED_TIMEOUT", "20")))
        except ValueError:
            timeout = 20.0
        try:
            max_retries = max(0, int(os.getenv("RAG_EMBED_MAX_RETRIES", "1")))
        except ValueError:
            max_retries = 1
        try:
            self._client = OpenAI(
                api_key=api_key,
                base_url=base_url.replace("/api/v1", "/compatible-mode/v1"),
                timeout=timeout,
                max_retries=max_retries,
            )
        except TypeError:  # 兼容测试/旧版注入的 OpenAI 包装器不接受 timeout 参数
            self._client = OpenAI(
                api_key=api_key, base_url=base_url.replace("/api/v1", "/compatible-mode/v1")
            )

    def embed(self, text: str) -> list[float]:
        """【功能】单条文本转向量，内部走 embed_batch"""
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """
        【功能】批量转向量，自动按 batch_size 分批
        【参数】texts: 文本序列
        【返回】list[list[float]]，顺序与入参严格一致
        【使用方法】
          vectors = emb.embed_batch(["营收", "净利润"])
        【为什么这样写】响应里的 data 不保证有序，必须按 index 重排，
          否则向量与文本会错配，检索结果全乱
        """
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
    """【功能】L2 归一化；零向量用 1.0 兜底避免除零"""
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """
    【功能】两个已归一化向量的余弦相似度
    【参数】a, b: 同维度、已归一化的向量
    【返回】float，范围 [-1, 1]
    【使用方法】cosine(emb.embed("a"), emb.embed("b"))
    """
    return sum(x * y for x, y in zip(a, b))


class CosineEmbedSim:
    """
    【功能】把 embedding 函数包装成 (text_a, text_b) -> 相似度
    【为什么这样写】FAQChecker 不需要知道向量怎么算，只要一个相似度函数；
      这样测试可以直接注入固定分数，精确控制模糊匹配阈值的行为
    【使用方法】
      sim = CosineEmbedSim(DashScopeEmbedder().embed_batch)
      sim("茅台营收", "贵州茅台2024年营收是多少")  # → 0.72
    """

    def __init__(self, embed_batch):
        """
        【功能】包装一个批量 embedding 函数
        【参数】embed_batch: Sequence[str] -> list[list[float]]
        【使用方法】CosineEmbedSim(DashScopeEmbedder().embed_batch)
        """
        self._embed_batch = embed_batch

    def __call__(self, a: str, b: str) -> float:
        """
        【功能】计算两段文本的余弦相似度
        【参数】a, b: 待比较文本
        【返回】float，0~1（同义问法通常在 0.9 以上）
        【使用方法】sim("茅台营收", "贵州茅台2024年营收是多少")
        """
        va, vb = self._embed_batch([a, b])
        return cosine(va, vb)
