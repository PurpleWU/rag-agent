"""轻量确定性重排序：强化证券代码/数字等“强词项”命中，不改动原融合顺序太多。

【为什么存在】向量/BM25/混合 RRF 在股票代码、精确数字这类 token 上仍可能被模板化
  同报告期文档淹没（评估集里 sz002142 曾排第 6）。这里在融合后用确定性规则做一次
  小幅重排：查询里的强词项（6 位代码、带小数的数字/百分比）若出现在候选 chunk 中，
  直接加分。零外部依赖、零延迟、可单测。
【功能】
  - strong_tokens(query): 提取代码/精确数字/百分比
  - rerank(query, results, top_k): 对 [(Chunk, score)] 重排并截断
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.request
from typing import Callable, Sequence
from urllib.parse import urlparse

from .splitter import Chunk

logger = logging.getLogger(__name__)
_DEFAULT_RERANK_MODEL = "gte-rerank"

_STRONG_RE = re.compile(r"(?:sh|sz|bj)\d{6}|\d+\.\d+%?|\d{4,6}%?|\d+%")
_CODE_RE = re.compile(r"^(?:sh|sz|bj)\d{6}$")
_DECIMAL_RE = re.compile(r"^\d+\.\d+%?$")


def strong_tokens(query: str) -> list[str]:
    """【功能】抽取查询中需要精确匹配的强词项（代码、年份/数字、小数、百分比）"""
    seen: list[str] = []
    for tok in _STRONG_RE.findall((query or "").lower()):
        if tok not in seen:
            seen.append(tok)
    return seen


def _token_weight(tok: str) -> float:
    """【功能】不同强词项权重：证券代码 > 小数/百分比 > 普通年份数字"""
    if _CODE_RE.match(tok):
        return 0.06
    if _DECIMAL_RE.match(tok):
        return 0.04
    return 0.02


def rerank(
    query: str,
    results: Sequence[tuple[Chunk, float]],
    *,
    top_k: int | None = None,
) -> list[tuple[Chunk, float]]:
    """
    【功能】基于强词项命中的确定性重排
    【参数】
      query: 用户问题
      results: [(Chunk, base_score)]，通常为 RRF 融合结果
      top_k: 截断条数
    【返回】按新分数降序；同分保持原相对顺序（稳定排序）
    【为什么可解释】每个强词项命中加分固定，便于在评估失败用例里复盘
    """
    if not results:
        return []
    tokens = strong_tokens(query)
    if not tokens:
        return list(results[:top_k] if top_k is not None else results)
    scored: list[tuple[float, int, Chunk]] = []
    for pos, (chunk, base) in enumerate(results):
        haystack = (chunk.text + " " + " ".join(str(v) for v in chunk.metadata.values())).lower()
        bonus = sum(_token_weight(tok) for tok in tokens if tok in haystack)
        scored.append((float(base) + bonus, pos, chunk))
    scored.sort(key=lambda x: (-x[0], x[1]))
    out = [(chunk, score) for score, _, chunk in scored]
    return out[:top_k] if top_k is not None else out


def _dashscope_root(base_url: str) -> str:
    """从 DashScope 兼容端点/私有 MaaS 地址剥离路径，得到 API 根地址。"""
    parsed = urlparse(base_url or "https://dashscope.aliyuncs.com")
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return "https://dashscope.aliyuncs.com"


class DashScopeReranker:
    """DashScope gte-rerank 模型重排（HTTP 调用，失败 fail-open 返回 None）。

    【为什么用 HTTP 而不是新增 SDK】DashScope rerank 端点是 REST 接口，
      标准库 urllib 足够，服务器不需要额外依赖。
    【契约】rerank() 成功返回按 relevance_score 降序的 [(Chunk, score)]；
      超时/报错/响应异常一律返回 None，由 Pipeline 保留确定性重排结果。
    """

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "",
        model: str = _DEFAULT_RERANK_MODEL,
        timeout: float = 8.0,
        transport: Callable[[str, dict, dict, float], dict] | None = None,
    ):
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY", "")
        # rerank 是独立的 REST 服务：DASHSCOPE_BASE_URL 可能指向私有 MaaS（不提供 rerank），
        # 因此默认用官方地址，可用 RAG_RERANK_BASE_URL 显式覆盖
        self.base_url = base_url or os.getenv("RAG_RERANK_BASE_URL", "https://dashscope.aliyuncs.com")
        self.model = model or _DEFAULT_RERANK_MODEL
        self.timeout = float(timeout)
        self._transport = transport or self._http_post
        self._cooldown_until = 0.0

    @classmethod
    def from_env(cls) -> "DashScopeReranker | None":
        """按环境变量构造：需显式设置 RAG_RERANK_MODEL 且存在 Key，否则返回 None。

        默认不开启：不同账号/工作空间的 Key 未必开通官方 gte-rerank（实测会 403），
        避免每次请求都白跑一次外部调用；确认可用后用环境变量显式启用。
        """
        model = os.getenv("RAG_RERANK_MODEL", "").strip()
        if not model or model.lower() in ("0", "off", "none", "false"):
            return None
        api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
        if not api_key:
            return None
        try:
            timeout = max(1.0, float(os.getenv("RAG_RERANK_TIMEOUT", "8")))
        except ValueError:
            timeout = 8.0
        return cls(api_key=api_key, model=model, timeout=timeout)

    @property
    def endpoint(self) -> str:
        return f"{_dashscope_root(self.base_url)}/api/v1/services/rerank/text-rerank/text-rerank"

    def _http_post(self, url: str, body: dict, headers: dict, timeout: float) -> dict:
        req = urllib.request.Request(
            url,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        ctx = None
        try:
            import ssl

            import certifi

            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:  # 无 certifi 时退回系统默认证书
            ctx = None
        kwargs = {"timeout": timeout}
        if ctx is not None:
            kwargs["context"] = ctx
        with urllib.request.urlopen(req, **kwargs) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("rerank 响应不是 JSON 对象")
        return data

    def rerank(
        self, query: str, results: Sequence[tuple[Chunk, float]]
    ) -> list[tuple[Chunk, float]] | None:
        """对候选结果做模型重排；任何异常返回 None（fail-open）。"""
        if not results:
            return []
        # 连续失败后进入冷却期，避免每次请求都付出失败调用的延迟
        if self._cooldown_until > __import__("time").time():
            return None
        docs = [c.text[:2000] for c, _ in results]
        body = {
            "model": self.model,
            "input": {"query": query, "documents": docs},
            "parameters": {"top_n": len(docs), "return_documents": False},
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        try:
            data = self._transport(self.endpoint, body, headers, self.timeout)
            rows = ((data.get("output") or {}).get("results")) or []
            scored: list[tuple[float, int, Chunk]] = []
            for row in rows:
                idx = int(row.get("index", -1))
                if 0 <= idx < len(results):
                    scored.append((float(row.get("relevance_score", 0.0)), idx, results[idx][0]))
            if not scored:
                raise ValueError("rerank 未返回有效结果")
            scored.sort(key=lambda x: (-x[0], x[1]))
            return [(chunk, score) for score, _, chunk in scored]
        except Exception as exc:  # noqa: BLE001 fail-open 不阻断问答
            try:
                cooldown = max(1.0, float(os.getenv("RAG_RERANK_COOLDOWN", "300")))
            except ValueError:
                cooldown = 300.0
            self._cooldown_until = __import__("time").time() + cooldown
            logger.warning("模型重排失败，回退确定性排序：%s", type(exc).__name__)
            return None
