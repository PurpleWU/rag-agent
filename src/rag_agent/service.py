"""rag-agent 常驻 HTTP 服务（FastAPI + uvicorn）。

【为什么存在】原来 qframe 每次研报问答都起一个 rag-agent 子进程，重新解析 103MB JSON 向量缓存；
  多用户并发时内存/延迟不可控。常驻服务把索引、向量、FAQ、LLM 客户端只加载一次，
  请求内只做：FAQ 直出 → 同问缓存/合并 → 问题 embedding → 内存向量检索 → 生成。
【功能】
  - GET  /health        健康信息（版本、文档数、chunk 数、向量是否就绪）
  - POST /ask           统一问答（保持原 CLI --json 契约）
  - GET  /stats         流水线命中统计 + 缓存/并发状态（需内部 token）
  - POST /admin/reload  重新加载 current 指向的新 release（需内部 token，原子替换）
【安全/并发】
  - 只监听 127.0.0.1；配置 QF_RAG_TOKEN 时校验 X-Internal-Token
  - 全局并发信号量（默认 8，满则 429 BUSY）；同问 single-flight + 内存缓存
  - 错误统一 {ok:false, code, message}，不把内部异常/密钥/路径返回给上游
【使用方法】
  uvicorn rag_agent.service:app --host 127.0.0.1 --port 8770 --workers 1
  环境变量：RAG_DATA_DIR / QF_RAG_TOKEN / RAG_MAX_CONCURRENCY / RAG_ASK_TIMEOUT
            RAG_CACHE_TTL / RAG_CACHE_SIZE / QF_RAG_OFFLINE
            RAG_HYBRID（默认 1）/ RAG_RECALL_K（默认 20）/ RAG_RRF_K（默认 60）
            RAG_MIN_SCORE（默认 0，向量路最低余弦分阈值）
            RAG_GRAPH（默认 1）/ RAG_RERANK（默认 1）/ RAG_MAP_REDUCE（默认 0）
            RAG_MODEL_RERANK（默认 1，有 DASHSCOPE_API_KEY 时启用 gte-rerank）
            RAG_RERANK_MODEL（默认 gte-rerank，off 可禁用）
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import hmac
import json
import logging
import os
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI, Header
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import observability as obs
from .cli import load_env
from .pipeline import contexts_payload
from .runtime import RagRuntime, build_runtime

logger = logging.getLogger("rag_agent.service")


class ApiError(Exception):
    """【功能】服务内部统一错误：携带 HTTP 状态、稳定错误码与面向用户的短消息"""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class AskRequest(BaseModel):
    """【功能】/ask 入参；question 上限 200 字与 qframe 前端一致"""

    question: str = Field(..., min_length=1, max_length=200)
    company: str = Field("", max_length=50)
    year: str = Field("", max_length=10)
    doc_type: str = Field("", max_length=40)
    top_k: int | None = Field(None, ge=1, le=20)


def _require_token(x_internal_token: str | None = Header(default=None, alias="X-Internal-Token")) -> None:
    """
    【功能】内部鉴权：配置了 QF_RAG_TOKEN 才强制校验（生产必须配置）
    【为什么允许为空】本地测试/单机联调方便；生产 systemd 环境里一定设置 token
    """
    expected = os.environ.get("QF_RAG_TOKEN", "")
    if expected and not hmac.compare_digest(x_internal_token or "", expected):
        raise ApiError(401, "UNAUTHORIZED", "内部鉴权失败")


def _answer_payload(ans) -> dict:
    """【功能】Pipeline Answer → 与 CLI --json 完全一致的返回结构"""
    return {
        "ok": True,
        "answer": ans.answer,
        "source": ans.source,
        "confidence": ans.confidence,
        "elapsed_ms": round(float(ans.elapsed_ms), 1),
        "sources": ans.sources,
        "contexts": contexts_payload(ans.contexts),
        "extra": dict(ans.extra or {}),
    }


def _cache_key(q: str, company: str, year: str, doc_type: str, top_k: int | None) -> str:
    """【功能】服务层缓存/合并键；包含全部过滤条件，避免不同查询串结果"""
    raw = json.dumps([q.strip(), company, year, doc_type, top_k], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _trace_payload(payload: dict) -> dict:
    """【功能】上报 LangSmith 的输出只留关键字段，避免重复/超长内容"""
    return {
        "answer": payload.get("answer"),
        "source": payload.get("source"),
        "confidence": payload.get("confidence"),
        "elapsed_ms": payload.get("elapsed_ms"),
        "sources": (payload.get("sources") or [])[:8],
        "retrieval": (payload.get("extra") or {}).get("retrieval"),
    }


def create_app(
    runtime_factory: Callable[[], RagRuntime] | None = None,
    env_loader: Callable[[], None] | None = None,
) -> FastAPI:
    """
    【功能】构造 FastAPI 应用；工厂/环境加载可注入，便于单测用假 runtime
    【参数】
      runtime_factory: 返回 RagRuntime 的函数，默认 build_runtime
      env_loader: 启动时加载 .env，默认 cli.load_env
    """
    factory = runtime_factory or build_runtime
    loader = env_loader or load_env

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        loader()
        # 启动即加载并校验；失败直接让服务起不来，而不是首请求才 500
        rt = await asyncio.to_thread(factory)
        app.state.runtime = rt
        app.state.runtime_factory = factory
        app.state.sem = asyncio.Semaphore(int(os.environ.get("RAG_MAX_CONCURRENCY", "8")))
        app.state.cache = OrderedDict()  # key -> (expire_ts, payload)
        app.state.inflight = {}  # key -> Future[(ok, payload_or_error_tuple)]
        app.state.reload_lock = asyncio.Lock()
        logger.info("rag-agent service ready version=%s chunks=%s", rt.version, rt.chunks)
        try:
            yield
        finally:
            obs.flush()

    app = FastAPI(title="rag-agent service", version="0.2.0", lifespan=lifespan)

    @app.exception_handler(ApiError)
    async def _api_error(_request, exc: ApiError):
        return JSONResponse(
            status_code=exc.status,
            content={"ok": False, "code": exc.code, "message": exc.message},
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_request, exc: RequestValidationError):
        # 不把 pydantic 内部报错细节透给上游
        return JSONResponse(
            status_code=400,
            content={"ok": False, "code": "BAD_REQUEST", "message": "请求参数不合法"},
        )

    @app.get("/health")
    async def health():
        rt: RagRuntime = app.state.runtime
        return {"ok": True, **rt.info(), "tracing": obs.status()}

    @app.post("/ask")
    async def ask(
        req: AskRequest,
        x_internal_token: str | None = Header(default=None, alias="X-Internal-Token"),
        x_trace_user: str | None = Header(default=None, alias="X-Trace-User"),
    ):
        _require_token(x_internal_token)

        q = req.question.strip()
        if not q:
            raise ApiError(400, "BAD_REQUEST", "问题不能为空")
        company = (req.company or "").strip()
        year = (req.year or "").strip()
        doc_type = (req.doc_type or "").strip()
        filt: dict[str, str] = {}
        if company:
            filt["company"] = company
        if year:
            filt["year"] = year
        if doc_type:
            filt["doc_type"] = doc_type

        rt: RagRuntime = app.state.runtime
        started = time.perf_counter()
        key = _cache_key(q, company, year, doc_type, req.top_k)
        ttl = max(1.0, float(os.environ.get("RAG_CACHE_TTL", "600")))
        max_size = max(1, int(os.environ.get("RAG_CACHE_SIZE", "200")))
        now = time.time()

        with obs.observe(
            "rag.ask", run_type="chain",
            inputs={"question": q, "filter": filt, "top_k": req.top_k},
            metadata={"version": rt.version, "docs": rt.docs, "chunks": rt.chunks},
            user_id=(x_trace_user or "").strip() or None,
            tags=["rag", "service"],
        ) as span:
            # ① 服务层同问缓存（比 Pipeline 自带缓存更靠前，能省掉线程/检索开销）
            cached = app.state.cache.get(key)
            if cached and cached[0] > now:
                app.state.cache.move_to_end(key)
                payload = copy.deepcopy(cached[1])
                payload["source"] = "cache"
                payload["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)
                payload["extra"] = {**payload.get("extra", {}), "service_cache": True}
                span.update(outputs=_trace_payload(payload),
                            metadata={"path": "service_cache"})
                return payload

            timeout = float(os.environ.get("RAG_ASK_TIMEOUT", "75"))
            loop = asyncio.get_running_loop()
            inflight = app.state.inflight.get(key)

            if inflight is not None:
                # ② 同问合并：不占新信号量，等首请求结果，避免重复烧 LLM
                try:
                    ok, data = await asyncio.wait_for(asyncio.shield(inflight), timeout=timeout + 2)
                except asyncio.TimeoutError as exc:
                    raise ApiError(504, "TIMEOUT", "问答超时，请稍后再试") from exc
                if ok:
                    span.update(outputs=_trace_payload(data), metadata={"path": "inflight"})
                    return copy.deepcopy(data)
                status, code, message = data
                raise ApiError(status, code, message)

            # ③ 并发信号量：满了快速失败，避免堆积拖垮服务
            try:
                await asyncio.wait_for(app.state.sem.acquire(), timeout=0.05)
            except asyncio.TimeoutError as exc:
                raise ApiError(429, "BUSY", "问答服务繁忙，请稍后再试") from exc

            fut: asyncio.Future = loop.create_future()
            app.state.inflight[key] = fut
            try:
                try:
                    ans = await asyncio.wait_for(
                        asyncio.to_thread(rt.ask, q, filt or None, req.top_k),
                        timeout=timeout,
                    )
                except asyncio.TimeoutError as exc:
                    err = (504, "TIMEOUT", "问答超时，请稍后再试")
                    fut.set_result((False, err))
                    raise ApiError(*err) from exc
                except Exception as exc:  # noqa: BLE001 生成/embedding 上游异常统一脱敏
                    logger.exception("ask failed: %s", type(exc).__name__)
                    err = (503, "LLM_UNAVAILABLE", "问答生成失败，请稍后再试")
                    fut.set_result((False, err))
                    raise ApiError(*err) from exc
                payload = _answer_payload(ans)
                fut.set_result((True, payload))
                # 写服务缓存；超上限按 LRU 淘汰
                app.state.cache[key] = (time.time() + ttl, payload)
                app.state.cache.move_to_end(key)
                while len(app.state.cache) > max_size:
                    app.state.cache.popitem(last=False)
                span.update(outputs=_trace_payload(payload),
                            metadata={"path": payload.get("source") or "rag",
                                      "confidence": payload.get("confidence")})
                return payload
            finally:
                app.state.inflight.pop(key, None)
                app.state.sem.release()

    @app.get("/stats")
    async def stats(x_internal_token: str | None = Header(default=None, alias="X-Internal-Token")):
        _require_token(x_internal_token)
        rt: RagRuntime = app.state.runtime
        return {
            "ok": True,
            "version": rt.version,
            "pipeline": rt.stats(),
            "service_cache_size": len(app.state.cache),
            "inflight": len(app.state.inflight),
        }

    @app.post("/admin/reload")
    async def reload(x_internal_token: str | None = Header(default=None, alias="X-Internal-Token")):
        _require_token(x_internal_token)
        async with app.state.reload_lock:
            old: RagRuntime = app.state.runtime
            try:
                new = await asyncio.to_thread(app.state.runtime_factory)
            except Exception as exc:  # noqa: BLE001 新版本有问题时保留旧运行时
                logger.exception("reload failed: %s", type(exc).__name__)
                raise ApiError(500, "RELOAD_FAILED", "新索引加载失败，继续使用旧版本") from exc
            app.state.runtime = new
            app.state.cache.clear()
            logger.info("reloaded %s -> %s", old.version, new.version)
            return {"ok": True, "previous": old.version, "version": new.version}

    return app


# uvicorn 直接加载：rag_agent.service:app
app = create_app()


if __name__ == "__main__":  # pragma: no cover - 手动本地启动
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(
        "rag_agent.service:app",
        host=os.environ.get("RAG_HOST", "127.0.0.1"),
        port=int(os.environ.get("RAG_PORT", "8770")),
        workers=1,
    )
