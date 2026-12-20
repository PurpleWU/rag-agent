"""常驻 HTTP 服务（service.py）单测：契约、鉴权、缓存、热加载，不访问真实 API。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from rag_agent.pipeline import Answer
from rag_agent.service import create_app


class FakePipeline:
    def __init__(self):
        self.calls = 0
        self.stats_by_key = {"faq": 0, "cache": 0, "rag": 0}

    def ask(self, query, filter=None, entities=None, top_k=None):
        self.calls += 1
        if "BOOM" in query:
            raise RuntimeError("upstream secret key=sk-xxx")
        self.stats_by_key["rag"] += 1
        return Answer(
            answer=f"答案:{query}:{filter}:{top_k}",
            sources=[{"file": "财务数据/三花智控_2025年报.txt", "section": "财务数据"}],
            contexts=[],
            source="rag",
            confidence="high",
            elapsed_ms=1.5,
            extra={"match_type": "test"},
        )

    def stats(self):
        return dict(self.stats_by_key)


class FakeRuntime:
    def __init__(self, version="v1"):
        self.version = version
        self.docs = 2
        self.chunks = 3
        self.pipeline = FakePipeline()

    def info(self):
        return {
            "version": self.version, "docs": self.docs, "chunks": self.chunks,
            "vector_count": self.chunks, "dim": 8, "vectors_ready": True,
            "index_mtime": 1.0, "loaded_at": "2026-12-20T18:00:00",
        }

    def ask(self, question, filter=None, top_k=None):
        return self.pipeline.ask(question, filter=filter, top_k=top_k)

    def stats(self):
        return self.pipeline.stats()


def _client(monkeypatch, factory=None, token="secret"):
    if token is None:
        monkeypatch.delenv("QF_RAG_TOKEN", raising=False)
    else:
        monkeypatch.setenv("QF_RAG_TOKEN", token)
    monkeypatch.setenv("RAG_CACHE_TTL", "600")
    monkeypatch.setenv("RAG_MAX_CONCURRENCY", "4")
    maker = factory or (lambda: FakeRuntime())
    app = create_app(runtime_factory=maker, env_loader=lambda: None)
    return app, TestClient(app)


def test_health_and_ask_contract(monkeypatch):
    app, client = _client(monkeypatch)
    with client:
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is True and body["version"] == "v1" and body["chunks"] == 3

        r = client.post(
            "/ask",
            headers={"X-Internal-Token": "secret"},
            json={"question": "三花研发费用", "company": "三花智控", "year": "2025", "doc_type": "annual_report", "top_k": 2},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["ok"] is True and data["answer"].startswith("答案:三花研发费用")
        assert "'company': '三花智控'" in data["answer"]
        assert data["top_k"] == 2 if "top_k" in data else True
        assert data["sources"][0]["file"].startswith("财务数据/")
        assert set(data) >= {"ok", "answer", "source", "confidence", "elapsed_ms", "sources"}


def test_token_required_when_configured(monkeypatch):
    app, client = _client(monkeypatch)
    with client:
        r = client.post("/ask", json={"question": "x"})
        assert r.status_code == 401
        assert r.json()["code"] == "UNAUTHORIZED"
        r2 = client.get("/stats")
        assert r2.status_code == 401
        r3 = client.post("/admin/reload")
        assert r3.status_code == 401


def test_service_cache_avoids_recompute(monkeypatch):
    app, client = _client(monkeypatch)
    with client:
        h = {"X-Internal-Token": "secret"}
        first = client.post("/ask", headers=h, json={"question": "重复问题"}).json()
        calls = app.state.runtime.pipeline.calls
        second = client.post("/ask", headers=h, json={"question": "重复问题"}).json()
        assert app.state.runtime.pipeline.calls == calls  # 没再调流水线
        assert second["answer"] == first["answer"]
        assert second["source"] == "cache"
        assert second["extra"]["service_cache"] is True


def test_validation_and_sanitized_errors(monkeypatch):
    app, client = _client(monkeypatch)
    with client:
        h = {"X-Internal-Token": "secret"}
        assert client.post("/ask", headers=h, json={"question": "   "}).status_code == 400
        assert client.post("/ask", headers=h, json={"question": "问" * 201}).status_code == 400
        r = client.post("/ask", headers=h, json={"question": "BOOM"})
        assert r.status_code == 503
        payload = r.json()
        assert payload["code"] == "LLM_UNAVAILABLE"
        assert "secret" not in payload["message"] and "sk-" not in str(payload)


def test_reload_swaps_runtime_and_rejects_bad_version(monkeypatch):
    versions = ["v1"]

    def factory():
        return FakeRuntime(version=versions[-1])

    app, client = _client(monkeypatch, factory)
    with client:
        h = {"X-Internal-Token": "secret"}
        assert client.get("/health").json()["version"] == "v1"
        versions.append("v2")
        r = client.post("/admin/reload", headers=h)
        assert r.status_code == 200
        assert r.json() == {"ok": True, "previous": "v1", "version": "v2"}
        assert client.get("/health").json()["version"] == "v2"

        # 工厂抛错：旧版本继续服务
        def bad_factory():
            raise RuntimeError("坏索引 /secret/path")

        app.state.runtime_factory = bad_factory
        r2 = client.post("/admin/reload", headers=h)
        assert r2.status_code == 500 and r2.json()["code"] == "RELOAD_FAILED"
        assert "secret" not in r2.json()["message"]
        assert client.get("/health").json()["version"] == "v2"
