"""LangSmith 观测封装单测：无 Key no-op、父子 run、脱敏裁剪、Pipeline/Generator/Service 埋点。

不联网：用假 Client 记录 create_run / update_run 调用。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from rag_agent import observability as obs
from rag_agent.faq import FAQChecker
from rag_agent.generator import QwenGenerator
from rag_agent.pipeline import Answer, Pipeline
from rag_agent.splitter import Chunk
from rag_agent.vectordb import VectorStore


class FakeClient:
    def __init__(self):
        self.created: list[dict] = []
        self.updated: list[tuple] = []
        self.flushed = 0

    def create_run(self, **kw):
        self.created.append(kw)

    def update_run(self, run_id=None, **kw):
        self.updated.append((run_id, kw))

    def flush(self):
        self.flushed += 1


@pytest.fixture()
def no_keys(monkeypatch):
    for n in ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY", "LANGSMITH_TRACING",
              "LANGSMITH_CAPTURE_TEXT", "LANGSMITH_MAX_TEXT", "LANGSMITH_PROJECT"):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setattr(obs, "_dotenv", lambda name: "")
    obs.reset_client()
    yield obs
    obs.reset_client()


@pytest.fixture()
def fake_ls(no_keys, monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(obs, "_client", client)
    monkeypatch.setattr(obs, "_initialized", True)
    return obs, client


def _upd_for(client, run_id):
    return next(u[1] for u in client.updated if u[0] == run_id)


def test_no_key_is_zero_side_effect_noop(no_keys):
    assert obs.enabled() is False
    assert obs.key() == ""
    assert obs.get_client() is None
    st = obs.status()
    assert st["enabled"] is False and st["configured"] is False
    ran = []
    with obs.observe("demo", run_type="chain", inputs={"q": "x"}) as span:
        span.update(outputs={"a": 1}, metadata={"m": 1}, error="err", tags=["t"])
        ran.append(True)
    assert ran == [True]


def test_nested_runs_share_trace_and_report(fake_ls):
    obs_mod, client = fake_ls
    with obs_mod.observe("rag.ask", run_type="chain", inputs={"question": "q"},
                         metadata={"version": "v1"}, user_id="u_abc",
                         tags=["rag"]) as root:
        with obs_mod.observe("rag.retrieve", run_type="retriever",
                             inputs={"query": "q"}) as child:
            child.update(outputs={"chunks": 2})
        root.update(outputs={"answer": "ok"}, metadata={"path": "rag"})
    assert [c["name"] for c in client.created] == ["rag.ask", "rag.retrieve"]
    r0, r1 = client.created
    assert r0["extra"]["metadata"]["user_id"] == "u_abc"
    assert r0["extra"]["metadata"]["version"] == "v1"
    assert r1["parent_run_id"] == r0["id"]
    assert r1["trace_id"] == r0["trace_id"]
    assert _upd_for(client, r1["id"])["outputs"] == {"chunks": 2}
    root_upd = _upd_for(client, r0["id"])
    assert root_upd["outputs"] == {"answer": "ok"}
    assert root_upd["extra"]["metadata"]["path"] == "rag"


def test_exception_is_recorded_and_propagated(fake_ls):
    obs_mod, client = fake_ls
    with pytest.raises(RuntimeError, match="boom"):
        with obs_mod.observe("bad", run_type="chain") as span:
            span.update(outputs={"partial": 1})
            raise RuntimeError("boom")
    upd = _upd_for(client, client.created[0]["id"])
    assert "RuntimeError: boom" in upd["error"]
    assert upd["outputs"] == {"partial": 1}


def test_capture_text_off_and_clip(fake_ls, monkeypatch):
    obs_mod, client = fake_ls
    monkeypatch.setenv("LANGSMITH_CAPTURE_TEXT", "0")
    with obs_mod.observe("root", run_type="chain", inputs={"question": "敏感" * 100},
                         metadata={"k": "v"}) as span:
        span.update(outputs={"answer": "敏感回答" * 100}, metadata={"chunks": 2})
    created = client.created[0]
    assert created["inputs"] == {}
    assert not created.get("outputs")
    upd = client.updated[0][1]
    assert upd["outputs"] is None
    assert upd["extra"]["metadata"]["chunks"] == 2

    monkeypatch.setenv("LANGSMITH_CAPTURE_TEXT", "1")
    monkeypatch.setenv("LANGSMITH_MAX_TEXT", "50")
    long = "x" * 100
    assert obs_mod.clip(long).endswith("…(+50)")
    assert obs_mod.redact({"a": long})["a"].endswith("…(+50)")
    assert obs_mod.clip("short") == "short"


def test_usage_of_normalizes_shapes():
    assert obs.usage_of({"prompt_tokens": 10, "completion_tokens": 5,
                         "total_tokens": 15}) == {"input": 10, "output": 5, "total": 15}
    assert obs.usage_of({"input_tokens": 7, "output_tokens": 3}) == {
        "input": 7, "output": 3, "total": 10}
    obj = SimpleNamespace(prompt_tokens=2, completion_tokens=1, total_tokens=3)
    assert obs.usage_of(obj) == {"input": 2, "output": 1, "total": 3}
    assert obs.usage_of(None) is None and obs.usage_of({"foo": 1}) is None


def _ctx(text, source="a.pdf"):
    return Chunk(text=text, start=0, metadata={"source": source})


def test_generator_emits_llm_run_with_usage(fake_ls):
    obs_mod, client = fake_ls

    class FakeCompletions:
        def create(self, **kw):
            self.kw = kw
            msg = SimpleNamespace(content="1741.44亿元 [1]")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg)],
                usage=SimpleNamespace(prompt_tokens=12, completion_tokens=5, total_tokens=17),
            )

    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    gen = QwenGenerator(client=fake_sdk, model="qwen-plus")
    assert gen("营收", [_ctx("1741")]) == "1741.44亿元 [1]"
    run = client.created[0]
    assert run["name"] == "rag.generate" and run["run_type"] == "llm"
    assert run["extra"]["metadata"]["model"] == "qwen-plus"
    assert run["inputs"]["sources"] == ["a.pdf"]
    upd = _upd_for(client, run["id"])
    assert upd["outputs"]["content"] == "1741.44亿元 [1]"
    assert upd["outputs"]["usage"] == {"input": 12, "output": 5, "total": 17}


def test_pipeline_emits_retrieve_span_and_paths(fake_ls, tmp_path):
    obs_mod, client = fake_ls
    store = VectorStore(embed_fn=lambda t: [1.0, 0.0])
    store.add([Chunk(text="贵州茅台营收1741亿", start=0,
                     metadata={"company": "贵州茅台", "source": "茅台.txt"})])
    faq_path = tmp_path / "faq.jsonl"
    faq_path.write_text("", encoding="utf-8")
    faq = FAQChecker(faq_path, embed_fn=lambda a, b: 1.0 if a == b else 0.0, threshold=0.9)
    faq.add(question="茅台营收", answer="1741亿元", sources=[{"file": "茅台.txt"}])
    gen_calls = []

    def gen(q, contexts):
        gen_calls.append(q)
        return "回答 [1]"

    p = Pipeline(store=store, faq=faq, generate_fn=gen, top_k=3)
    res = p.ask("贵州茅台营收多少")
    assert res.source == "rag"
    names = [c["name"] for c in client.created]
    assert names == ["rag.pipeline", "rag.retrieve"]
    assert client.created[1]["parent_run_id"] == client.created[0]["id"]
    assert client.created[1]["run_type"] == "retriever"
    root_upd = _upd_for(client, client.created[0]["id"])
    assert root_upd["extra"]["metadata"]["path"] == "rag"

    # FAQ 命中同样有根 run，metadata 标明路径 faq
    client.created.clear()
    client.updated.clear()
    res2 = p.ask("茅台营收")
    assert res2.source == "faq"
    assert [c["name"] for c in client.created] == ["rag.pipeline"]
    assert _upd_for(client, client.created[0]["id"])["extra"]["metadata"]["path"] == "faq"


def test_service_ask_traces_root_run_with_user(fake_ls, monkeypatch):
    obs_mod, client = fake_ls
    from fastapi.testclient import TestClient

    from rag_agent.service import create_app

    monkeypatch.delenv("QF_RAG_TOKEN", raising=False)

    class FakeRuntime:
        version = "v1"
        docs = 2
        chunks = 3

        def info(self):
            return {"version": "v1", "docs": 2, "chunks": 3, "vector_count": 3,
                    "dim": 8, "vectors_ready": True, "index_mtime": 1.0,
                    "loaded_at": "2026-12-20T18:00:00"}

        def ask(self, question, filter=None, top_k=None):
            return Answer(answer="252.74亿元", sources=[{"file": "三花智控_2025年报.txt"}],
                          contexts=[], source="rag", confidence="high", elapsed_ms=2.0)

        def stats(self):
            return {"faq": 0, "cache": 0, "rag": 1}

    app = create_app(runtime_factory=lambda: FakeRuntime(), env_loader=lambda: None)
    with TestClient(app) as c:
        h = c.get("/health").json()
        assert "tracing" in h
        r = c.post("/ask", headers={"X-Trace-User": "u_abc"},
                   json={"question": "三花营收"})
        assert r.status_code == 200 and r.json()["ok"] is True
        r2 = c.post("/ask", json={"question": "三花营收"}, headers={"X-Trace-User": "u_abc"})
        assert r2.status_code == 200 and r2.json()["source"] == "cache"

    names = [x["name"] for x in client.created]
    assert names == ["rag.ask", "rag.ask"]
    first = client.created[0]
    assert first["extra"]["metadata"]["user_id"] == "u_abc"
    assert first["extra"]["metadata"]["version"] == "v1"
    first_upd = _upd_for(client, first["id"])
    assert first_upd["outputs"]["answer"] == "252.74亿元"
    second_upd = _upd_for(client, client.created[1]["id"])
    assert second_upd["extra"]["metadata"]["path"] == "service_cache"
