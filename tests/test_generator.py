"""LLM 生成层单测：prompt 组装 + 引用编号 + 客户端调用参数。"""

import pytest

from rag_agent.generator import QwenGenerator, build_prompt
from rag_agent.splitter import Chunk


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeChoice:
    def __init__(self, content):
        self.message = FakeMessage(content)


class FakeCompletion:
    def __init__(self, content):
        self.choices = [FakeChoice(content)]


class FakeChat:
    def __init__(self, content="答案 [1]"):
        self.content = content
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return FakeCompletion(self.content)


class FakeClient:
    def __init__(self, content="答案 [1]"):
        self.chat = type("C", (), {"completions": FakeChat(content)})()


def ctx(text, source="a.pdf", section=None):
    meta = {"source": source}
    if section:
        meta["section"] = section
    return Chunk(text=text, start=0, metadata=meta)


def test_build_prompt_numbers_contexts():
    prompt = build_prompt("营收多少", [ctx("1741亿"), ctx("4009亿", "b.pdf")])
    assert "[1] a.pdf" in prompt
    assert "[2] b.pdf" in prompt
    assert "1741亿" in prompt and "4009亿" in prompt


def test_build_prompt_includes_section():
    assert "财务数据" in build_prompt("q", [ctx("x", section="财务数据")])


def test_build_prompt_empty_contexts_says_insufficient():
    prompt = build_prompt("q", [])
    assert "资料不足" in prompt


def test_generator_uses_injected_client():
    client = FakeClient("1741.44亿元 [1]")
    gen = QwenGenerator(client=client, model="qwen-plus")
    assert gen("营收", [ctx("1741")]) == "1741.44亿元 [1]"
    call = client.chat.completions.calls[0]
    assert call["model"] == "qwen-plus"
    assert call["messages"][0]["role"] == "system"
    assert "不要编造数字" in call["messages"][0]["content"]


def test_generator_low_temperature_by_default():
    client = FakeClient()
    QwenGenerator(client=client)("q", [])
    assert client.chat.completions.calls[0]["temperature"] == pytest.approx(0.2)


def test_generator_strips_whitespace():
    gen = QwenGenerator(client=FakeClient("  答案  \n"))
    assert gen("q", []) == "答案"


def test_generator_without_key_raises(monkeypatch):
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
        QwenGenerator()


def test_base_url_rewrites_private_maas_path(monkeypatch):
    captured = {}

    class FakeOpenAI:
        def __init__(self, api_key, base_url):
            captured["base_url"] = base_url

    import openai

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    QwenGenerator(api_key="k", base_url="https://x.com/api/v1", model="m")
    assert captured["base_url"] == "https://x.com/compatible-mode/v1"
