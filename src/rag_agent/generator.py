"""LLM 生成层：Qwen（DashScope OpenAI 兼容模式）。

约束：
- 禁止回退到 OpenAI 标准端点——没有 OpenAI key，静默回退只会让错误延后暴露
- 生成必须带引用，无依据时明确说"资料不足"，不许编
"""

from __future__ import annotations

import os
from typing import Sequence

from .splitter import Chunk

_SYSTEM_PROMPT = (
    "你是投研资料问答助手。只依据给定的资料片段作答，"
    "每个关键数字后标注引用编号（如 [1]）。资料不足以回答时，"
    "直接说明缺少哪方面信息，不要编造数字。"
)


def build_prompt(query: str, contexts: Sequence[Chunk]) -> str:
    """把检索结果拼成带编号的上下文，编号要与 sources 顺序一致。"""
    if not contexts:
        return f"问题：{query}\n\n资料：（无）\n\n请说明资料不足。"
    blocks = []
    for i, c in enumerate(contexts, 1):
        meta = c.metadata
        header = f"[{i}] {meta.get('source', '未知文件')}"
        if meta.get("section"):
            header += f" · {meta['section']}"
        blocks.append(f"{header}\n{c.text}")
    return f"问题：{query}\n\n资料：\n" + "\n\n".join(blocks)


class QwenGenerator:
    """可调用对象：``(query, contexts) -> answer``，正好对上 Pipeline 的 generate_fn。"""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        client=None,
    ):
        if client is not None:
            self._client = client
            self.model = model or "qwen-plus"
            self.temperature = temperature
            return

        from openai import OpenAI

        api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        base_url = base_url or os.getenv(
            "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        if not api_key:
            raise ValueError("缺少 DASHSCOPE_API_KEY，无法生成回答")

        self._client = OpenAI(
            api_key=api_key, base_url=base_url.replace("/api/v1", "/compatible-mode/v1")
        )
        self.model = model or os.getenv("TXT_MODEL", "qwen-plus")
        self.temperature = temperature

    def __call__(self, query: str, contexts: Sequence[Chunk]) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(query, contexts)},
            ],
        )
        return (resp.choices[0].message.content or "").strip()
