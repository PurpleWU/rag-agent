"""
【为什么存在】封装 LLM 生成层，把检索片段拼成带编号的上下文，并强制回答带引用。
  没有编号，模型就无法标注出处，答案也无法核查；
  编号顺序必须与 sources 一致，否则用户点开 [2] 看到的是另一份文件。
  system prompt 明确禁止编数字——投研里一个错的数字比一句"资料不足"危险得多。
【功能】
  - build_prompt(): 把检索结果拼成带 [n] 编号的上下文，编号与 sources 顺序对齐
  - QwenGenerator: 可调用对象 (query, contexts) -> answer，直接对上 Pipeline 的 generate_fn
【使用方法】
  from rag_agent.generator import QwenGenerator
  gen = QwenGenerator()                      # 读 .env 的 DASHSCOPE_API_KEY / TXT_MODEL
  ans = gen("宁德时代2023年营收", contexts)   # → str，正文带 [1] 这类引用
"""

from __future__ import annotations

import os
from typing import Sequence

from . import observability as obs
from .splitter import Chunk

_SYSTEM_PROMPT = (
    "你是投研资料问答助手。只依据给定的资料片段作答，"
    "每个关键数字后标注引用编号（如 [1]）。资料不足以回答时，"
    "直接说明缺少哪方面信息，不要编造数字。"
)


def build_prompt(query: str, contexts: Sequence[Chunk]) -> str:
    """
    【功能】把检索结果拼成带编号的上下文
    【参数】
      query: 用户问题
      contexts: 检索到的 chunk（已按相关度降序）
    【返回】str，可直接作为 user message
    【使用方法】
      build_prompt("营收多少", chunks)
      # → "问题：营收多少\\n\\n资料：\\n[1] a.pdf · 财务数据\\n1741亿..."
    【为什么这样写】编号 + 文件 + 章节三件套缺一不可：
      编号让模型能引用，文件与章节让用户能核实
    """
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
    """
    【功能】Qwen 生成器，实现 (query, contexts) -> answer 的可调用接口
    【为什么这样写】做成 __call__ 而不是普通方法，
      是为了能直接当作参数传给 Pipeline(generate_fn=...)，换假实现也无需改代码
    【使用方法】
      gen = QwenGenerator()
      gen("营收多少", contexts)
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        client=None,
    ):
        """
        【功能】初始化客户端
        【参数】
          api_key: 不传则读环境变量 DASHSCOPE_API_KEY
          base_url: 不传则读 DASHSCOPE_BASE_URL，缺省用官方兼容端点
          model: 模型名，不传则读 TXT_MODEL，再缺省 qwen-plus
          temperature: 默认 0.2，投研要稳定不要发散
          client: 注入已构造的 OpenAI 客户端（测试用）
        【使用方法】
          QwenGenerator()
        【为什么这样写】缺 key 直接 raise 而不是静默回退 OpenAI：
          没有 OpenAI key，静默回退只会让错误延后暴露，变成难查的 403
        """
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

        # 显式超时/重试：避免上游慢时线程长时间挂起（服务层另有总超时）
        try:
            timeout = max(5.0, float(os.getenv("RAG_LLM_TIMEOUT", "45")))
        except ValueError:
            timeout = 45.0
        try:
            max_retries = max(0, int(os.getenv("RAG_LLM_MAX_RETRIES", "1")))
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
        self.model = model or os.getenv("TXT_MODEL", "qwen-plus")
        self.temperature = temperature

    def complete(self, system: str, user: str) -> str:
        """【功能】通用单轮补全（map-reduce 等需要自定义 system/user 的场景复用客户端）"""
        resp = self._client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return (resp.choices[0].message.content or "").strip()

    def generate_map_reduce(self, query: str, contexts: Sequence[Chunk],
                            group_size: int = 3) -> str:
        """【功能】上下文很多时的 map-reduce 生成入口（Pipeline 按阈值调用）"""
        from .mapreduce import map_reduce_answer

        with obs.observe(
            "rag.generate.map_reduce", run_type="llm",
            inputs={"query": query,
                    "sources": [c.metadata.get("source", "") for c in contexts[:8]]},
            metadata={"model": self.model, "contexts": len(contexts), "group_size": group_size},
            tags=["rag", "llm", "map_reduce"],
        ) as span:
            text = map_reduce_answer(query, contexts, self.complete, group_size=group_size)
            span.update(outputs={"content": text})
            return text

    def __call__(self, query: str, contexts: Sequence[Chunk]) -> str:
        """
        【功能】调用 LLM 生成回答
        【参数】
          query: 用户问题
          contexts: 检索到的 chunk
        【返回】str，回答正文（已 strip）
        【使用方法】
          answer = gen("宁德时代2023年营收", contexts)
        """
        prompt = build_prompt(query, contexts)
        with obs.observe(
            "rag.generate", run_type="llm",
            inputs={"query": query,
                    "sources": [c.metadata.get("source", "") for c in contexts[:8]],
                    "prompt": prompt},
            metadata={"model": self.model, "temperature": self.temperature,
                      "contexts": len(contexts)},
            tags=["rag", "llm"],
        ) as span:
            resp = self._client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            text = (resp.choices[0].message.content or "").strip()
            usage = obs.usage_of(getattr(resp, "usage", None))
            span.update(outputs={"content": text, "usage": usage},
                        metadata={"usage": usage} if usage else None)
            return text
