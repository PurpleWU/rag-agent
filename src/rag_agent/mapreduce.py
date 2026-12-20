"""Map-Reduce 生成：上下文很多/很长时，先分组抽取事实再汇总，规避 Lost in the Middle。

【为什么存在】单次塞入过多 chunk 会让关键信息落在长上下文中间被忽略；map-reduce 让
  每次 LLM 调用只看 2–4 个 chunk（抽取事实），最终 reduce 只读紧凑事实列表并带引用作答。
【功能】
  - map_extract(): 分组调用 call_llm 抽取与问题相关的原文事实（无则返回“无”）
  - reduce_answer(): 汇总事实并生成最终答案
  - map_reduce_answer(): 编排入口
【口径】
  - 仅在调用方显式启用且上下文条数达到阈值时使用（默认关闭，避免增加普通问答成本）
  - call_llm(system, user) -> str，测试可注入假函数；不依赖具体 LLM 提供商
"""

from __future__ import annotations

from typing import Callable, Sequence

from .splitter import Chunk

_MAP_SYSTEM = (
    "你是投研资料抽取助手。只从给定资料片段中抽取与问题直接相关的原文事实和数字，"
    "每条事实保留引用编号；资料里没有相关信息就只输出：无。不要推测、不要计算。"
)
_REDUCE_SYSTEM = (
    "你是投研资料问答助手。只依据给定的事实清单作答，每个关键数字后标注引用编号；"
    "事实不足以回答时直接说明缺少哪方面信息，不要编造。"
)


def _chunk_label(i: int, chunk: Chunk) -> str:
    meta = chunk.metadata
    label = f"[{i}] {meta.get('source', '未知文件')}"
    if meta.get("section"):
        label += f" · {meta['section']}"
    return label


def map_extract(
    query: str,
    contexts: Sequence[Chunk],
    call_llm: Callable[[str, str], str],
    *,
    group_size: int = 3,
) -> list[str]:
    """【功能】按 group_size 分片，每片抽取与问题相关的事实（编号保持全局一致）"""
    size = max(1, int(group_size))
    partials: list[str] = []
    for start in range(0, len(contexts), size):
        group = contexts[start : start + size]
        lines = [_chunk_label(start + j, c) + "\n" + c.text for j, c in enumerate(group)]
        user = (
            f"问题：{query}\n\n"
            f"资料片段（共 {len(group)} 条，编号沿用全局）：\n"
            + "\n\n".join(lines)
            + "\n\n请只输出与问题相关的原文事实要点（带 [编号]），没有则输出：无。"
        )
        out = (call_llm(_MAP_SYSTEM, user) or "").strip()
        if out and out not in ("无", "无。") and "无相关" not in out:
            partials.append(out)
    return partials


def reduce_answer(
    query: str,
    partials: Sequence[str],
    call_llm: Callable[[str, str], str],
) -> str:
    """【功能】把各分片事实合并去重后交给 LLM 组织最终答案"""
    if not partials:
        return "资料不足，未在知识库中找到依据。"
    # 简单去重但保持顺序，减少 reduce 上下文长度
    seen: set[str] = set()
    facts: list[str] = []
    for block in partials:
        for line in block.splitlines():
            line = line.strip()
            if not line or line in seen:
                continue
            seen.add(line)
            facts.append(line)
    fact_text = "\n".join(f"F{i}. {line}" for i, line in enumerate(facts, 1))
    user = f"问题：{query}\n\n已抽取的事实清单：\n{fact_text}\n\n请据此给出简洁答案并保留引用编号。"
    return (call_llm(_REDUCE_SYSTEM, user) or "").strip()


def map_reduce_answer(
    query: str,
    contexts: Sequence[Chunk],
    call_llm: Callable[[str, str], str],
    *,
    group_size: int = 3,
) -> str:
    """【功能】map-reduce 完整流程；无事实时返回资料不足提示"""
    partials = map_extract(query, contexts, call_llm, group_size=group_size)
    return reduce_answer(query, partials, call_llm)
