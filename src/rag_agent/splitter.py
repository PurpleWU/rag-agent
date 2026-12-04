"""文档切分。

策略：按 chunk_size 滑窗，优先在句末标点处断开（不超出 chunk_size），
相邻块保留 chunk_overlap 字符的重叠，避免答案被切断在边界上。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_SENTENCE_END = re.compile(r"[。！？；!?;\n]")


@dataclass
class Chunk:
    """一个可检索片段。metadata 会在入库时被复制，避免外部改动污染索引。"""

    text: str
    start: int
    metadata: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.text)


def _find_break(text: str, start: int, end: int, lower_bound: int) -> int:
    """在 [lower_bound, end) 内找最后一个句末标点，找不到就返回 end。"""
    best = -1
    for m in _SENTENCE_END.finditer(text, lower_bound, end):
        best = m.end()
    return best if best > lower_bound else end


def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[Chunk]:
    """把文本切成若干 Chunk。

    Args:
        text: 原文
        chunk_size: 单块最大字符数
        chunk_overlap: 相邻块重叠字符数，必须小于 chunk_size

    Returns:
        list[Chunk]: 空白文本返回空列表；短文本返回单块
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须为正数")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须满足 0 <= overlap < chunk_size")
    if not text.strip():
        return []

    chunks: list[Chunk] = []
    start = 0
    n = len(text)

    while start < n:
        hard_end = min(start + chunk_size, n)
        if hard_end == n:
            end = n
        else:
            # 只在后半段找断点，避免切出过碎的块
            end = _find_break(text, start, hard_end, start + chunk_size // 2)
        piece = text[start:end]
        if piece.strip():
            chunks.append(Chunk(text=piece, start=start))
        if end >= n:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks
