"""
【为什么存在】把长文档切成可检索的片段，并定义整个系统流转的 Chunk 数据结构。
  向量检索的单位是 chunk：块太大信噪比低，块太小语义碎片化；
  且硬切会把一个答案斩成两半，所以必须优先在句末断开并保留重叠。
【功能】
  - 定义 Chunk 数据类（text / start / metadata），是 splitter→vectordb→pipeline 的共同语言
  - split_text(): 按 chunk_size 滑窗切分，优先在句末标点处断开
  - 相邻块保留 chunk_overlap 字符重叠，让跨块的信息至少有一块能命中
【使用方法】
  from rag_agent.splitter import split_text
  chunks = split_text(text, chunk_size=500, chunk_overlap=50)
  # 返回 list[Chunk]，空文本返回空列表，短文本返回单块
  for c in chunks:
      print(c.start, c.text[:40])
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# 句末标点：切在这里语义最完整
_SENTENCE_END = re.compile(r"[。！？；!?;\n]")


@dataclass
class Chunk:
    """
    【功能】一个可检索片段，贯穿切分、打标、入库、检索、生成全流程
    【字段】
      text: 片段正文
      start: 在原文中的起始下标（便于回溯原文位置，也用于排查切分问题）
      metadata: 元数据字典（company / year / doc_type / section / source / offset）
    【使用方法】
      Chunk(text="营收1741亿", start=0, metadata={"company": "贵州茅台"})
      # 入库时 VectorStore 会深拷贝 metadata，外部改动不会污染索引
    """

    text: str
    start: int
    metadata: dict = field(default_factory=dict)

    def __len__(self) -> int:
        """【功能】len(chunk) 直接返回正文字符数，写测试时比 len(c.text) 简洁"""
        return len(self.text)


def _find_break(text: str, start: int, end: int, lower_bound: int) -> int:
    """
    【功能】在 [lower_bound, end) 内找最后一个句末标点的位置
    【为什么这样写】只在窗口后半段找断点，否则前几页的句号会把块切得极碎；
      一个断点都找不到时返回 end，退化为硬切，保证一定能前进
    【使用方法】内部调用，无需直接使用
    """
    best = -1
    for m in _SENTENCE_END.finditer(text, lower_bound, end):
        best = m.end()
    return best if best > lower_bound else end


def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[Chunk]:
    """
    【功能】把文本切成若干 Chunk
    【参数】
      text: 原文
      chunk_size: 单块最大字符数
      chunk_overlap: 相邻块重叠字符数，必须小于 chunk_size
    【返回】list[Chunk]；空白文本返回空列表，短文本返回单块
    【使用方法】
      chunks = split_text(text, chunk_size=500, chunk_overlap=50)
    【为什么这样写】块数 = ceil(len / (chunk_size - overlap))，
      重叠会让收尾多出一块，这是有意的代价：多一块，但答案不会被切碎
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
            end = n  # 已经到文末，无需再找断点
        else:
            end = _find_break(text, start, hard_end, start + chunk_size // 2)
        piece = text[start:end]
        if piece.strip():
            chunks.append(Chunk(text=piece, start=start))
        if end >= n:
            break
        # 回退 overlap 个字开始下一块；max(..., start+1) 防止死循环
        start = max(end - chunk_overlap, start + 1)

    return chunks
