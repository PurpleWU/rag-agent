"""文档切分（spec 3.2）单测。"""

from rag_agent.splitter import split_text


def test_split_respects_chunk_size():
    """步长 = chunk_size - overlap = 180，1000 字需要 ceil(1000/180)=6 块。

    收尾块只有 100 字，但仍是独立一块——这正是重叠带来的必然结果，
    代价是多一块，收益是答案不会被切碎。
    """
    text = "甲" * 1000
    chunks = split_text(text, chunk_size=200, chunk_overlap=20)
    assert all(len(c.text) <= 200 for c in chunks)
    assert len(chunks) == 6
    assert chunks[-1].start == 900
    assert chunks[-1].text == text[900:]


def test_split_with_overlap_keeps_context():
    text = "".join(str(i % 10) for i in range(300))
    chunks = split_text(text, chunk_size=100, chunk_overlap=20)
    assert len(chunks) >= 3
    # 相邻块共享 20 个字符
    assert chunks[0].text[-20:] == chunks[1].text[:20]


def test_split_prefers_sentence_boundary():
    text = "第一句话有十个字。第二句话也有十个字。第三句话同样十个字。"
    chunks = split_text(text, chunk_size=20, chunk_overlap=0)
    # 尽量在句号后断开
    assert chunks[0].text.endswith("。")


def test_split_short_text_single_chunk():
    chunks = split_text("很短的一句话。", chunk_size=200, chunk_overlap=20)
    assert len(chunks) == 1


def test_split_empty_returns_empty():
    assert split_text("   ", chunk_size=100, chunk_overlap=10) == []


def test_split_rejects_bad_overlap():
    import pytest

    with pytest.raises(ValueError):
        split_text("内容", chunk_size=100, chunk_overlap=100)


def test_chunk_carries_offset():
    text = "A" * 250
    chunks = split_text(text, chunk_size=100, chunk_overlap=0)
    assert [c.start for c in chunks] == [0, 100, 200]
