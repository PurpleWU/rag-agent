"""
【为什么存在】CLI 只能看到最后一行结果，看不到"走了哪条路径、检索了哪些片段、出处长什么样"。
  投研场景需要人工核对数字与出处，所以配一个可视化测试页：
  提问后把 FAQ/缓存/RAG 的判定过程、chunk 原文、出处、耗时一并展示出来。
【功能】
  - 左侧参数栏：索引文件、FAQ 文件、top_k、FAQ 阈值、离线模式、元数据过滤条件
  - 主区：提问输入框 → 展示路径（faq/cache/rag）、答案、出处表格、检索到的 chunk 列表
  - 侧边：FAQ 库与命中统计、索引里可用的元数据维度
【使用方法】
  .venv/bin/streamlit run app.py --server.port 8503
  # 打开 http://localhost:8503
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import streamlit as st

from rag_agent.cli import build_pipeline, load_env
from rag_agent.cli import DEFAULT_FAQ, DEFAULT_INDEX

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="投研 RAG 知识库问答", page_icon="📚", layout="wide")

# 每次页面加载都加载 .env；override=True 让项目配置压过 shell 残留
load_env()

st.title("📚 投研 RAG 知识库问答")
st.caption("元数据三层打标 → 预设答案直出 → 缓存 → 过滤检索 → Qwen 生成（带引用）")

# ---------- 侧边栏：参数 ----------
with st.sidebar:
    st.header("参数")
    index_path = st.text_input("索引文件", value=str(DEFAULT_INDEX), help="由 python -m rag_agent index 生成")
    faq_path = st.text_input("FAQ 文件", value=str(DEFAULT_FAQ))
    top_k = st.slider("检索条数 top_k", 1, 10, 3)
    threshold = st.slider("FAQ 模糊阈值", 0.5, 1.0, 0.9, 0.01,
                          help="越高越严格；实测 0.9 以上仍可能串台，靠语义护栏兜底")
    offline = st.checkbox("离线模式（不调 API）", value=False,
                          help="用本地 hash embedding，只验证流程，数字没有语义意义")
    st.divider()
    st.subheader("元数据过滤")
    company = st.text_input("公司（company）", value="")
    year = st.text_input("年份（year）", value="")
    doc_type = st.selectbox("文档类型（doc_type）", ["", "annual_report", "research_report", "news"])
    st.divider()
    st.caption("⚠️ 第一次提问会重建内存索引（对全部 chunk 算 embedding），~10 秒；之后走 FAQ/缓存")

# ---------- 建 Pipeline（缓存到 session） ----------
@st.cache_resource(show_spinner="加载索引与 FAQ 库…")
def get_pipeline(index: str, faq: str, k: int, th: float, off: bool):
    """【功能】构造并缓存 Pipeline【为什么这样写】embedding 调用昂贵，不能每次交互都重建索引"""
    args = type("Args", (), dict(index=index, faq=faq, dim=1024 if not off else 128,
                                 offline=off, faq_threshold=th, top_k=k))()
    return build_pipeline(args)


pipe = get_pipeline(index_path, faq_path, top_k, threshold, offline)

# ---------- 主区：提问 ----------
with st.form("ask"):
    col1, col2 = st.columns([4, 1])
    query = col1.text_input("问题", placeholder="如：贵州茅台2024年营业收入是多少？")
    submitted = col2.form_submit_button("提问", width="stretch", type="primary")

if submitted and query.strip():
    filt = {}
    if company.strip():
        filt["company"] = company.strip()
    if year.strip():
        filt["year"] = year.strip()
    if doc_type:
        filt["doc_type"] = doc_type

    with st.spinner("检索与生成中…"):
        res = pipe.ask(query.strip(), filter=filt or None)

    # 路径徽章
    badge = {"faq": "🟢 FAQ 直出", "cache": "🔵 缓存命中", "rag": "🟠 RAG 检索 → 生成"}[res.source]
    st.markdown(f"### {badge}")
    c1, c2, c3 = st.columns(3)
    c1.metric("耗时", f"{res.elapsed_ms:.0f} ms")
    c2.metric("置信度", res.confidence)
    c3.metric("检索片段", len(res.contexts))

    st.markdown("**回答**")
    st.write(res.answer)
    if res.extra.get("match_type"):
        st.caption(f"FAQ 命中方式：{res.extra['match_type']}")

    if res.sources:
        st.markdown("**出处**")
        for i, s in enumerate(res.sources, 1):
            parts = [f"[{i}]", f"`{s.get('file','')}`"]
            if s.get("section"):
                parts.append(f"· {s['section']}")
            if s.get("page"):
                parts.append(f"· p.{s['page']}")
            st.markdown(" ".join(parts))
        with st.expander("出处明细（JSON）"):
            st.json(res.sources)

    if res.contexts:
        with st.expander(f"检索到的 {len(res.contexts)} 个片段"):
            for i, c in enumerate(res.contexts, 1):
                meta = c.metadata
                st.markdown(
                    f"**[{i}]** `{meta.get('source','')}` · {meta.get('section','')} · "
                    f"{meta.get('company','')} {meta.get('year','')} · offset={c.start}"
                )
                st.code(c.text[:600], language=None)

    st.caption(f"累计统计：{pipe.stats()}")

# ---------- 侧边信息 ----------
with st.sidebar:
    st.divider()
    st.subheader("FAQ 库")
    try:
        entries = pipe.faq.entries
        st.write(f"条目数：{len(entries)}")
        if entries:
            st.dataframe(
                [{"id": e["id"], "question": e["question"][:30], "hits": e.get("hits", 0)} for e in entries],
                width="stretch",
            )
    except Exception as e:  # noqa: BLE001
        st.warning(f"读取失败：{e}")
