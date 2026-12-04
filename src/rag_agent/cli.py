"""CLI 入口。

    rag-agent index --dir data/pdfs        # 建索引（写入 data/index.jsonl）
    rag-agent ask "贵州茅台2024年营收是多少" --company 贵州茅台
    rag-agent stats
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .embedder import DashScopeEmbedder
from .faq import FAQChecker
from .generator import QwenGenerator
from .metadata import extract_metadata
from .pipeline import Pipeline
from .splitter import Chunk, split_text
from .vectordb import VectorStore

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INDEX = ROOT / "data" / "index.jsonl"
DEFAULT_FAQ = ROOT / "data" / "faq.jsonl"


def load_env() -> None:
    """override=True：项目 .env 必须压过 shell 里可能残留的旧 key（踩过的坑）。"""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    for candidate in (ROOT / ".env", Path.home() / "Projects" / "tianchi-table" / ".env"):
        if candidate.exists():
            load_dotenv(candidate, override=True)


def read_pdf(path: Path) -> str:
    """PDF → 纯文本。pypdf 是可选依赖，缺了就明确报错而不是静默返回空。"""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise SystemExit("需要 pypdf 读 PDF：uv pip install -e '.[pdf]'") from exc
    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def read_text(path: Path) -> str:
    return path.suffix.lower() == ".pdf" and read_pdf(path) or path.read_text(encoding="utf-8")


def cmd_index(args: argparse.Namespace) -> int:
    src_dir = Path(args.dir)
    files = sorted(
        p for p in src_dir.rglob("*") if p.suffix.lower() in {".pdf", ".txt", ".md"}
    )
    if not files:
        raise SystemExit(f"{src_dir} 下没有可索引的文件")

    embedder = DashScopeEmbedder(dim=args.dim) if not args.offline else None
    if not embedder:
        from .embedder import HashEmbedder

        embedder = HashEmbedder(dim=args.dim)

    chunks: list[Chunk] = []
    meta_rows = []
    for f in files:
        text = read_text(f)
        meta = extract_metadata(str(f.relative_to(src_dir)), text)
        meta_rows.append(meta)
        for c in split_text(text, chunk_size=args.chunk_size, chunk_overlap=args.overlap):
            merged = dict(meta)
            merged["offset"] = c.start
            chunks.append(Chunk(text=c.text, start=c.start, metadata=merged))

    # 索引落盘：chunk 原文 + 元数据，不存向量（向量由 embedding 服务按需重算，
    # 避免向量文件与模型版本绑死）
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps({"text": c.text, "start": c.start, "metadata": c.metadata}, ensure_ascii=False) + "\n")

    print(f"文件 {len(files)} 个 → chunk {len(chunks)} 个 → {out}")
    covered = sum(1 for m in meta_rows if m.get("company") and m.get("year") and m["doc_type"] != "unknown")
    print(f"元数据规则层完全命中：{covered}/{len(meta_rows)}")
    return 0


def load_store(index_path: Path, dim: int, offline: bool) -> VectorStore:
    if offline:
        from .embedder import HashEmbedder

        embedder = HashEmbedder(dim=dim)
    else:
        embedder = DashScopeEmbedder(dim=dim)
    store = VectorStore(embed_fn=embedder.embed)
    if index_path.exists():
        rows = [json.loads(line) for line in index_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        store.add([Chunk(text=r["text"], start=r.get("start", 0), metadata=r["metadata"]) for r in rows])
    return store


def build_pipeline(args: argparse.Namespace) -> Pipeline:
    store = load_store(Path(args.index), args.dim, args.offline)
    faq = FAQChecker(
        Path(args.faq),
        embed_fn=lambda a, b: _touch_sim(a, b, args.offline, args.dim),
        threshold=args.faq_threshold,
    )
    generator = (lambda q, c: "（offline 模式不调用 LLM）") if args.offline else QwenGenerator()
    return Pipeline(store=store, faq=faq, generate_fn=generator, top_k=args.top_k)


def _touch_sim(a: str, b: str, offline: bool, dim: int) -> float:
    """FAQ 模糊匹配用的相似度。offline 下退化为重合字比例，保证可跑。"""
    from .faq import normalize

    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return 0.0
    if offline:
        common = len(set(na) & set(nb))
        return common / max(len(set(na)), len(set(nb)))
    from .embedder import CosineEmbedSim

    return CosineEmbedSim(DashScopeEmbedder(dim=dim).embed_batch)(a, b)


def cmd_ask(args: argparse.Namespace) -> int:
    pipeline = build_pipeline(args)
    filt = {}
    for pair in args.filter or []:
        k, _, v = pair.partition("=")
        filt[k] = v
    if args.company:
        filt["company"] = args.company
    res = pipeline.ask(args.query, filter=filt or None)

    print(f"【{res.source}】{res.elapsed_ms} ms  confidence={res.confidence}")
    print(res.answer)
    if res.sources:
        print("\n出处：")
        for i, s in enumerate(res.sources, 1):
            print(f"  [{i}] {s.get('file')} {s.get('page', '')} {s.get('section', '')}".rstrip())
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    faq = FAQChecker(Path(args.faq), embed_fn=lambda a, b: 0.0)
    print(f"FAQ 条目：{len(faq.entries)}")
    for row in faq.hit_report():
        print(f"  {row['hits']:>4}  {row['id']}  {row['question'][:40]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    load_env()
    p = argparse.ArgumentParser(prog="rag-agent", description="投研 RAG 知识库问答")
    p.add_argument("--index", default=str(DEFAULT_INDEX))
    p.add_argument("--faq", default=str(DEFAULT_FAQ))
    p.add_argument("--dim", type=int, default=1024)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--faq-threshold", type=float, default=0.9)
    p.add_argument("--offline", action="store_true", help="用本地 hash embedding，不调 API")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("index", help="建索引")
    pi.add_argument("--dir", required=True)
    pi.add_argument("--out", default=str(DEFAULT_INDEX))
    pi.add_argument("--chunk-size", type=int, default=500)
    pi.add_argument("--overlap", type=int, default=50)
    pi.set_defaults(func=cmd_index)

    pa = sub.add_parser("ask", help="提问")
    pa.add_argument("query")
    pa.add_argument("--company")
    pa.add_argument("--filter", action="append", help="如 --filter year=2024")
    pa.set_defaults(func=cmd_ask)

    ps = sub.add_parser("stats", help="FAQ 命中统计")
    ps.set_defaults(func=cmd_stats)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
