"""
【为什么存在】提供命令行入口，让投研场景做到"问一句、看到答案和出处"，
  不必先做 UI 就能验证整条链路。三个子命令对应三件日常事：
  建索引、提问、看 FAQ 命中情况。
【功能】
  - index: 目录内 PDF/文本 → 切分 → 三层元数据打标 → 落 data/index.jsonl
  - ask:   提问并按 faq / cache / rag 展示路径、耗时、置信度与出处
  - stats: 列出 FAQ 条目及命中次数，用于淘汰长期零命中的条目
  - load_env(): 以 override=True 加载 .env，避免 shell 残留旧 key 压过配置
【使用方法】
  .venv/bin/python -m rag_agent index --dir data/pdfs
  .venv/bin/python -m rag_agent ask "宁德时代2023年营收" --company 宁德时代
  .venv/bin/python -m rag_agent ask "营收" --filter year=2023
  .venv/bin/python -m rag_agent stats
  # 不花 API 额度跑通链路：
  .venv/bin/python -m rag_agent --offline --dim 128 ask "茅台营收"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import observability as obs
from .embedder import DashScopeEmbedder
from .faq import FAQChecker
from .generator import QwenGenerator
from .metadata import extract_metadata
from .pipeline import Pipeline, contexts_payload
from .splitter import Chunk, split_text
from .vectordb import VectorStore

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INDEX = ROOT / "data" / "index.jsonl"
DEFAULT_FAQ = ROOT / "data" / "faq.jsonl"


def load_env() -> None:
    """
    【功能】加载环境变量（项目 .env 优先，其次天池项目的 .env）
    【为什么这样写】load_dotenv 默认不覆盖已有变量，
      公网 key 与私有工作区 key 同名不同值时，会静默用错那个，表现为 403/401，
      而报错信息完全指不到配置文件。所以必须 override=True
    【使用方法】main() 启动时自动调用
    """
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    for candidate in (ROOT / ".env", Path.home() / "Projects" / "tianchi-table" / ".env"):
        if candidate.exists():
            load_dotenv(candidate, override=True)


def read_pdf(path: Path) -> str:
    """
    【功能】把 PDF 读成纯文本
    【参数】path: PDF 路径
    【返回】str，全文
    【使用方法】read_text() 内部调用
    【为什么这样写】pypdf 是可选依赖，缺了就明确报错并给出安装命令，
      而不是静默返回空字符串——空文本进索引会让后面所有环节都查不出问题
    """
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise SystemExit("需要 pypdf 读 PDF：uv pip install -e '.[pdf]'") from exc
    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def read_text(path: Path) -> str:
    """
    【功能】按扩展名选择读取方式：PDF 走 pypdf，其余按 UTF-8 文本读
    【参数】path: 文件路径
    【返回】str
    【使用方法】read_text(Path("data/pdfs/贵州茅台_2024年报.txt"))
    """
    return path.suffix.lower() == ".pdf" and read_pdf(path) or path.read_text(encoding="utf-8")


def cmd_index(args: argparse.Namespace) -> int:
    """
    【功能】建索引：目录 → 读取 → 切分 → 打元数据 → 写 jsonl
    【参数】args: 含 dir / out / chunk_size / overlap / dim / offline
    【返回】0
    【使用方法】python -m rag_agent index --dir data/pdfs
    【为什么这样写】索引只存原文 + 元数据，不存向量：
      embedding 模型换版本后旧向量就失效了，存原文让向量按需重算，索引与模型解耦。
      同时打印"元数据规则层完全命中 x/y"，这条是监控规则覆盖率的唯一手段
    """
    src_dir = Path(args.dir)
    files = sorted(p for p in src_dir.rglob("*") if p.suffix.lower() in {".pdf", ".txt", ".md"})
    if not files:
        raise SystemExit(f"{src_dir} 下没有可索引的文件")

    # index 阶段只做切分与打标，不需要调 embedding 服务
    chunks: list[Chunk] = []
    meta_rows = []
    for f in files:
        text = read_text(f)
        meta = extract_metadata(str(f.relative_to(src_dir)), text)  # 三层打标
        meta_rows.append(meta)
        for c in split_text(text, chunk_size=args.chunk_size, chunk_overlap=args.overlap):
            merged = dict(meta)
            merged["offset"] = c.start
            chunks.append(Chunk(text=c.text, start=c.start, metadata=merged))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(
                json.dumps(
                    {"text": c.text, "start": c.start, "metadata": c.metadata},
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(f"文件 {len(files)} 个 → chunk {len(chunks)} 个 → {out}")
    covered = sum(
        1 for m in meta_rows if m.get("company") and m.get("year") and m["doc_type"] != "unknown"
    )
    print(f"元数据规则层完全命中：{covered}/{len(meta_rows)}")
    return 0


def load_store(index_path: Path, dim: int, offline: bool) -> VectorStore:
    """
    【功能】从 jsonl 重建内存向量库（带向量缓存）
    【参数】
      index_path: 索引文件路径
      dim: 向量维度
      offline: True 用本地 HashEmbedder，不调 API
    【返回】VectorStore
    【使用方法】build_pipeline() 内部调用
    【为什么这样写】每次运行都重新 embed 全部 chunk 太慢：
      2434 个 chunk 实测要 5 分 23 秒（还烧 API 额度）。
      所以把向量按 (text hash, dim) 缓存到 data/.embed_cache.json，
      命中缓存就跳过 API——冷启动从 5 分钟降到秒级。
    """
    if offline:
        from .embedder import HashEmbedder

        embedder = HashEmbedder(dim=dim)
    else:
        embedder = DashScopeEmbedder(dim=dim)

    cache_path = index_path.parent / f".embed_cache_{'offline' if offline else 'api'}_{dim}.json"
    cache: dict[str, list[float]] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 缓存坏了就当没有，不能拖死主流程
            cache = {}

    store = VectorStore(embed_fn=lambda t: cache.get(_key(t)) or embedder.embed(t))
    if index_path.exists():
        rows = [
            json.loads(line)
            for line in index_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        chunks = [Chunk(text=r["text"], start=r.get("start", 0), metadata=r["metadata"]) for r in rows]

        # 只算缓存里没有的 chunk，算完写回缓存
        missing = [c.text for c in chunks if _key(c.text) not in cache]
        if missing:
            vecs = embedder.embed_batch(missing)
            for text, vec in zip(missing, vecs):
                cache[_key(text)] = list(vec)
            try:
                cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            except Exception:  # noqa: BLE001 写缓存失败不影响本次检索
                pass

        store.add(chunks)
    return store


def _key(text: str) -> str:
    """【功能】向量缓存键：text 的 md5【使用方法】load_store 内部调用"""
    import hashlib

    return hashlib.md5(text.encode("utf-8")).hexdigest()


def build_pipeline(args: argparse.Namespace) -> Pipeline:
    """
    【功能】按命令行参数组装 Pipeline
    【参数】args: 含 index / faq / dim / offline / faq_threshold / top_k
    【返回】Pipeline
    【使用方法】cmd_ask() 内部调用
    【为什么这样写】组装逻辑独立成函数，测试里可以直接造一个离线 Pipeline
    """
    store = load_store(Path(args.index), args.dim, args.offline)
    faq = FAQChecker(
        Path(args.faq),
        embed_fn=lambda a, b: _touch_sim(a, b, args.offline, args.dim),
        threshold=args.faq_threshold,
    )
    generator = (lambda q, c: "（offline 模式不调用 LLM）") if args.offline else QwenGenerator()
    return Pipeline(store=store, faq=faq, generate_fn=generator, top_k=args.top_k)


def _touch_sim(a: str, b: str, offline: bool, dim: int) -> float:
    """
    【功能】FAQ 模糊匹配用的相似度函数
    【参数】
      a: 用户问题
      b: FAQ 条目问题
      offline: True 时退化为"重合字比例"，保证断网也能跑通
      dim: 向量维度
    【返回】float，0~1
    【使用方法】build_pipeline() 内部以闭包注入
    """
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
    """
    【功能】提问并按 faq / cache / rag 展示路径、耗时、置信度与出处
    【参数】args: 含 query / company / filter / json
    【返回】0
    【使用方法】
      python -m rag_agent ask "茅台营收" --company 贵州茅台
      python -m rag_agent ask "茅台营收" --json     # 供 MCP / qframe 子进程解析
    【为什么做 --json】上游（04 MCP、qframe /api/research/ask）需要稳定结构，
      不能靠正则去解析给人看的文本；输出单行 JSON，失败仍走非 0 退出码
    """
    pipeline = build_pipeline(args)
    filt = {}
    for pair in args.filter or []:
        k, _, v = pair.partition("=")
        filt[k] = v
    if args.company:
        filt["company"] = args.company
    res = pipeline.ask(args.query, filter=filt or None)

    if getattr(args, "json", False):
        payload = {
            "ok": True,
            "answer": res.answer,
            "source": res.source,
            "confidence": res.confidence,
            "elapsed_ms": round(res.elapsed_ms, 1),
            "sources": res.sources,
            "contexts": contexts_payload(res.contexts),
            "extra": res.extra,
        }
        print(json.dumps(payload, ensure_ascii=False))
        return 0

    print(f"【{res.source}】{res.elapsed_ms} ms  confidence={res.confidence}")
    print(res.answer)
    if res.sources:
        print("\n出处：")
        for i, s in enumerate(res.sources, 1):
            print(f"  [{i}] {s.get('file')} {s.get('page', '')} {s.get('section', '')}".rstrip())
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    """
    【功能】列出 FAQ 条目及命中次数（升序，零命中排最前）
    【参数】args: 含 faq
    【返回】0
    【使用方法】python -m rag_agent stats
    【为什么这样写】相似度函数不需要，传个返回 0 的空实现即可，
      避免统计命令也去调 embedding 服务
    """
    faq = FAQChecker(Path(args.faq), embed_fn=lambda a, b: 0.0)
    print(f"FAQ 条目：{len(faq.entries)}")
    for row in faq.hit_report():
        print(f"  {row['hits']:>4}  {row['id']}  {row['question'][:40]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """
    【功能】解析命令行并分发到对应子命令
    【参数】argv: 参数列表，None 时取 sys.argv[1:]
    【返回】int 退出码
    【使用方法】
      main(["ask", "茅台营收"])                      # 测试里直接调用
      python -m rag_agent ask "茅台营收"             # 命令行
    """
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
    pa.add_argument("--json", action="store_true", help="输出单行 JSON（供上游程序解析）")
    pa.set_defaults(func=cmd_ask)

    ps = sub.add_parser("stats", help="FAQ 命中统计")
    ps.set_defaults(func=cmd_stats)

    args = p.parse_args(argv)
    try:
        return args.func(args)
    finally:
        obs.flush()


if __name__ == "__main__":
    sys.exit(main())
