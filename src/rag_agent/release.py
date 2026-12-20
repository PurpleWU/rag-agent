"""版本化 release 发布：生成不可变目录并原子切换 current 软链。

【为什么存在】热加载要求新版本“要么完整可见，要么完全不生效”：
  如果直接往 data/ 里覆盖 index.jsonl/vectors.npz，服务可能读到一半新一半旧的索引。
  这里像静态站发布一样：先复制到 releases/<version>/，校验通过后再原子替换 current 软链。
【功能】
  - publish_release(): 从 data 根目录读取 index.jsonl/vectors.npz→校验→复制→写 manifest→切 current
  - CLI: python -m rag_agent.release publish --data-dir data [--version 20261220_1800]
【口径】只复制运行时需要的东西（index.jsonl / vectors.npz / bm25.json.gz /
  manifest.json / faq.jsonl 可选），文档 pdfs 只在构建阶段用；缺向量/维度不一致会直接拒绝发布。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

from .bm25 import SIDECAR_NAME as BM25_SIDECAR_NAME
from .bm25 import BM25Index
from .graph import GRAPH_SIDECAR_NAME, EntityGraph
from .vectors import read_index_rows, validate_vectors


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def publish_release(data_dir: str | Path, version: str | None = None) -> dict:
    """
    【功能】把 data 根目录下的 index/vectors 打包成 releases/<version> 并切换 current
    【参数】
      data_dir: 含 index.jsonl、vectors.npz、可选 faq.jsonl/manifest.json 的目录
      version: 版本号，默认当前时间 YYYYMMDD_HHMMSS
    【返回】manifest dict
    【为什么先校验】损坏的新版本绝不能上线；校验失败时旧 current 保持不变
    """
    base = Path(data_dir)
    index_path = base / "index.jsonl"
    vectors_path = base / "vectors.npz"
    if not index_path.exists():
        raise FileNotFoundError(f"缺少 {index_path}")
    if not vectors_path.exists():
        raise FileNotFoundError(f"缺少 {vectors_path}")

    check = validate_vectors(index_path, vectors_path)
    if not check["ok"]:
        raise ValueError(f"新版本缺少 {len(check['missing'])} 个 chunk 向量，拒绝发布")

    ver = version or datetime.now().strftime("%Y%m%d_%H%M%S")
    releases = base / "releases"
    releases.mkdir(parents=True, exist_ok=True)
    dest = releases / ver
    if dest.exists():
        raise FileExistsError(f"版本 {ver} 已存在：{dest}")

    tmp = releases / f".tmp_{ver}_{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        shutil.copy2(index_path, tmp / "index.jsonl")
        shutil.copy2(vectors_path, tmp / "vectors.npz")
        if (base / "faq.jsonl").exists():
            shutil.copy2(base / "faq.jsonl", tmp / "faq.jsonl")

        # 混合检索所需的 BM25 sidecar：随版本一起生成，运行时不再重复建
        index_rows = read_index_rows(index_path)
        bm25_idx = BM25Index.from_rows(index_rows)
        bm25_idx.save(tmp / BM25_SIDECAR_NAME)
        bm25_info = bm25_idx.info()
        graph = EntityGraph.from_rows(index_rows)
        graph.save(tmp / GRAPH_SIDECAR_NAME)
        graph_info = graph.info()

        src_manifest = (
            _read_json(base / "_manifest.json")
            or _read_json(base / "manifest.json")
            or _read_json(base / "pdfs" / "_manifest.json")
        )
        total_docs = src_manifest.get("total_docs") or src_manifest.get("docs")
        if not total_docs:
            # 从索引里统计唯一 source，避免 manifest.json 缺字段时显示 0 篇
            sources = set()
            with index_path.open(encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        meta = (json.loads(line).get("metadata") or {})
                    except ValueError:
                        continue
                    if meta.get("source"):
                        sources.add(meta["source"])
            total_docs = len(sources)
        manifest = {
            "version": ver,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "chunks": check["chunks"],
            "unique_chunks": check["unique_chunks"],
            "vector_count": check["vectors"],
            "dim": check["dims"][0] if check["dims"] else 0,
            "total_docs": total_docs,
            "companies": src_manifest.get("companies"),
            "bm25": {
                "file": BM25_SIDECAR_NAME,
                "docs": bm25_info["n_docs"],
                "terms": bm25_info["terms"],
                "tokenizer": bm25_info["tokenizer"],
            },
            "graph": {
                "file": GRAPH_SIDECAR_NAME,
                **graph_info,
            },
        }
        (tmp / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)

    # 原子切换 current → releases/<ver>（相对软链，整个 data 目录可整体搬走）
    link_tmp = base / f".current_{os.getpid()}"
    if link_tmp.exists() or link_tmp.is_symlink():
        link_tmp.unlink()
    os.symlink(Path("releases") / ver, link_tmp)
    os.replace(link_tmp, base / "current")
    manifest["release_dir"] = str(dest)
    manifest["current"] = str(base / "current")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="rag-agent release 发布工具")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("publish", help="发布新 release 并切 current")
    pp.add_argument("--data-dir", default="data")
    pp.add_argument("--version", default="")
    args = ap.parse_args(argv)
    manifest = publish_release(args.data_dir, args.version or None)
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
