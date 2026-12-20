"""BM25 稀疏检索：给混合召回补上“关键词/数字/代码精确匹配”这一路。

【为什么存在】纯向量检索对中文财务短句里的近义指标、年份、代码和数字不敏感：
  “营业收入/营业总收入”“2024/2025”“研发费用”这些差异在 embedding 空间里很小。
  语料只有几千个 chunk，用纯 Python 实现 BM25 + 紧凑 sidecar 即可，无需 ES/向量库。
【功能】
  - tokenize(): 中文按 bigram 切分，英文/数字/百分比整体保留（零额外依赖）
  - BM25Index.from_rows()/from_texts(): 建索引
  - BM25Index.search(): 支持候选集（元数据过滤后的下标集合）先过滤再打分
  - save()/load(): 紧凑 gzip JSON sidecar（bm25.json.gz），随 release 版本发布
  - CLI: python -m rag_agent.bm25 build/validate --index ... [--out ...]
【口径】
  - 文档下标必须与 index.jsonl 行顺序一致，由调用方（runtime）保证
  - k1=1.5, b=0.75，IDF 用非负的 BM25+ 形式 log(1 + (N-df+0.5)/(df+0.5))
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

TOKENIZER_VERSION = "cjk_bigram_v1"
SIDECAR_NAME = "bm25.json.gz"
DEFAULT_K1 = 1.5
DEFAULT_B = 0.75

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?%?|[\u4e00-\u9fff]+")
# 只去掉高频疑问词/口语 bigram；公司名、指标词、年份数字一律保留
_STOP = frozenset({
    "多少", "什么", "怎么", "如何", "哪些", "哪个", "是否", "请问", "一下",
    "告诉", "这个", "那个", "我们", "你们", "可以", "能否", "是多",
})


def tokenize(text: str) -> list[str]:
    """
    【功能】把文本切成 BM25 词项
    【参数】text: 任意中文/英文/数字文本
    【返回】token 列表；中文连续片段切成 bigram（单字保留），字母数字/百分比整体保留
    【使用方法】tokenize("三花智控2025年研发费用13.74亿元")
      → ["三花","花智","智控","2025","年研","研发","发费","费用","13.74","亿元"]
    【为什么这样写】中文财务语料没有分词依赖时，bigram 对指标名/公司名召回足够好；
      数字与百分比保留整体，才能匹配“2025”“13.74%”这类精确查询
    """
    if not text:
        return []
    out: list[str] = []
    for match in _TOKEN_RE.finditer(text.lower()):
        piece = match.group(0)
        if "\u4e00" <= piece[0] <= "\u9fff":
            if len(piece) == 1:
                if piece not in _STOP:
                    out.append(piece)
            else:
                for i in range(len(piece) - 1):
                    bg = piece[i : i + 2]
                    if bg not in _STOP:
                        out.append(bg)
        else:
            out.append(piece)
    return out


class BM25Index:
    """
    【功能】内存 BM25 倒排索引
    【为什么这样写】倒排表只在 build 时生成一次，查询按词项累加分数；
      allowed 集合让元数据过滤在打分前生效，与向量检索的“先过滤再算”口径一致
    【使用方法】
      idx = BM25Index.from_texts(["贵州茅台营业收入...", "宁德时代营收..."])
      idx.search("贵州茅台 营业收入", top_k=5)
    """

    def __init__(
        self,
        *,
        n_docs: int,
        doc_len: Sequence[int],
        postings: dict[str, Sequence[Sequence[int]]],
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
        tokenizer: str = TOKENIZER_VERSION,
    ):
        if len(doc_len) != n_docs:
            raise ValueError(f"doc_len 数量 {len(doc_len)} 与 n_docs {n_docs} 不一致")
        self.n_docs = int(n_docs)
        self.doc_len = [int(x) for x in doc_len]
        self.postings: dict[str, list[tuple[int, int]]] = {
            str(tok): [(int(idx), int(tf)) for idx, tf in rows]
            for tok, rows in postings.items()
        }
        self.k1 = float(k1)
        self.b = float(b)
        self.tokenizer = tokenizer
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0

    @classmethod
    def from_texts(cls, texts: Sequence[str]) -> "BM25Index":
        """【功能】从文本序列建索引；下标与 texts 顺序一致"""
        doc_len: list[int] = []
        postings: dict[str, list[list[int]]] = {}
        for idx, text in enumerate(texts):
            tokens = tokenize(str(text or ""))
            doc_len.append(len(tokens))
            for token, tf in Counter(tokens).items():
                postings.setdefault(token, []).append([idx, tf])
        return cls(n_docs=len(doc_len), doc_len=doc_len, postings=postings)

    @classmethod
    def from_rows(cls, rows: Iterable[dict]) -> "BM25Index":
        """【功能】从 index.jsonl 行数据建索引（文本字段为 text）"""
        return cls.from_texts([str(r.get("text") or "") for r in rows])

    def search(
        self,
        query: str,
        top_k: int = 20,
        allowed: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """
        【功能】BM25 查询
        【参数】
          query: 用户问题
          top_k: 返回条数上限
          allowed: 候选 chunk 下标集合（None 表示全量）；不在集合内的直接跳过
        【返回】[(chunk_idx, score)]，按 score 降序、同分按下标升序
        【使用方法】idx.search("三花智控 研发费用", top_k=20)
        """
        if self.n_docs == 0 or top_k <= 0:
            return []
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms:
            return []
        avgdl = self.avgdl or 1.0
        scores: dict[int, float] = {}
        for term in terms:
            rows = self.postings.get(term)
            if not rows:
                continue
            df = len(rows)
            idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            for idx, tf in rows:
                if allowed is not None and idx not in allowed:
                    continue
                dl = self.doc_len[idx] if idx < len(self.doc_len) else 0
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / avgdl)
                if denom <= 0:
                    continue
                scores[idx] = scores.get(idx, 0.0) + idf * (tf * (self.k1 + 1.0) / denom)
        ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ordered[:top_k]

    def info(self) -> dict:
        """【功能】索引摘要，供 manifest/健康检查展示（不含正文）"""
        return {
            "n_docs": self.n_docs,
            "avgdl": round(self.avgdl, 2),
            "terms": len(self.postings),
            "tokenizer": self.tokenizer,
            "k1": self.k1,
            "b": self.b,
        }

    def save(self, path: str | Path) -> None:
        """
        【功能】原子写入 gzip JSON sidecar
        【为什么用 gzip】4543 个 chunk 的倒排表 JSON 体积较大，压缩后启动读取更快、占盘更小
        """
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        payload = {
            "version": 1,
            "tokenizer": self.tokenizer,
            "k1": self.k1,
            "b": self.b,
            "n_docs": self.n_docs,
            "doc_len": self.doc_len,
            "postings": {
                tok: [[idx, tf] for idx, tf in rows]
                for tok, rows in self.postings.items()
            },
        }
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as fh:
            json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp, p)

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        """【功能】读取 sidecar；版本/分词器不一致或结构损坏直接抛错（由调用方决定回退重建）"""
        p = Path(path)
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("bm25 sidecar 版本不支持")
        if data.get("tokenizer") != TOKENIZER_VERSION:
            raise ValueError(f"bm25 tokenizer 不匹配：{data.get('tokenizer')}")
        n_docs = int(data.get("n_docs", -1))
        doc_len = data.get("doc_len")
        postings = data.get("postings")
        if n_docs < 0 or not isinstance(doc_len, list) or not isinstance(postings, dict):
            raise ValueError("bm25 sidecar 结构损坏")
        return cls(
            n_docs=n_docs,
            doc_len=doc_len,
            postings=postings,
            k1=float(data.get("k1", DEFAULT_K1)),
            b=float(data.get("b", DEFAULT_B)),
            tokenizer=str(data.get("tokenizer")),
        )


def build_sidecar(index_path: str | Path, out_path: str | Path | None = None) -> dict:
    """
    【功能】从 index.jsonl 生成 bm25.json.gz，默认输出到 index 同目录
    【返回】sidecar 信息（docs/terms/path 等）
    """
    from .vectors import read_index_rows

    index = Path(index_path)
    rows = read_index_rows(index)
    idx = BM25Index.from_rows(rows)
    out = Path(out_path) if out_path else index.parent / SIDECAR_NAME
    idx.save(out)
    info = idx.info()
    info.update({"path": str(out), "bytes": out.stat().st_size if out.exists() else 0})
    return info


def validate_sidecar(index_path: str | Path, sidecar_path: str | Path) -> dict:
    """【功能】校验 sidecar 是否存在、可加载且文档数与 index 一致"""
    from .vectors import read_index_rows

    rows = read_index_rows(index_path)
    idx = BM25Index.load(sidecar_path)
    ok = idx.n_docs == len(rows)
    info = idx.info()
    info.update({"ok": ok, "index_rows": len(rows), "path": str(sidecar_path)})
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="rag-agent BM25 sidecar 工具")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pb = sub.add_parser("build", help="从 index.jsonl 生成 bm25 sidecar")
    pb.add_argument("--index", required=True)
    pb.add_argument("--out", default="")
    pv = sub.add_parser("validate", help="校验 sidecar 与 index 一致")
    pv.add_argument("--index", required=True)
    pv.add_argument("--sidecar", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "build":
        info = build_sidecar(args.index, args.out or None)
        print(json.dumps(info, ensure_ascii=False))
        return 0
    info = validate_sidecar(args.index, args.sidecar)
    print(json.dumps(info, ensure_ascii=False))
    return 0 if info["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
