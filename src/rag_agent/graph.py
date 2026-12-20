"""轻量确定性知识图谱 sidecar：公司 ↔ 证券代码 ↔ 报告/指标，用于实体解析与查询扩展。

【为什么存在】完整 GraphRAG 需要 LLM 抽取实体关系，而本项目的语料本来就是从 qframe
  结构化数据导出的；用确定性规则从 index/摘要中抽取“公司-代码-报告-指标”即可：
    - 证券代码查询（sz002142 / sh600519）直接解析成公司过滤条件
    - 单一公司名的无过滤问题自动补公司过滤，降低跨公司模板混淆
  随 release 一起生成 graph.json.gz，运行时可回退内存重建。
【功能】
  - EntityGraph.from_rows()/save()/load(): 构建与读写
  - EntityGraph.resolve_query(query, filter): 返回 (effective_filter, info)
  - CLI: python -m rag_agent.graph build/validate --index ...
【口径】只记录能确定性抽取的字段，不做推断；图谱仅用于“缩小/增强候选”，不直接生成答案。
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
from pathlib import Path
from typing import Iterable

GRAPH_SIDECAR_NAME = "graph.json.gz"
_CODE_RE = re.compile(r"(?:sh|sz|bj)\d{6}", re.IGNORECASE)


class EntityGraph:
    """【功能】确定性实体关系图（公司/代码/报告/指标），内存结构很小"""

    def __init__(self, *, companies: dict, codes: dict, reports: dict):
        self.companies = companies  # company -> {codes, reports, metrics?}
        self.codes = codes          # lowercase code -> company
        self.reports = reports      # source -> {company, code, year, doc_type}

    @classmethod
    def from_rows(cls, rows: Iterable[dict]) -> "EntityGraph":
        """【功能】从 index.jsonl 行构建：扫描证券代码、报告元数据与指标字段"""
        companies: dict[str, dict] = {}
        codes: dict[str, str] = {}
        reports: dict[str, dict] = {}
        merged_text: dict[str, list[str]] = {}
        meta_of: dict[str, dict] = {}
        for row in rows:
            meta = row.get("metadata") or {}
            source = str(meta.get("source") or "")
            company = str(meta.get("company") or "")
            if not source or not company:
                continue
            meta_of.setdefault(source, meta)
            merged_text.setdefault(source, []).append(str(row.get("text") or ""))
        for source, texts in merged_text.items():
            meta = meta_of[source]
            company = str(meta.get("company") or "")
            text = "\n".join(texts)
            code_match = _CODE_RE.search(text)
            code = code_match.group(0).lower() if code_match else ""
            node = companies.setdefault(company, {"codes": [], "reports": []})
            if code and code not in node["codes"]:
                node["codes"].append(code)
                codes[code] = company
            if source not in node["reports"]:
                node["reports"].append(source)
            reports[source] = {
                "company": company,
                "code": code,
                "year": str(meta.get("year") or ""),
                "doc_type": str(meta.get("doc_type") or ""),
            }
        companies_list = sorted(companies.items())
        companies_sorted = {
            c: {"codes": sorted(v["codes"]), "reports": sorted(v["reports"])}
            for c, v in companies_list
        }
        return cls(companies=companies_sorted, codes=dict(sorted(codes.items())),
                   reports=reports)

    def info(self) -> dict:
        return {
            "companies": len(self.companies),
            "codes": len(self.codes),
            "reports": len(self.reports),
        }

    def resolve_query(self, query: str, filter: dict | None = None) -> tuple[dict | None, dict]:
        """
        【功能】按查询中的证券代码/公司名解析出更精确的元数据过滤
        【规则】
          - 显式 filter 里的 company 优先，不被覆盖
          - 查询含代码且映射到公司 → 无 company 过滤时补充 company
          - 查询不含代码、但恰好提到图谱中的 1 家公司 → 无 company 过滤时补充 company
          - 提到多家公司（对比类问题）不自动收窄，避免漏掉另一家公司
        【返回】(effective_filter, info)
        """
        effective = dict(filter) if filter else None
        info: dict = {"company_from": "", "companies_mentioned": []}
        if effective and effective.get("company"):
            return effective, info

        q = (query or "").lower()
        code_company = ""
        for code in _CODE_RE.findall(q):
            company = self.codes.get(code.lower())
            if company:
                code_company = company
                break
        if code_company:
            effective = dict(effective or {})
            effective["company"] = code_company
            info["company_from"] = "code"
            info["companies_mentioned"] = [code_company]
            return effective, info

        mentioned = [c for c in self.companies if c and c.lower() in q]
        if len(mentioned) == 1:
            effective = dict(effective or {})
            effective["company"] = mentioned[0]
            info["company_from"] = "name"
            info["companies_mentioned"] = mentioned
            return effective, info
        if len(mentioned) > 1:
            info["companies_mentioned"] = sorted(mentioned)
        return effective, info

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        payload = {
            "version": 1,
            "companies": self.companies,
            "codes": self.codes,
            "reports": self.reports,
        }
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as fh:
            json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp, p)

    @classmethod
    def load(cls, path: str | Path) -> "EntityGraph":
        with gzip.open(Path(path), "rt", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("graph sidecar 版本不支持")
        if not all(isinstance(data.get(k), dict) for k in ("companies", "codes", "reports")):
            raise ValueError("graph sidecar 结构损坏")
        return cls(companies=data["companies"], codes=data["codes"], reports=data["reports"])


def build_sidecar(index_path: str | Path, out_path: str | Path | None = None) -> dict:
    from .vectors import read_index_rows

    rows = read_index_rows(index_path)
    graph = EntityGraph.from_rows(rows)
    out = Path(out_path) if out_path else Path(index_path).parent / GRAPH_SIDECAR_NAME
    graph.save(out)
    info = graph.info()
    info.update({"path": str(out), "bytes": out.stat().st_size if out.exists() else 0})
    return info


def validate_sidecar(index_path: str | Path, sidecar_path: str | Path) -> dict:
    from .vectors import read_index_rows

    rows = read_index_rows(index_path)
    graph = EntityGraph.load(sidecar_path)
    # 校验报告数与索引来源数一致（不要求每个 chunk 都出现）
    sources = {
        str((r.get("metadata") or {}).get("source") or "")
        for r in rows if (r.get("metadata") or {}).get("source")
    }
    info = graph.info()
    ok = info["reports"] == len(sources) and info["companies"] > 0
    info.update({"ok": ok, "index_sources": len(sources), "path": str(sidecar_path)})
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="rag-agent 实体图谱 sidecar 工具")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pb = sub.add_parser("build", help="从 index.jsonl 生成 graph sidecar")
    pb.add_argument("--index", required=True)
    pb.add_argument("--out", default="")
    pv = sub.add_parser("validate", help="校验 graph sidecar")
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
