"""
【为什么存在】评估需要真实年报全文，本地只有两份手写样例，覆盖不了元数据规则与检索。
  直接从巨潮资讯（cninfo）拉真实年报，落成 txt 进 data/pdfs，后续评估可重复跑。
【功能】
  - 按股票代码查公司 orgId
  - 拉最近若干年年报列表，下载 PDF
  - 用 pypdf 抽文本，去掉页眉页脚等噪音，写成 {公司}_{年份}{类型}.txt
【使用方法】
  .venv/bin/python scripts/fetch_annual_reports.py --codes 600519 000858 300750 --years 2023 2024
  # 产物落在 data/pdfs/，命名符合元数据规则层约定
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "pdfs"
CACHE = ROOT / "data" / ".pdf_cache"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
API = "http://www.cninfo.com.cn/new/hisAnnouncement/query"


def lookup_org(code: str) -> tuple[str, str]:
    """
    【功能】股票代码 -> (orgId, 公司简称)
    【参数】code: 6 位股票代码
    【返回】tuple[str, str]
    【使用方法】org, name = lookup_org("600519")  # ("gssh0600519", "贵州茅台")
    """
    r = requests.post(
        "http://www.cninfo.com.cn/new/information/topSearch/detailOfQuery",
        data={"keyWord": code, "maxSecNum": 10, "maxListNum": 10},
        headers=UA,
        timeout=30,
    )
    r.raise_for_status()
    items = r.json().get("keyBoardList") or []
    for it in items:
        if it.get("code") == code:
            return it["orgId"], it["zwjc"].strip()
    raise RuntimeError(f"查不到 {code} 的 orgId")


def list_annual(org: str, code: str, year: int, pages: int = 3) -> list[dict]:
    """
    【功能】列出一家公司某年的"年度报告"公告
    【参数】org: orgId；code: 股票代码；year: 年报所属年度；pages: 最多翻几页
    【返回】list[dict]，含 title / url / secName
    【使用方法】list_annual(org, "600519", 2024)
    【为什么这样写】两个坑：
      1) 年报在次年 3-4 月披露，按 secDate=year 过滤会拿到别的年度——
         必须按标题里的年份匹配（"贵州茅台2024年年度报告"）
      2) 标题里还有摘要/英文版/修订版，都要排除，否则会下到一堆无关文件
    """
    anns: list[dict] = []
    # 搜索区间要覆盖次年：2024 年报在 2025 年披露，2025 年报在 2026 年披露
    for y in (year, year + 1):
        for p in range(1, pages + 1):
            payload = {
                "pageNum": p,
                "pageSize": 30,
                "column": "szse",
                "tabName": "fulltext",
                "plate": "",
                "stock": f"{code},{org}",
                "searchkey": "",
                "secDate": f"{y}-01-01~{y}-12-31",
                "category": "category_ndbg_szsh",
                "isHLtitle": "true",
            }
            r = requests.post(API, data=payload, headers=UA, timeout=30)
            r.raise_for_status()
            data = r.json()
            anns.extend(data.get("announcements") or [])
            if not data.get("hasMore"):
                break
            time.sleep(0.6)
    return _pick(anns, year)


def _pick(anns: list[dict], year: int) -> list[dict]:
    """
    【功能】从公告列表里挑出"该年度"的正式年报
    【参数】anns: 原始公告列表；year: 目标年度
    【返回】list[dict]，只保留标题年份匹配且非摘要/英文/修订的条目
    【使用方法】_pick(anns, 2024)
    """
    out = []
    pattern = re.compile(rf"(?<!\d){year}\s*年\s*年度报告")
    for a in anns:
        title = a.get("announcementTitle", "")
        if not pattern.search(title):
            continue
        if any(x in title for x in ("摘要", "英文", "English", "修订", "更正", "已取消")):
            continue
        out.append(
            {
                "title": title,
                "url": "http://static.cninfo.com.cn/" + a["adjunctUrl"],
                "secName": a.get("secName", "").strip(),
            }
        )
    return out


def download(url: str, dest: Path) -> Path:
    """
    【功能】下载 PDF（带本地缓存，重复跑不重复下）
    【参数】url: 文件地址；dest: 缓存路径
    【返回】Path
    【使用方法】download(url, CACHE / "x.pdf")
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest
    r = requests.get(url, headers=UA, timeout=120)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return dest


def pdf_to_text(pdf: Path) -> str:
    """
    【功能】PDF 抽文本并清理噪音（页码行、连续空行）
    【参数】pdf: PDF 路径
    【返回】str
    【使用方法】text = pdf_to_text(CACHE / "x.pdf")
    """
    from pypdf import PdfReader

    reader = PdfReader(str(pdf))
    pages = []
    for page in reader.pages:
        t = page.extract_text() or ""
        # 去掉纯页码行和页眉里常见的水印行
        t = re.sub(r"^\s*\d{1,4}\s*$", "", t, flags=re.MULTILINE)
        t = re.sub(r"^\s*第\s*\d+\s*页.*$", "", t, flags=re.MULTILINE)
        pages.append(t)
    text = "\n".join(pages)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def main() -> int:
    """
    【功能】批量下载年报并转成符合命名约定的 txt
    【返回】0
    【使用方法】
      python scripts/fetch_annual_reports.py --codes 600519 000858 --years 2023 2024
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", nargs="+", required=True, help="股票代码，如 600519 000858")
    ap.add_argument("--years", nargs="+", type=int, required=True, help="年报年份，如 2023 2024")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = []
    for code in args.codes:
        try:
            org, name = lookup_org(code)
        except Exception as e:
            print(f"[skip] {code}: {e}")
            continue
        print(f"{code} {name}")
        for year in args.years:
            try:
                anns = list_annual(org, code, year)
            except Exception as e:
                print(f"  {year}: 列表失败 {e}")
                continue
            if not anns:
                print(f"  {year}: 无年度报告")
                continue
            ann = anns[0]  # 取最新一条
            target = OUT_DIR / f"{name}_{year}年报.txt"
            if target.exists() and target.stat().st_size > 20_000:
                print(f"  {year}: 已存在，跳过")
                done.append(str(target.name))
                continue
            try:
                pdf = download(ann["url"], CACHE / f"{code}_{year}.pdf")
                text = pdf_to_text(pdf)
                if len(text) < 20_000:
                    print(f"  {year}: 抽到的文本只有 {len(text)} 字，可能是扫描件，跳过")
                    continue
                target.write_text(text, encoding="utf-8")
                print(f"  {year}: OK {len(text):,} 字 → {target.name}")
                done.append(str(target.name))
            except Exception as e:
                print(f"  {year}: 失败 {e}")
            time.sleep(1.0)

    print(f"\n完成 {len(done)} 份：")
    for d in done:
        print("  ", d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
