"""
【为什么存在】手写项目讲解页会很快和代码脱节：模块改了、测试数加了，页面还停在旧数据。
  改成"模板 + 生成器"：目录树、覆盖率、用例数、代码片段都从当前仓库实时生成，
  重跑一次即同步，面试被追问时也拿得出可复现的生成过程。
【功能】
  - tree(): 扫描仓库生成带行数的目录树
  - section_html(): 按 MODULES 清单渲染每个模块的作用 / 为什么存在 / 怎么用 / 代码
  - main(): 跑一遍 pytest 取真实覆盖率与用例数，套进模板并内联 mermaid
【使用方法】
  .venv/bin/python scripts/build_doc_page.py
  # 产出 docs/项目讲解.html；该文件被 .gitignore 忽略，不进版本库
  # 修改页面内容：改 MODULES 清单或 scripts/build_doc_page.tpl.html 后重跑
"""

from __future__ import annotations

import json
import subprocess
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "rag_agent"
OUT = ROOT / "docs" / "项目讲解.html"
# 本地已有的 mermaid 打包文件，内联进页面以支持离线渲染
MERMAID = Path.home() / "Projects" / "invest-agent" / "docs" / "mermaid.min.js"


def line_count(p: Path) -> int:
    """【功能】统计文件行数，用于目录树展示【使用方法】tree() 内部调用"""
    return len(p.read_text(encoding="utf-8").splitlines())


def tree() -> str:
    """
    【功能】扫描仓库生成带层级符号的目录树，源码与测试文件附行数
    【返回】str，可直接放进 <pre> 展示
    【使用方法】html.replace("{{TREE}}", escape(tree()))
    """
    skip = {"__pycache__", ".venv", ".git", ".pytest_cache", "node_modules"}
    lines: list[str] = ["rag-agent/"]

    def walk(d: Path, prefix: str = "") -> None:
        """【功能】递归子目录，用 ├── / └── 画分支【使用方法】tree() 内部调用"""
        entries = sorted(
            [e for e in d.iterdir() if e.name not in skip and not e.name.startswith(".")],
            key=lambda e: (e.is_file(), e.name),
        )
        for i, e in enumerate(entries):
            last = i == len(entries) - 1
            branch = "└── " if last else "├── "
            if e.is_dir():
                lines.append(f"{prefix}{branch}{e.name}/")
                walk(e, prefix + ("    " if last else "│   "))
            else:
                extra = ""
                if e.parent == SRC:
                    extra = f"        {line_count(e)} 行"
                elif e.suffix == ".py" and e.parent.name in {"tests", "scripts"}:
                    extra = f"        {line_count(e)} 行"
                lines.append(f"{prefix}{branch}{e.name}{extra}")

    walk(ROOT)
    return "\n".join(lines)


MODULES = [
    {
        "file": "metadata.py",
        "role": "元数据三层打标：给每个 chunk 打上公司、年份、文档类型、章节",
        "why": "投研检索的瓶颈不是『找不到』而是『找错了公司/年份』。有了标签可以先过滤再算相似度，"
               "候选集砍掉大半而准确率不降；但全用 LLM 打标成本太高，所以规则优先、LLM 只兜底。",
        "use": "extract_metadata(pdf_path, text, llm=None) -> dict\n"
               "在 index 阶段调用：meta = extract_metadata(name, text); 然后塞进 chunk.metadata",
        "symbols": ["parse_filename", "_strip_suffixes", "fill_missing_by_llm"],
    },
    {
        "file": "splitter.py",
        "role": "把长文切成可检索片段，按句末标点断开并保留重叠",
        "why": "硬切会把答案斩成两半。优先在『。！？；』后断开，答案大概率落在同一块里；"
               "重叠是为了让跨块的信息在两块里都出现，召回时至少有一块能命中。",
        "use": "chunks = split_text(text, chunk_size=500, chunk_overlap=50)\n"
               "返回 list[Chunk]，Chunk 有 text / start / metadata 三个字段",
        "symbols": ["split_text"],
    },
    {
        "file": "embedder.py",
        "role": "文本转向量：生产用 DashScope text-embedding-v3，测试用本地 HashEmbedder",
        "why": "单测依赖外部 API 会慢且会因网络抖动变红。把 embedding 抽成可注入的 callable，"
               "测试注入确定性实现，生产注入真实服务——同一套代码两种运行方式。",
        "use": "emb = DashScopeEmbedder()          # 读 .env 的 DASHSCOPE_API_KEY\n"
               "vec = emb.embed(\"营收是多少\")     # → list[float]，已归一化\n"
               "测试场景：HashEmbedder(dim=64).embed",
        "symbols": ["HashEmbedder", "DashScopeEmbedder"],
    },
    {
        "file": "vectordb.py",
        "role": "内存向量库：先按元数据过滤，再算相似度排序",
        "why": "这是整套系统最直接的性能杠杆。过滤在前意味着相似度计算只发生在候选子集上，"
               "过滤掉 80% 就省掉 80% 的算力，而且结果与全量检索后再过滤完全等价。",
        "use": "store = VectorStore(embed_fn=emb.embed)\n"
               "store.add(chunks)\n"
               "store.search(\"营收\", top_k=5, filter={\"company\": \"贵州茅台\"})  # → [(Chunk, score)]",
        "symbols": ["VectorStore", "_matches"],
    },
    {
        "file": "faq.py",
        "role": "预设答案：精确 → 向量模糊（带语义护栏）→ 模板填槽",
        "why": "投研问答高度集中，同一意图有无数种问法。命中预置答案可以彻底跳过检索与 LLM，"
               "既快又准。但模糊匹配风险极高：实测『净利润是多少』与『营收是多少』相似度 0.9635，"
               "比合法缩写『茅台2024营收』的 0.9435 还高——只靠阈值必串台，必须加语义护栏。",
        "use": "checker = FAQChecker(\"data/faq.jsonl\", embed_fn=cosine_sim, threshold=0.9)\n"
               "hit = checker.check(\"贵州茅台2024年营收是多少\")\n"
               "→ {\"answer\", \"sources\", \"match_type\", \"score\"} 或 None\n"
               "checker.add(question, answer, sources=[...])  # sources 为空直接 ValueError",
        "symbols": ["_check_fuzzy", "_semantically_compatible", "metrics_of"],
    },
    {
        "file": "pipeline.py",
        "role": "编排：FAQ → 缓存 → 过滤检索 → 生成，统一返回带出处的 Answer",
        "why": "顺序本身就是设计决策。FAQ 放最前，因为它是唯一能做到『零 token 且答案确定』的路径；"
               "缓存紧随其后，比 FAQ 便宜但只覆盖重复问题。把顺序写死在编排层，"
               "任何一个组件都不需要知道其他组件的存在。",
        "use": "p = Pipeline(store=store, faq=checker, generate_fn=QwenGenerator())\n"
               "ans = p.ask(\"宁德时代2023年营收\", filter={\"company\": \"宁德时代\"})\n"
               "→ Answer(answer, sources, contexts, source, confidence, elapsed_ms)\n"
               "p.stats()  # → {\"faq\": n, \"cache\": n, \"rag\": n}",
        "symbols": ["ask", "_cache_key", "_dedupe_sources"],
    },
    {
        "file": "generator.py",
        "role": "Qwen 生成层：把检索片段拼成带编号的上下文，强制回答带引用",
        "why": "没有编号，模型就无法标注出处，回答也无法核查。编号顺序必须与 sources 一致，"
               "否则用户点开 [2] 看到的是另一份文件。system prompt 明确禁止编数字，"
               "因为投研场景里一个错的数字比一句『资料不足』危险得多。",
        "use": "gen = QwenGenerator()\n"
               "answer = gen(\"宁德时代2023年营收\", contexts)   # 可调用对象，直接喂给 Pipeline",
        "symbols": ["build_prompt", "QwenGenerator"],
    },
    {
        "file": "cli.py",
        "role": "命令行入口：index 建索引、ask 提问、stats 看 FAQ 命中",
        "why": "投研场景下用户要的是『问一句、看到答案和出处』，不需要 UI。"
               "先做 CLI 能最快验证链路；Streamlit 页面等指标稳定后再加。",
        "use": ".venv/bin/python -m rag_agent index --dir data/pdfs\n"
               ".venv/bin/python -m rag_agent ask \"宁德时代2023年营收\" --company 宁德时代\n"
               ".venv/bin/python -m rag_agent stats\n"
               "加 --offline 用本地 hash embedding，不花 API 额度",
        "symbols": ["load_env", "cmd_index"],
    },
]


def extract_symbols(filename: str, names: list[str]) -> str:
    """
    【功能】从源文件里按名字抽出顶层函数/类的完整源码（含 docstring 与注释）
    【参数】
      filename: src/rag_agent 下的文件名
      names: 要抽取的函数名/类名
    【返回】str，拼接后的源码；找不到的符号会在结果中显式标注
    【使用方法】extract_symbols("faq.py", ["_check_fuzzy"])
    【为什么这样写】页面里的代码必须与仓库真实代码一致。
      手抄一份副本迟早会与实现脱节；直接从源码抽取，改代码后重跑脚本页面即同步
    """
    import ast

    src = (SRC / filename).read_text(encoding="utf-8")
    tree = ast.parse(src)
    lines = src.splitlines()
    segments = []
    # 顶层节点 + 类内方法都要找：_check_fuzzy / ask 都是类方法
    candidates = list(tree.body)
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            candidates.extend(node.body)

    for name in names:
        found = False
        for node in candidates:
            if getattr(node, "name", None) == name:
                # decorator 行也要带上（如 @dataclass）
                start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
                segments.append("\n".join(lines[start - 1 : node.end_lineno]))
                found = True
                break
        if not found:
            segments.append(f"# [未找到 {name}]")
    return "\n\n\n".join(segments)


def section_html() -> str:
    """
    【功能】按 MODULES 清单渲染每个模块的章节：作用 / 为什么存在 / 怎么用 / 关键代码
    【返回】str，可直接嵌进模板的 {{MODULES}} 位置
    【使用方法】html.replace("{{MODULES}}", section_html())
    【为什么这样写】所有取自代码的字符串都过 escape()，
      否则一句 </div> 就能把整页结构打乱
    """
    parts = []
    for i, m in enumerate(MODULES, 1):
        parts.append(f"""
<section class="mod" id="mod-{i}">
  <h3><span class="num">{i}</span>{m['file']}</h3>
  <p class="role">{m['role']}</p>
  <div class="grid">
    <div class="card why"><h4>为什么存在</h4><p>{escape(m['why'])}</p></div>
    <div class="card use"><h4>怎么用</h4><pre class="inline">{escape(m['use'])}</pre></div>
  </div>
  <h4>关键代码与注释</h4>
  <pre class="code">{escape(extract_symbols(m['file'], m['symbols']))}</pre>
</section>""")
    return "\n".join(parts)


def main() -> int:
    """
    【功能】跑 pytest 取真实测试数与覆盖率，填入模板并写出讲解页
    【返回】0
    【使用方法】python scripts/build_doc_page.py
    【为什么这样写】覆盖率与用例数必须现场跑出来，
      写死在页面里的话，代码一改数字就变假，讲解页立刻失去可信度
    """
    test_out = subprocess.run(
        [str(ROOT / ".venv" / "bin" / "python"), "-m", "pytest", "-q", "--cov=rag_agent",
         "--cov-report=term"], cwd=ROOT, capture_output=True, text=True
    ).stdout
    cov_rows = []
    for line in test_out.splitlines():
        if line.startswith("src/rag_agent/") or line.startswith("TOTAL"):
            cov_rows.append(line.strip())
    passed = next((l for l in test_out.splitlines() if "passed" in l), "")
    cov_table = "\n".join(
        f"<tr><td>{r.split()[0].replace('src/rag_agent/', '')}</td>"
        f"<td>{r.split()[1]}</td><td>{r.split()[2]}</td><td><b>{r.split()[3]}</b></td></tr>"
        for r in cov_rows if len(r.split()) >= 4
    )

    html = HTML_TEMPLATE.replace("{{TREE}}", escape(tree()))
    html = html.replace("{{MODULES}}", section_html())
    html = html.replace("{{PASSED}}", escape(passed))
    html = html.replace("{{COV}}", cov_table)
    # mermaid 内联：页面离线也能渲染，不依赖 CDN
    html = html.replace("/*__MERMAID__*/", MERMAID.read_text(encoding="utf-8") if MERMAID.exists() else "")
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({len(html) // 1024} KB), mermaid inline: {MERMAID.exists()}")
    return 0


HTML_TEMPLATE = open(Path(__file__).with_suffix(".tpl.html"), encoding="utf-8").read()

if __name__ == "__main__":
    sys.exit(main())
