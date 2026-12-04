"""生成项目讲解页 docs/项目讲解.html。

讲解页不提交 git（见 .gitignore），内容全部从当前代码与测试结果生成，
避免文档与实现漂移。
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
MERMAID = Path.home() / "Projects" / "invest-agent" / "docs" / "mermaid.min.js"


def line_count(p: Path) -> int:
    return len(p.read_text(encoding="utf-8").splitlines())


def tree() -> str:
    skip = {"__pycache__", ".venv", ".git", ".pytest_cache", "node_modules"}
    lines: list[str] = ["rag-agent/"]

    def walk(d: Path, prefix: str = "") -> None:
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
        "use": "extract_metadata(pdf_path, text, llm=None) → dict\n"
               "在 index 阶段调用：meta = extract_metadata(name, text); 然后把 meta 塞进 chunk.metadata",
        "code": '''def parse_filename(filename: str) -> dict:
    """第一层：从文件名提取 company / year / doc_type。

    约定格式 ``{公司}_{年份}{文档类型}.pdf``，但下划线只是可选分隔符：
    ``五粮液2022季报.pdf`` 也要能剥出公司名。
    """
    stem = Path(filename).stem
    company = _strip_suffixes(stem) or None      # 公司名：见下方 _strip_suffixes
    m = _YEAR_RE.search(stem)                    # 只认 20xx，1999 不会被当年份
    year = m.group(1) if m else None

    doc_type = "unknown"                         # 类型走关键词表，命中即返回
    for kw, dt in DOC_TYPE_KEYWORDS.items():
        if kw in stem:
            doc_type = dt
            break
    return {"company": company, "year": year, "doc_type": doc_type}


def _strip_suffixes(stem: str) -> str:
    """有下划线就取整段，绝不语义剥离。

    坑：``行业新闻_2025.txt`` 若按"新闻"关键词剥离，公司名会变成"行业"。
    """
    if "_" in stem:
        return stem.split("_", 1)[0].strip()
    head = _YEAR_RE.sub("", stem)
    for kw in DOC_TYPE_KEYWORDS:
        head = head.replace(kw, "")
    return head.strip(" -_.·")


def fill_missing_by_llm(text: str, metadata: dict, llm: Callable[[str], str]) -> dict:
    """第三层：仅对缺失字段调用 LLM 兜底。

    存在原因：规则覆盖 90%，剩下的 10% 命名无规律，只能让模型从正文推断。
    但索引是批量任务，一次 API 抖动不能让整批失败——所以异常与脏 JSON 全部静默吞掉，
    最差退化为字段留空。同时只补 missing 字段、不覆盖规则层已确定的结论。
    """
    missing = [f for f in _LLM_FIELDS if not metadata.get(f)]
    if not missing:
        return metadata                     # 字段齐了就不花钱调 LLM

    prompt = ("从下文中提取这些字段：" + "、".join(missing)
              + "。只返回 JSON 对象，键名用英文（company/year/doc_type），不要解释。\\n\\n"
              + f"正文：\\n{text[:800]}")

    try:
        raw = llm(prompt)
        payload = json.loads(_FENCE_RE.sub("", raw or "").strip())   # 去掉 ```json 围栏
    except Exception:
        return metadata                     # 调用失败/返回非 JSON：保留原值

    if not isinstance(payload, dict):
        return metadata

    for field in missing:                   # 只写缺失字段，不动已确定的值
        if payload.get(field):
            metadata[field] = str(payload[field])
    return metadata''',
    },
    {
        "file": "splitter.py",
        "role": "把长文切成可检索片段，按句末标点断开并保留重叠",
        "why": "硬切会把答案斩成两半。优先在『。！？；』后断开，答案大概率落在同一块里；"
               "重叠是为了让跨块的信息在两块里都出现，召回时至少有一块能命中。",
        "use": "chunks = split_text(text, chunk_size=500, chunk_overlap=50)\n"
               "返回 list[Chunk]，Chunk 有 text / start / metadata 三个字段",
        "code": '''def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[Chunk]:
    """把文本切成若干 Chunk。

    存在原因：向量检索的单位是 chunk，块太大信噪比低、块太小语义碎片化。
    句末断开的目的是保住句子完整性；重叠是给跨块信息留兜底。
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须为正数")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须满足 0 <= overlap < chunk_size")
    if not text.strip():
        return []

    chunks, start, n = [], 0, len(text)
    while start < n:
        hard_end = min(start + chunk_size, n)
        if hard_end == n:
            end = n
        else:
            # 只在后半段找断点：前半段断开会产生大量过碎的块
            end = _find_break(text, start, hard_end, start + chunk_size // 2)
        piece = text[start:end]
        if piece.strip():
            chunks.append(Chunk(text=piece, start=start))
        if end >= n:
            break
        # 回退 overlap 个字开始下一块，保证相邻块有重叠
        start = max(end - chunk_overlap, start + 1)
    return chunks''',
    },
    {
        "file": "embedder.py",
        "role": "文本转向量：生产用 DashScope text-embedding-v3，测试用本地 HashEmbedder",
        "why": "单测依赖外部 API 会慢且会因网络抖动变红。把 embedding 抽成可注入的 callable，"
               "测试注入确定性实现，生产注入真实服务——同一套代码两种运行方式。",
        "use": "emb = DashScopeEmbedder()          # 读 .env 的 DASHSCOPE_API_KEY\n"
               "vec = emb.embed(\"营收是多少\")     # → list[float]，已归一化\n"
               "测试场景：HashEmbedder(dim=64).embed",
        "code": '''class HashEmbedder:
    """字符级 hash 向量，纯本地、可复现。

    存在原因：单测不能打真实 API，也不能让测试因为网络抖动而红。
    只要求满足"同词比异词更近"这一层性质，不追求语义质量。
    """
    def __init__(self, dim: int = 64):
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for ch in text:
            h = hashlib.md5(ch.encode()).digest()
            idx = int.from_bytes(h[:4], "big") % self.dim
            vec[idx] += 1.0 if h[4] % 2 == 0 else -1.0
        return _normalize(vec)


class DashScopeEmbedder:
    """生产实现。base_url 若带私有 MaaS 路径（/api/v1），要换成 /compatible-mode/v1，
    否则 SDK 不认——踩过的坑。"""
    def embed_batch(self, texts):
        # DashScope 单次最多 10 条，必须分批
        out = []
        for i in range(0, len(texts), self.batch_size):
            resp = self._client.embeddings.create(
                model=self.model, input=list(texts[i:i + self.batch_size]),
                dimensions=self.dim, encoding_format="float")
            out.extend([list(d.embedding) for d in sorted(resp.data, key=lambda d: d.index)])
        return out''',
    },
    {
        "file": "vectordb.py",
        "role": "内存向量库：先按元数据过滤，再算相似度排序",
        "why": "这是整套系统最直接的性能杠杆。过滤在前意味着相似度计算只发生在候选子集上，"
               "过滤掉 80% 就省掉 80% 的算力，而且结果与全量检索后再过滤完全等价。",
        "use": "store = VectorStore(embed_fn=emb.embed)\n"
               "store.add(chunks)\n"
               "store.search(\"营收\", top_k=5, filter={\"company\": \"贵州茅台\"})  # → [(Chunk, score)]",
        "code": '''def search(self, query: str, top_k: int = 20, filter: dict | None = None):
    """带元数据过滤的相似度检索。

    存在原因：过滤放在相似度计算之前，是本项目最直接的性能杠杆。
    filter 的 value 为 list/tuple/set 时按"任一命中"处理（OR）。
    """
    if not self._chunks or top_k <= 0:
        return []

    qvec = self._embed(query)
    scored = []
    for chunk, vec in zip(self._chunks, self._vectors):
        if filter and not _matches(chunk.metadata, filter):
            continue                      # 先过滤：不匹配的连向量都不用算
        scored.append((chunk, cosine(qvec, vec)))

    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:top_k]


def _matches(metadata: dict, filter: dict) -> bool:
    """多字段是 AND，字段内列表取值是 OR。"""
    for key, expected in filter.items():
        actual = metadata.get(key)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True''',
    },
    {
        "file": "faq.py",
        "role": "预设答案：精确 → 向量模糊（带语义护栏）→ 模板填槽",
        "why": "投研问答高度集中，同一意图有无数种问法。命中预置答案可以彻底跳过检索与 LLM，"
               "既快又准。但模糊匹配风险极高：实测『净利润是多少』与『营收是多少』相似度 0.9635，"
               "比合法缩写『茅台2024营收』的 0.9435 还高——只靠阈值必串台，必须加语义护栏。",
        "use": "checker = FAQChecker(\"data/faq.jsonl\", embed_fn=cosine_sim, threshold=0.9)\n"
               "hit = checker.check(\"贵州茅台2024年营收是多少\", entities=None)\n"
               "→ {\"answer\", \"sources\", \"match_type\", \"score\"} 或 None\n"
               "checker.add(question, answer, sources=[...])  # sources 为空直接 ValueError",
        "code": '''def _check_fuzzy(self, query: str) -> dict | None:
    """第二层：向量模糊匹配 + 语义护栏。

    存在原因：同一意图的问法太多，精确匹配覆盖率不够。
    但只用阈值一定会串台（见 _semantically_compatible 的实测数据），
    所以阈值只是第一道闸，语义护栏才是决定性的那一道。
    """
    best, best_score = None, 0.0
    for entry in self.entries:
        if not entry.get("answer"):     # 模板条目禁止进模糊匹配：占位符会被当答案返回
            continue
        score = self._sim(query, entry["question"])
        if score > best_score:
            best, best_score = entry, score
    if best and best_score >= self.threshold and _semantically_compatible(query, best["question"]):
        return self._result(best, "fuzzy", best["answer"], best["sources"], best_score)
    return None


def _semantically_compatible(query: str, question: str) -> bool:
    """模糊命中前的语义护栏。

    实测 DashScope：'净利润是多少' vs '营收是多少' = 0.9635，
    '茅台2024营收' vs '营收是多少' = 0.9435 —— 阈值无法同时满足"拦住前者"和"放过后者"。
    所以拆成两个正交条件：
      1. 指标必须同类（同义词归一后相交，营业收入 ≈ 营收）
      2. 意图必须完全相等（增速 ≠ 绝对值）
    任一方未出现指标/意图时放行——护栏只负责挡"明确不同"，不负责判断"足够相似"。
    """
    q_metrics, e_metrics = metrics_of(query), metrics_of(question)
    if q_metrics and e_metrics and not (q_metrics & e_metrics):
        return False

    q_intent = {t for t in INTENT_TERMS if t in query}
    e_intent = {t for t in INTENT_TERMS if t in question}
    return q_intent == e_intent''',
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
        "code": '''def ask(self, query: str, filter: dict | None = None, entities: dict | None = None) -> Answer:
    """回答一个问题。执行顺序 FAQ → 缓存 → 检索 → 生成，不可调换。

    - FAQ 在最前：唯一能"零 token 且答案确定"的路径
    - 缓存在其后：比 FAQ 便宜，但只对重复问题有效
    - 检索带 filter：在相似度计算前先缩小候选集
    """
    started = time.perf_counter()

    faq_hit = self.faq.check(query, entities=entities)      # ① 预设答案直出
    if faq_hit:
        self._stats["faq"] += 1
        return Answer(answer=faq_hit["answer"], sources=list(faq_hit["sources"]),
                      contexts=[], source="faq", elapsed_ms=_ms(started),
                      extra={"match_type": faq_hit["match_type"]})

    key = _cache_key(query, filter)                          # ② 缓存（key 含 filter）
    cached = self._cache.get(key)
    if cached and time.time() - cached[0] < self.cache_ttl:
        self._stats["cache"] += 1
        prev = cached[1]
        return Answer(answer=prev.answer, sources=prev.sources, contexts=prev.contexts,
                      source="cache", confidence=prev.confidence, elapsed_ms=_ms(started))

    results = self.store.search(query, top_k=self.top_k, filter=filter)   # ③ 过滤检索
    contexts = [c for c, _ in results]
    sources = _dedupe_sources([_source_of(c) for c in contexts])
    answer = self._generate(query, contexts)                 # ④ 生成

    confidence = "high" if contexts else "low"               # 没检索到就必须降级标注
    if not contexts:
        answer = answer or "资料不足，未在知识库中找到依据。"

    result = Answer(answer=answer, sources=sources, contexts=contexts,
                    source="rag", confidence=confidence, elapsed_ms=_ms(started))
    self._cache[key] = (time.time(), result)
    self._stats["rag"] += 1
    return result


def _cache_key(query: str, filter: dict | None) -> str:
    """filter 必须进 key：同问题不同过滤条件是两个不同查询。"""
    raw = normalize(query) + "|" + repr(sorted((filter or {}).items(), key=lambda kv: kv[0]))
    return hashlib.md5(raw.encode()).hexdigest()''',
    },
    {
        "file": "generator.py",
        "role": "Qwen 生成层：把检索片段拼成带编号的上下文，强制回答带引用",
        "why": "没有编号，模型就无法标注出处，回答也无法核查。编号顺序必须与 sources 一致，"
               "否则用户点开 [2] 看到的是另一份文件。system prompt 明确禁止编数字，"
               "因为投研场景里一个错的数字比一句『资料不足』危险得多。",
        "use": "gen = QwenGenerator()\n"
               "answer = gen(\"宁德时代2023年营收\", contexts)   # 可调用对象，直接喂给 Pipeline",
        "code": '''_SYSTEM_PROMPT = (
    "你是投研资料问答助手。只依据给定的资料片段作答，"
    "每个关键数字后标注引用编号（如 [1]）。资料不足以回答时，"
    "直接说明缺少哪方面信息，不要编造数字。"
)


def build_prompt(query: str, contexts: Sequence[Chunk]) -> str:
    """把检索结果拼成带编号的上下文，编号要与 sources 顺序一致。

    存在原因：回答里的 [n] 要能对回到具体文件与章节，编号错位等于出处造假。
    """
    if not contexts:
        return f"问题：{query}\\n\\n资料：（无）\\n\\n请说明资料不足。"
    blocks = []
    for i, c in enumerate(contexts, 1):
        header = f"[{i}] {c.metadata.get('source', '未知文件')}"
        if c.metadata.get("section"):
            header += f" · {c.metadata['section']}"
        blocks.append(f"{header}\\n{c.text}")
    return f"问题：{query}\\n\\n资料：\\n" + "\\n\\n".join(blocks)


class QwenGenerator:
    """可调用对象：(query, contexts) -> answer，正好对上 Pipeline 的 generate_fn。"""

    def __call__(self, query: str, contexts: Sequence[Chunk]) -> str:
        resp = self._client.chat.completions.create(
            model=self.model, temperature=self.temperature,
            messages=[{"role": "system", "content": _SYSTEM_PROMPT},
                      {"role": "user", "content": build_prompt(query, contexts)}])
        return (resp.choices[0].message.content or "").strip()''',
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
        "code": '''def load_env() -> None:
    """override=True：项目 .env 必须压过 shell 里可能残留的旧 key。

    踩过的坑：load_dotenv 默认不覆盖已有环境变量，公网 key 与私有工作区 key
    同名不同值时，会静默用错那个，表现为 403/401 而报错信息完全指不到配置文件。
    """
    for candidate in (ROOT / ".env", Path.home() / "Projects" / "tianchi-table" / ".env"):
        if candidate.exists():
            load_dotenv(candidate, override=True)


def cmd_index(args) -> int:
    """建索引：PDF/文本 → 切分 → 打元数据 → 落 jsonl。

    向量不落盘：embedding 模型换版本时，旧向量就失效了；
    存原文 + 元数据，向量按需重算，索引文件与模型解耦。
    """
    chunks = []
    for f in files:
        text = read_text(f)
        meta = extract_metadata(str(f.relative_to(src_dir)), text)   # 三层打标
        for c in split_text(text, chunk_size=args.chunk_size, chunk_overlap=args.overlap):
            merged = dict(meta); merged["offset"] = c.start
            chunks.append(Chunk(text=c.text, start=c.start, metadata=merged))
    # ... 写 jsonl，并打印"元数据规则层完全命中：x/y"用于监控规则覆盖率
    return 0''',
    },
]


def section_html() -> str:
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
  <pre class="code">{escape(m['code'])}</pre>
</section>""")
    return "\n".join(parts)


def main() -> int:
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
