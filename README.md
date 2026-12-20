# 投研 RAG 知识库问答

一句话：把 qframe 已抓到的真实财务数据/研究摘要变成可问答的知识库，**高频问题走预设答案直出、其余走带元数据过滤的检索**，每个答案都带出处。

> 语料不是演示/假年报：`data/pdfs/` 由 `quant-framework` 的
> `scripts/export_research_docs.py` 从 qframe 财务缓存 `_fin_*.json` 与每日快照
> `symbol_judgement` / `symbol_risk` 导出（每家公司按报告期生成财务数据摘要与工作台摘要）。
> 重新灌数：先在 quant-framework 执行
> `.venv/bin/python scripts/export_research_docs.py --out <rag-agent>/data/pdfs --replace`，
> 再回来执行下面的建索引命令。

## 技术要点

| 能力 | 做法 | 为什么 |
|---|---|---|
| 元数据打标 | 文件名规则 → 章节关键词表 → LLM 兜底 | 规则覆盖 90%，零成本毫秒级；LLM 只补缺失字段 |
| 检索过滤 | FAISS 式 metadata filter | 先缩小候选集再算相似度，准确率不变、计算量线性下降 |
| 预设答案 | 精确 → 向量模糊 → 模板三层 | 命中即绕过检索与 LLM，毫秒级、零 token |
| 语义护栏 | 指标同义词归一 + 意图严格匹配 | 实测"营收"vs"净利润"相似度 0.9635，纯阈值必串台 |
| 引用 | 每个 chunk 带 source/section，答案按编号引用 | 投研答案必须可追溯 |

## 快速开始

```bash
uv venv --python /usr/local/bin/python3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,pdf]"

# 0. 灌入真实语料（在 quant-framework 仓库执行；清掉旧语料并由 qframe 数据重建）
#    .venv/bin/python scripts/export_research_docs.py --out ~/Projects/rag-agent/data/pdfs --replace

# 1. 建索引（文件名约定：{公司}_{年份}{文档类型}.txt）
.venv/bin/python -m rag_agent index --dir data/pdfs

# 2. 提问（--json 输出单行结构化结果，供 MCP / qframe 子进程解析）
.venv/bin/python -m rag_agent ask "宁德时代2023年的营业收入和毛利率是多少" --company 宁德时代
.venv/bin/python -m rag_agent ask "宁德时代2023年的营业收入" --company 宁德时代 --filter year=2023 --json

# 3. FAQ 命中统计
.venv/bin/python -m rag_agent stats
```

`--offline` 用本地 hash embedding 跑通链路，不消耗 API —— 适合调结构和跑测试。

## 目录

```
docs/spec.md            设计与取舍（含 FAQ、元数据两章）
src/rag_agent/
  metadata.py           三层元数据打标
  splitter.py           句末优先切分 + 重叠
  embedder.py           DashScope text-embedding-v3 / 本地 HashEmbedder
  vectordb.py           内存索引 + 元数据过滤
  faq.py                预设答案三层匹配 + 语义护栏
  pipeline.py           FAQ → 缓存 → 过滤检索 → 生成
  generator.py          Qwen 生成（带引用）
  cli.py                命令行
scripts/eval_faq_guard.py  FAQ 护栏真实 embedding 回归
tests/                  78 个用例，覆盖率 90%
```

## 实测数据

| 项目 | 数值 |
|---|---|
| 测试用例 | 78 passed |
| 核心模块覆盖率 | metadata 98% / faq 98% / vectordb 100% / pipeline 97% |
| 整体覆盖率 | 90% |
| FAQ 护栏回归 | 8/8（真实 embedding） |
| 端到端延迟（真实 Qwen） | FAQ 命中 ~0.1s；RAG 全链路 3.2–3.9s |

## 关键坑

1. **模糊匹配必须加语义护栏**：DashScope 对"净利润是多少"和"营收是多少"给 0.9635，比合法缩写"茅台2024营收"（0.9435）还高。只调阈值拦不住，必须校验指标一致 + 意图相等。
2. **同义词不归一会漏召回**："营业收入"与"营收"要映射到同一标准名，否则同义问法被误判为不同指标。
3. **规则覆盖率依赖命名**：文件名不带下划线时靠年份/类型关键词回剥；`行业新闻_2025` 这类复合词必须靠下划线分段，不能语义剥离。
4. **DashScope 私有端点**：`/api/v1` 结尾要替换成 `/compatible-mode/v1`。
5. **.env 必须 override=True**：否则 shell 里的旧 key 会压过项目配置。

## 已知不足

- 切分器按字符滑窗，未接 PDF 版面结构；表格还没序列化（spec Phase 5 待做）。
- 向量库是纯内存实现，重启需重建；未接 FAISS 持久化。
- FAQ 拦截率尚未在真实问题集上统计，spec 里的 50%–70% 是行业经验值。
