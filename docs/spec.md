# 01 投研 RAG 知识库问答 — Spec 设计文档

## 一、需求与目标

### 1.1 为什么做
- **业务价值**：个人投研需要快速检索年报/研报中的关键信息（财务数据、风险提示、行业分析）
- **技术差异化**：用 rag-challenge-2 的冠军方案升级

### 1.2 做什么
构建一个投研知识库问答系统：
- **输入**： 用户问题
- **输出**：基于文档内容的精准回答，附带出处引用

### 1.3 核心功能
1. **文档解析**：解析 PDF，保留表格结构（年报中大量财务表格）
2. **向量化**：将文档切分为 chunk，生成 embedding
3. **检索**：根据用户问题检索相关 chunk
4. **生成**：基于检索结果，LLM 生成回答
5. **元数据**：解析时自动打标（公司/年份/文档类型/章节），检索时先过滤再召回
6. **预设答案**：高频确定性问题直接命中返回，不消耗 LLM
7. **引用**：回答附带出处（文件名、页码、章节）

## 二、架构设计

### 2.1 整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                      用户界面层                              │
│  CLI / Streamlit 页面 / API                                 │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                      应用编排层                              │
│  LangChain LCEL / LangGraph                                 │
│  - 文档加载 → 切分 → 向量化 → 存储 → 检索 → 生成           │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                      核心组件层                              │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐   │
│  │ Parser   │  │ Splitter │  │ Embedder │  │ VectorDB │   │
│  │ Docling  │  │ 递归切分 │  │ Qwen     │  │ FAISS    │   │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘   │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐   │
│  │ Retriever│  │ Reranker │  │ Generator│  │ Metadata │   │
│  │ 分层检索 │  │ LLM      │  │ Qwen     │  │ 规则+LLM │   │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘   │
│  ┌──────────┐                                             │
│  │ FAQ      │ 前置直出层：高频问题绕过检索与 LLM          │
│  └──────────┘                                             │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 模块划分

| 模块 | 职责 | 技术选型 |
|---|---|---|
| `router.py` | **查询路由**：识别问题类型，决定检索策略 | LLM 分类 + 规则引擎 |
| `metadata_extractor.py` | **元数据提取**：从 PDF 提取结构化标签（公司/年份/类型/章节） | 规则 90% + LLM 10% |
| `faq_checker.py` | **预设答案**：高频问题直接命中返回，绕过检索与 LLM | 精确 + 向量模糊 + 模板三层匹配 |
| `query_preprocessor.py` | **Query 预处理**：改写/扩展 query，提高检索精度 | 规则引擎 + 小模型 |
| `metadata_filter.py` | **元数据预过滤**：用元数据缩小检索范围 | FAISS filter |
| `parser.py` | PDF 解析，保留表格结构 | Docling（冠军方案） |
| `splitter.py` | 文档切分为 chunk | LangChain RecursiveCharacterTextSplitter |
| `embedder.py` | 生成 embedding | Qwen text-embedding-v3 |
| `vectordb.py` | 向量存储与检索 | FAISS（多知识库：年报/研报/新闻） |
| `retriever.py` | **分层检索**：BM25 → 向量 → LLM rerank | LangChain EnsembleRetriever |
| `reranker.py` | 重排序，提升检索质量 | LLM rerank（冠军方案） |
| `cache.py` | **缓存机制**：缓存检索结果和 LLM 响应 | Redis / 内存缓存 |
| `prompt_compressor.py` | **Prompt 压缩**：压缩 prompt，减少 token | LLMLingua / 规则 |
| `generator.py` | 基于检索结果生成回答 | Qwen qwen-plus |
| `pipeline.py` | 编排整个流程（含路由） | LangGraph（状态机） |

### 2.3 路由策略

```
用户问题
  ↓ [router.py]
问题类型分类：
  - 事实类（单公司、单指标）→ 直接检索单知识库
  - 对比类（多公司对比）→ 拆分问题，分别检索，合并答案
  - 推理类（因果分析）→ 多步检索，链式推理
  - 跨文档类（年报+研报+新闻）→ 多知识库并行检索
```

**路由实现**：
1. **LLM 分类**：用 Qwen 判断问题类型（事实/对比/推理/跨文档）
2. **实体识别**：提取公司名、指标名、时间范围
3. **策略选择**：根据问题类型选择检索策略和生成策略

### 2.4 数据流（含路由 + 优化）

```
用户问题
  ↓ [cache.py]
检查缓存（命中则直接返回）
  ↓ [未命中]
  ↓ [faq_checker.py]
预设答案三层匹配（精确 → 模糊 → 模板，命中则直接返回并附 sources）
  ↓ [未命中]
  ↓ [query_preprocessor.py]
Query 预处理（改写/扩展/同义词）
  ↓ [router.py]
问题类型分类 + 实体识别
  ↓ [metadata_filter.py]
元数据预过滤（公司/年份/文档类型）
  ↓
┌─────────────────────────────────────────────────────┐
│ 路由策略选择                                         │
├─────────────────────────────────────────────────────┤
│ • 事实类 → 单知识库检索                              │
│ • 对比类 → 拆分问题，多知识库并行检索                │
│ • 推理类 → 多步检索，链式推理                        │
│ • 跨文档类 → 多知识库并行检索 + 合并                 │
└─────────────────────────────────────────────────────┘
  ↓ [retriever.py - 分层检索]
第一层：BM25 快速筛选 top-50（毫秒级）
  ↓
第二层：向量检索精排 top-10（百毫秒级）
  ↓ [reranker.py]
第三层：LLM rerank 最终排序 top-5（秒级）
  ↓ [prompt_compressor.py]
Prompt 压缩（减少 token，聚焦关键信息）
  ↓ [generator.py]
LLM 生成回答 + 引用出处
  ↓ [cache.py]
缓存结果（供下次查询）
```

### 2.5 优化技术详解

#### 2.5.1 元数据预过滤
- **原理**：在检索前用元数据（公司名、时间、文档类型）先缩小范围
- **效果**：检索量减少 80%+，LLM 输入 token 减少 50%+，精度提升
- **实现**：FAISS filter 参数；元数据由 `metadata_extractor.py` 在索引阶段写入（规则 90% + LLM 10%，见第五章）

#### 2.5.2 Query 预处理
- **原理**：用规则或小模型做 query 改写/扩展，提高检索精度
- **效果**：检索精度提升 20-30%，减少 LLM 调用
- **实现**：关键词提取 + 同义词扩展

#### 2.5.3 分层检索
- **原理**：先用轻量级方法快速筛选，再用重量级方法精排
- **效果**：计算时间减少 60%，精度提升
- **实现**：BM25 → 向量 → LLM rerank

#### 2.5.4 预设答案（FAQ 直出层）
- **原理**：把高频、答案确定的问题预先算好存库，命中就直接返回，完全绕过检索与 LLM
- **效果**：命中的查询毫秒级、零 token；预期可拦截 50%+ 流量
- **实现**：三层匹配（精确 → 向量模糊 ≥ 0.9 → 模板填充），未命中才进正常 RAG 流程
- **注意**：模糊匹配和模板匹配必须绑定 `sources`，否则无法追溯，投研场景不可接受

#### 2.5.5 缓存机制
- **原理**：缓存检索结果和 LLM 响应，避免重复计算
- **效果**：重复查询时间减少 90%+，LLM 成本减少 50%+
- **实现**：Redis / 内存缓存

#### 2.5.6 Prompt 压缩
- **原理**：压缩 prompt，减少 token，同时提高精度
- **效果**：LLM 计算时间减少 70%，精度提升
- **实现**：LLMLingua / 规则压缩

## 三、接口定义

### 3.1 路由接口

```python
class QueryRouter:
    """查询路由器：识别问题类型，决定检索策略"""
    
    def __init__(self, llm):
        """
        初始化路由器
        
        Args:
            llm: LLM 实例（用于问题分类和实体识别）
        """
    
    def classify(self, query: str) -> dict:
        """
        分类问题类型并提取实体
        
        Args:
            query: 用户问题
        
        Returns:
            dict: {
                "type": "fact" | "comparison" | "reasoning" | "cross_doc",
                "entities": {
                    "companies": ["XX公司", "YY公司"],
                    "metrics": ["营收", "毛利率"],
                    "time_range": "2024年"
                },
                "strategy": "single" | "parallel" | "chain"
            }
        """
    
    def decompose(self, query: str, query_type: str) -> list[str]:
        """
        拆分复杂问题为子问题（对比类、推理类）
        
        Args:
            query: 原始问题
            query_type: 问题类型
        
        Returns:
            list[str]: 子问题列表
        """


def route_query(query: str, router: QueryRouter) -> dict:
    """
    路由查询（便捷函数）
    
    Args:
        query: 用户问题
        router: 路由器实例
    
    Returns:
        dict: 路由结果（包含问题类型、实体、策略）
    """
```

### 3.2 文档处理接口

```python
def parse_pdf(pdf_path: str) -> Document:
    """
    解析 PDF，返回结构化文档对象
    
    Args:
        pdf_path: PDF 文件路径
    
    Returns:
        Document: 包含 page_content 和 metadata 的文档对象
        - page_content: 提取的文本
        - metadata: {
            "source": "文件名",
            "pages": [{"page": 1, "text": "...", "tables": [...]}]
          }
    """

def split_document(doc: Document, chunk_size: int = 500, chunk_overlap: int = 50) -> list[Document]:
    """
    将文档切分为 chunks
    
    Args:
        doc: 文档对象
        chunk_size: 每个 chunk 的 token 数（默认 500）
        chunk_overlap: chunk 之间的重叠 token 数（默认 50）
    
    Returns:
        list[Document]: chunk 列表，每个 chunk 包含 page_content 和 metadata
    """

def embed_chunks(chunks: list[Document]) -> list[Document]:
    """
    为每个 chunk 生成 embedding
    
    Args:
        chunks: chunk 列表
    
    Returns:
        list[Document]: 每个 chunk 的 metadata 中增加 "embedding" 字段
    """

def build_vector_db(chunks: list[Document]) -> VectorDB:
    """
    构建向量数据库
    
    Args:
        chunks: 带 embedding 的 chunk 列表
    
    Returns:
        VectorDB: FAISS 向量库实例
    """
```

### 3.3 检索与生成接口

```python
def retrieve(query: str, vector_db: VectorDB, top_k: int = 20) -> list[Document]:
    """
    检索相关 chunks（混合检索：BM25 + 向量）
    
    Args:
        query: 用户问题
        vector_db: 向量库
        top_k: 返回 top-k 个 chunks
    
    Returns:
        list[Document]: 相关 chunks 列表
    """

def rerank(query: str, chunks: list[Document], top_n: int = 5) -> list[Document]:
    """
    使用 LLM 重排序，提升检索质量
    
    Args:
        query: 用户问题
        chunks: 检索到的 chunks
        top_n: 返回 top-n 个 chunks
    
    Returns:
        list[Document]: 重排序后的 chunks
    """

def generate_answer(query: str, chunks: list[Document]) -> str:
    """
    基于检索结果生成回答
    
    Args:
        query: 用户问题
        chunks: 重排序后的 chunks
    
    Returns:
        str: 回答文本，附带引用出处
    """
```

### 3.4 预设答案接口

```python
class FAQChecker:
    """预设答案检查器：维护 FAQ 库并在查询入口做直出"""

    def check(self, query: str) -> dict | None:
        """
        三层匹配检查

        1. 精确匹配：问题文本完全一致
        2. 模糊匹配：向量相似度 >= 0.9（阈值可配）
        3. 模板匹配：实体抽取后填充答案模板

        Args:
            query: 用户问题

        Returns:
            dict | None: 命中返回 {"answer", "sources", "match_type", "score"}；未命中返回 None
        """

    def add(self, question: str, answer: str, sources: list[dict],
            template: str | None = None, tags: list[str] | None = None) -> str:
        """
        向 FAQ 库添加一条（人工确认过的答案才允许入库）

        Returns:
            str: FAQ 条目 id
        """

    def invalidate(self, faq_id: str):
        """文档更新后失效对应 FAQ（防止答案与源文件不一致）"""
```

**FAQ 库存储**：`data/faq.jsonl`，一行一条，字段 `{id, question, answer, template, sources, tags, hits, created_at, updated_at}`。

**入库纪律**（投研场景硬约束）：
- 只有**人工确认过**的答案才入库，禁止把 LLM 自动生成的回答直接写进 FAQ
- 每条必须带 `sources`（文件名 + 页码），命中时一并返回
- 源文档变更时对应条目要 `invalidate`，否则会返回过期答案
- 记录 `hits` 字段，便于淘汰长期不命中的条目

### 3.5 元数据提取接口

```python
def parse_filename(filename: str) -> dict:
    """
    第一层：从文件名提取元数据（零成本，毫秒级）
    
    Args:
        filename: 文件名，约定格式 {公司}_{年份}{文档类型}.pdf
    
    Returns:
        dict: {"company": str|None, "year": str|None, "doc_type": str}
    """

def detect_section(text: str) -> str:
    """
    第二层：从 chunk 文本识别所属章节（关键词表，零成本）
    
    Returns:
        str: 章节名（财务数据/风险提示/业务分析/管理层讨论/其他）
    """

def fill_missing_by_llm(text: str, metadata: dict, llm) -> dict:
    """
    第三层：仅对缺失字段调用 LLM 兜底（约 10% 文档）
    
    Returns:
        dict: 补充完整后的元数据
    """

def extract_metadata(pdf_path: str, text: str, llm=None) -> dict:
    """
    三层极简元数据提取（规则 90% + LLM 10%）
    
    Returns:
        dict: company / year / doc_type / section / source
    """
```

### 3.6 优化模块接口

```python
class QueryPreprocessor:
    """Query 预处理器：改写/扩展 query，提高检索精度"""
    
    def preprocess(self, query: str) -> str:
        """
        预处理 query（改写/扩展/同义词）
        
        Args:
            query: 原始问题
        
        Returns:
            str: 预处理后的问题
        """


class MetadataFilter:
    """元数据过滤器：用元数据缩小检索范围"""
    
    def build_filter(self, entities: dict) -> dict:
        """
        根据实体构建过滤条件
        
        Args:
            entities: 实体字典（公司名、年份、文档类型等）
        
        Returns:
            dict: FAISS filter 参数
        """


class Cache:
    """缓存管理器：缓存检索结果和 LLM 响应"""
    
    def get(self, key: str) -> Any:
        """获取缓存"""
    
    def set(self, key: str, value: Any, ttl: int = 3600):
        """设置缓存（默认 TTL 1 小时）"""


class PromptCompressor:
    """Prompt 压缩器：压缩 prompt，减少 token"""
    
    def compress(self, prompt: str, target_tokens: int = 500) -> str:
        """
        压缩 prompt
        
        Args:
            prompt: 原始 prompt
            target_tokens: 目标 token 数
        
        Returns:
            str: 压缩后的 prompt
        """
```

### 3.7 Pipeline 接口

```python
class RAGPipeline:
    def __init__(self, pdf_dir: str, vector_db_path: str):
        """
        初始化 RAG 流水线
        
        Args:
            pdf_dir: PDF 文档目录
            vector_db_path: 向量库存储路径
        """
    
    def build_index(self):
        """构建索引：解析所有 PDF → 切分 → 向量化 → 存储"""
    
    def query(self, question: str) -> dict:
        """
        查询接口
        
        Args:
            question: 用户问题
        
        Returns:
            dict: {
                "answer": "回答文本",
                "sources": [
                    {"file": "文件名", "page": 1, "snippet": "相关片段"}
                ]
            }
        """
```

## 四、技术选型理由

### 4.1 文档解析：Docling
- **为什么不用 PyPDF2**：PyPDF2 无法提取表格，年报中大量财务数据在表格里
- **为什么选 Docling**：rag-challenge-2 冠军方案使用，保留表格结构，支持 OCR

### 4.2 向量存储：FAISS
- **为什么不用 Chroma**：FAISS 更快，本地运行无需额外服务
- **为什么不用 Pinecone**：个人项目不需要云服务，FAISS 足够

### 4.3 混合检索：BM25 + 向量
- **为什么不只用向量检索**：向量检索对关键词匹配弱，BM25 补充
- **为什么用 EnsembleRetriever**：LangChain 内置，开箱即用

### 4.4 LLM Rerank
- **为什么需要 rerank**：初始检索 top-20 噪声大，rerank 提升质量
- **为什么用 LLM 而不是 cross-encoder**：复用现有 Qwen API，无需额外模型

## 五、元数据提取方案（性价比最优）

### 5.1 核心思路

投研场景的文件命名通常很规范（`贵州茅台_2024年报.pdf`），**80-90% 的元数据可以用零成本的规则提取**，LLM 只用于兜底。

**三层极简架构**：
```
PDF 文件
  ↓ 第一层：文件名规则（毫秒级，零成本）
  company + year + doc_type
  ↓ 第二层：关键词表（毫秒级，零成本）
  section（章节识别）
  ↓ 第三层：LLM 兜底（仅 10% 场景，秒级）
  缺失字段补充
```

### 5.2 实现代码（50 行搞定）

```python
# ===== 第一层：文件名规则 =====
# 约定文件名格式：{公司}_{年份}{文档类型}.pdf
# 例：贵州茅台_2024年报.pdf / 宁德时代_2023研报.pdf

def parse_filename(filename: str) -> dict:
    """从文件名提取元数据（零成本）"""
    stem = Path(filename).stem
    parts = stem.split("_")
    
    company = parts[0] if parts else None  # "贵州茅台"
    
    year_match = re.search(r"(20\d{2})", stem)
    year = year_match.group(1) if year_match else None
    
    # 文档类型关键词表（一次性维护）
    doc_type_map = {
        "年报": "annual_report", "中报": "interim_report",
        "研报": "research_report", "新闻": "news",
        "季报": "quarterly_report"
    }
    doc_type = "unknown"
    for kw, dt in doc_type_map.items():
        if kw in stem:
            doc_type = dt
            break
    
    return {"company": company, "year": year, "doc_type": doc_type}


# ===== 第二层：章节关键词表 =====
# 年报/研报的章节标题有固定模式
SECTION_KEYWORDS = {
    "财务数据": ["营业收入", "净利润", "毛利率", "资产负债表"],
    "风险提示": ["风险", "不确定性", "警示"],
    "业务分析": ["主营业务", "业务概要", "经营情况"],
    "管理层讨论": ["管理层讨论", "MD&A", "董事会报告"]
}

def detect_section(text: str) -> str:
    """从 chunk 文本识别所属章节（零成本）"""
    for section, keywords in SECTION_KEYWORDS.items():
        if any(kw in text for kw in keywords):
            return section
    return "其他"


# ===== 第三层：LLM 兜底（仅 10%）=====
def fill_missing_by_llm(text: str, metadata: dict, llm) -> dict:
    """只让 LLM 填补缺失字段（省钱）"""
    missing = [k for k in ["company", "year", "doc_type"] if not metadata.get(k)]
    if not missing:
        return metadata  # 规则已全提取，不调 LLM
    
    prompt = f"从文本提取 {', '.join(missing)}，返回 JSON：\n{text[:500]}"
    # ... 调用 LLM
```

### 5.3 为什么性价比最高

| 维度 | 纯规则 | 纯 LLM | 纯人工 | **本方案** |
|---|---|---|---|---|
| 成本 | 0 | 高 | 高（人力） | **极低** |
| 速度 | 毫秒 | 秒 | 小时 | **毫秒** |
| 准确率 | 80% | 90% | 100% | **95%** |
| 维护成本 | 低 | 中 | 高 | **低** |
| 可扩展性 | 中 | 高 | 低 | **高** |

### 5.4 关键决策

**只保留 4 个核心标签**（ROI 最高）：
- `company`（公司）—— 过滤 ROI 最高
- `year`（年份）—— 过滤 ROI 高
- `doc_type`（文档类型）—— 路由依据
- `section`（章节）—— 检索精度提升

**砍掉的标签**（ROI 低）：
- ~~industry~~：公司数量有限，硬编码即可
- ~~sentiment~~：投研场景不需要
- ~~importance~~：人工标注成本太高
- ~~key_metrics~~：LLM 提取不准，不如不标

**文件名规范是唯一约束**：
- 约定 `{公司}_{年份}{类型}.pdf`
- 不符合规范的走 LLM 兜底（约 10%）

### 5.5 预期效果

| 指标 | 数值 |
|---|---|
| 规则覆盖率 | 90%（零成本） |
| LLM 调用率 | 10%（省钱） |
| 平均元数据提取耗时 | < 10ms |
| 元数据准确率 | 95%+ |
| 检索时过滤掉的无关 chunks | 80%+ |
| LLM 输入 token 减少 | 50%+ |

### 5.6 落地步骤（半天搞定）

1. **规范现有文件名**（一次性，30 分钟）
2. **写 50 行规则代码**（1 小时）
3. **跑一遍索引**（验证元数据提取）
4. **集成到 retriever**（加 filter 参数）

## 六、预设答案（FAQ 直出层）

### 6.1 为什么值得做

缓存解决的是"同一个问题问第二遍"，FAQ 解决的是"不同说法问同一个问题"。投研场景的问答高度集中：公司数有限、指标数有限（营收/净利润/毛利率/现金流…），用户问法千变万化但意图空间很小。

| 指标 | 效果 |
|---|---|
| 精度 | 精确/模板命中部分接近 100%（答案人工确认） |
| 速度 | 毫秒级，不走检索与 LLM |
| 成本 | 零 token |
| 适用 | 高频、答案确定的问题 |

**与缓存的分工**：缓存是运行时自动积累、有 TTL；FAQ 是人工审核入库、长期有效、可带模板。两者串联，先缓存后 FAQ（缓存更便宜）。

### 6.2 三层匹配

```
用户问题
  ↓ 第一层：精确匹配（文本归一化后完全一致）
  ↓ [未命中]
  ↓ 第二层：向量模糊匹配（相似度 >= 0.9）
  ↓ [未命中]
  ↓ 第三层：模板匹配（抽实体 → 填模板）
  ↓ [未命中]
进入正常 RAG（路由 → 预处理 → 过滤 → 检索 → 生成）
```

**阈值取舍**：模糊阈值设 0.9 是偏保守的，宁可漏召回也不误命中——投研里答案错一个数字比慢 2 秒严重得多。阈值应做成配置项，用测试集调。

### 6.3 库结构与示例

```json
{"id": "faq_0001",
 "question": "贵州茅台2024年营收是多少",
 "answer": "贵州茅台2024年营业收入为1,741.44亿元，同比增长15.6%。",
 "template": null,
 "sources": [{"file": "贵州茅台_2024年报.pdf", "page": 12}],
 "tags": ["贵州茅台", "营收", "2024"],
 "hits": 0, "created_at": "2026-12-04", "updated_at": "2026-12-04"}

{"id": "faq_0002",
 "question": "XX公司的毛利率趋势如何",
 "answer": null,
 "template": "{company}的毛利率从{year1}年的{margin1}%{trend}至{year2}年的{margin2}%。",
 "sources": [{"file": "{company}_{year2}年报.pdf", "page": "见财务摘要"}],
 "tags": ["毛利率", "趋势"],
 "hits": 0}
```

**模板类条目的两条纪律**：
1. 模板只能用于**趋势描述**这类不落具体数字的答案；带数字的必须走精确/模糊匹配，避免填错数据
2. 模板条目命中后也必须给出 sources，否则等于无据可查

### 6.4 入库流程（人工把关）

```
RAG 跑出的高质量回答 / 用户高频问题
  ↓ 人工核对（数字对不对、出处对不对）
  ↓ 确认写 FAQ
data/faq.jsonl
  ↓ 启动时加载进内存 + 向量索引
```

禁止把 LLM 自动生成的回答直接写入 FAQ——那是把幻觉固化下来，随时间越积越多。

### 6.5 预期效果（估算，需实测校准）

| 场景 | 查询占比（估） | 匹配后精度 | 响应 |
|---|---|---|---|
| 精确匹配 | 10%–20% | ~100% | 毫秒 |
| 模糊匹配 | 20%–30% | ~95% | 毫秒 |
| 模板匹配 | 10%–20% | ~90% | 毫秒 |
| 正常 RAG | 30%–50% | ~80% | 秒级 |

合计可拦截 **50%–70%** 查询。这些数字是行业经验值，必须在自有 30 条测试集上实测后回填。

### 6.6 落地步骤（1 天）

1. 从 30 条测试集 + 历史提问中筛出 20–50 条高频问题
2. 人工核对答案与出处，写成 `data/faq.jsonl`
3. 实现 `faq_checker.py`：归一化 + 精确匹配 + 向量匹配 + 模板填充
4. 挂在 `pipeline.py` 缓存层之后、路由之前
5. 加 `hits` 统计，每月淘汰零命中条目

### 6.7 风险

- **答案过期**：年报更新后 FAQ 仍是旧数字 → 字段加 `updated_at`，源文件变更时强制失效
- **模糊误命中**：问法相近但意图不同（"营收" vs "营收增速"）→ 阈值偏保守 + tags 做二次校验
- **维护成本**：条目多了没人管 → 每月跑一次 hits 报表，长期零命中的直接删

## 七、实现路线图

### Phase 1：基础 RAG（2 天）
- [ ] `parser.py`：PDF 解析（先用 PyPDF2，后续升级 Docling）
- [ ] `splitter.py`：文档切分
- [ ] `metadata_extractor.py`：三层元数据提取（文件名规则 → 关键词表 → LLM 兜底）
- [ ] `embedder.py`：embedding 生成
- [ ] `vectordb.py`：FAISS 向量库（chunk 附带 company/year/doc_type/section）
- [ ] `retriever.py`：基础向量检索（支持元数据 filter）
- [ ] `generator.py`：基础生成
- [ ] `pipeline.py`：基础流水线（无路由、无优化）
- [ ] 测试：用 1 份年报测试端到端

### Phase 2：查询路由 + 预处理（1.5 天）
- [ ] `router.py`：问题分类（事实/对比/推理/跨文档）
- [ ] 实体识别（公司名、指标、时间范围）
- [ ] 问题拆分（对比类拆分为多个子问题）
- [ ] `query_preprocessor.py`：query 改写/扩展
- [ ] `metadata_filter.py`：元数据预过滤
- [ ] 测试：路由准确率（30 条测试集）

### Phase 3：检索优化（1.5 天）
- [ ] `retriever.py` 升级：分层检索（BM25 → 向量 → LLM rerank）
- [ ] `reranker.py`：LLM rerank
- [ ] 多知识库并行检索
- [ ] 测试：对比基础检索 vs 分层检索的准确率和耗时

### Phase 4：性能优化（1 天）
- [ ] `cache.py`：缓存机制（检索结果 + LLM 响应）
- [ ] `faq_checker.py`：预设答案三层匹配 + `data/faq.jsonl` 初始 20–50 条
- [ ] `prompt_compressor.py`：prompt 压缩
- [ ] 测试：缓存命中率、压缩前后 token 对比

### Phase 5：表格处理（1 天）
- [ ] 升级 `parser.py` 为 Docling
- [ ] 表格序列化为 LLM 友好格式
- [ ] 测试：年报中的财务表格问答

### Phase 6：UI 与部署（1 天）
- [ ] Streamlit 页面
- [ ] CLI 接口
- [ ] 测试：完整功能测试

## 八、测试策略

### 7.1 单元测试
- `test_parser.py`：PDF 解析是否正确提取文本和表格
- `test_splitter.py`：切分是否符合 chunk_size 和 overlap
- `test_embedder.py`：embedding 维度是否正确
- `test_metadata_extractor.py`：文件名规则/关键词表/LLM 兜底三层提取
- `test_faq_checker.py`：精确/模糊/模板三层命中；阈值边界；未命中必须回落正常流程
- `test_retriever.py`：检索是否返回相关 chunks；filter 是否正确生效
- `test_reranker.py`：rerank 是否提升质量

### 7.2 集成测试
- `test_pipeline.py`：端到端测试（PDF → 问答）
- 测试用例：
  - 简单事实问答："XX 公司 2024 年营收是多少？"
  - 表格问答："XX 公司的毛利率趋势如何？"
  - 对比问答："XX 公司和 YY 公司的营收对比？"
  - 元数据过滤："2023 年之前的研报里提到了什么风险？"（验证 doc_type/year 过滤）
  - FAQ 直出："贵州茅台2024年营收是多少？"（验证命中且 sources 正确）
  - FAQ 防误命中："贵州茅台营收增速是多少？"（不得命中营收绝对额的条目）

### 7.3 评估指标
- **检索准确率**：top-5 命中率（人工标注正确答案）
- **回答准确率**：LLM-as-judge 评分（1-5 分）
- **引用准确率**：回答中的引用是否真实存在
- **元数据覆盖率**：规则提取命中率（目标 ≥ 90%）

## 九、风险与应对

### 8.1 风险
- **Docling 安装复杂**：依赖多，可能安装失败
- **表格解析质量**：复杂表格可能解析错误
- **检索质量不稳定**：分层检索 + rerank 可能不够
- **文件名不规范**：历史 PDF 命名混乱，规则提取率低于 90%
- **FAQ 答案过期**：年报更新后仍返回旧数字

### 8.2 应对
- **Docling**：先用 PyPDF2 跑通基础流程，后续升级
- **表格解析**：手动标注 10 个表格测试，评估质量
- **检索质量**：建立 30 条 QA 测试集，持续优化
- **文件名不规范**：一次性批量重命名脚本 + LLM 兜底提取缺失字段
- **FAQ 答案过期**：`updated_at` + 源文件变更时强制 `invalidate`

## 十、交付物

1. **代码**：`src/rag_agent/` 目录，包含所有模块
2. **测试**：`tests/` 目录，包含单元测试和集成测试
3. **文档**：`docs/` 目录，包含 spec.md 和 项目讲解.html
4. **数据**：`data/` 目录，包含测试用的 PDF 文档
5. **报告**：评估报告，包含检索准确率和回答准确率
6. **元数据清单**：`data/metadata.csv`，记录每份 PDF 提取出的 company/year/doc_type，便于人工抽查
7. **FAQ 库**：`data/faq.jsonl`，初始 20–50 条，每条带 sources

## 十一、时间估算

| 阶段 | 任务 | 预估时间 |
|---|---|---|
| Phase 1 | 基础 RAG | 2 天 |
| Phase 2 | 查询路由 + 预处理 | 1.5 天 |
| Phase 3 | 检索优化（分层检索） | 1.5 天 |
| Phase 4 | 性能优化（缓存 + FAQ 直出 + Prompt 压缩） | 2 天 |
| Phase 5 | 表格处理（Docling） | 1 天 |
| Phase 6 | UI 与部署 | 1 天 |
| **总计** | | **9 天** |

## 十二、预期优化效果

通过组合使用 FAQ 直出 + 路由 + 预处理 + 分层检索 + 缓存 + Prompt 压缩：

| 指标 | 预期提升 |
|---|---|
| 计算时间 | 减少 60-80% |
| 检索精度 | 提升 30-50% |
| LLM 成本 | 减少 50-70% |
| 重复查询响应 | 减少 90%+（缓存命中） |
| 高频问题响应 | 冷启动也是毫秒级（FAQ 命中） |
| FAQ 拦截率 | 50%–70%（需实测） |

## 十三、成功标准

1. **功能完整**：能解析 PDF、检索、生成回答、附带引用
2. **检索准确**：top-5 命中率 ≥ 80%（30 条测试集）
3. **回答质量**：LLM-as-judge 平均评分 ≥ 4.0（5 分制）
4. **元数据有效**：规则提取覆盖率 ≥ 90%，带 filter 检索的无关 chunk 过滤率 ≥ 80%
5. **FAQ 有效**：拦截率 ≥ 50%，命中答案 100% 带 sources，防误命中用例全部通过
6. **代码质量**：所有模块有完整 docstring，测试覆盖率 ≥ 80%
7. **文档完整**：spec.md + 项目讲解.html + README.md
