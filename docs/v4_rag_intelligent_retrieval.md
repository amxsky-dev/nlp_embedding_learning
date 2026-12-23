# NLP Embedding v4: 从双塔 Embedding 到 RAG 智能检索

本文件记录第四次大改造：把原本"以 Embedding 训练与可视化为主"的教学项目，
升级为"以 RAG（Retrieval-Augmented Generation，检索增强生成）智能检索为主"的完整项目，
同时**完整保留**原有的双塔训练、PCA 可视化、相似度预测与 LCQMC 向量检索实验。

---

## 1. 改造动机

v1 ~ v3 已经把一个"双塔 Embedding 模型"从零讲透了：分词器、MeanPooling/CNN/LSTM/Transformer、
预训练与 LoRA 微调、向量落盘缓存、FAISS 倒排索引。

但这些能力始终停留在"**给定一句话，找相似的另一句话**"这一层，离真实业务里的"**给定一个问题，给出有依据的回答**"
还差三件事：

1. **知识没有被组织**：模型能算相似度，却不知道我们手上有哪些文档、文档讲了什么。
2. **结果没有出处**：检索只返回句子，不返回"这句话来自哪篇文档的第几节"。
3. **没有生成环节**：检索到 5 个片段之后，仍然需要人自己读完再总结。

RAG 正好补齐这三件事：把文档切块入库、检索片段作为上下文、让生成器产出带引用的回答。
于是本次改造的目标是：**在保留全部旧能力的前提下，新增一条从"文档"到"带引用的回答"的完整管线**。

---

## 2. 总体架构与数据流

```
                 离线建库（build_index + save）
   docs/*.md  ─┐
   data/rag_docs/*.md ─┼─> Document ──> chunk_documents ──> Chunk[]
   上传/粘贴文本 ─┘                                │
                                                  ├─> HashingEmbedder / DualEncoderEmbedder
                                                  │        └─> DenseRetriever (FAISS IndexFlatIP)
                                                  └─> BM25Retriever (tf / df / avgdl / idf)
                                                           │
                                             output/rag_index/{chunks.json, embeddings.npy, meta.json}

                 在线问答（search + answer）
   问题 ──> tokenize ──> BM25 召回 ─┐
        └─> encode ──> 向量召回 ─────┴─> RRF 融合 ──> (可选) MMR 重排 ──> RetrievedChunk[]
                                                                              │
                                                    build_prompt(system, user) │
                                                                              v
                                             ExtractiveGenerator / OpenAICompatibleGenerator
                                                                              │
                                                                    AnswerResult(带引用 + Prompt + 证据)
```

三个关键约定：

- **离线只做一次**：切块与向量化都发生在建库阶段，结果落盘；启动时直接加载，不重复编码。
- **在线轻量**：查询只需要编码一次 + 两次检索（向量 / BM25）+ 一次融合，毫秒级返回。
- **白盒可查**：`AnswerResult` 同时携带 `prompt_system`、`prompt_user` 与 `contexts`，界面上可逐层展开。

---

## 3. 模块职责（新增 `rag/` 包）

`rag/` 是完全独立的纯 Python 包，**不 import streamlit、不 import torch**，可以直接单元测试。

| 文件 | 职责 | 关键类 / 函数 |
| :--- | :--- | :--- |
| `rag/chunker.py` | 文档加载与分块 | `Document`、`Chunk`、`split_text`、`chunk_documents`、`load_documents_from_dir`、`load_documents_from_bytes`、`make_document_from_text` |
| `rag/embedders.py` | 向量化 | `BaseEmbedder`、`HashingEmbedder`、`DualEncoderEmbedder` |
| `rag/retrievers.py` | 检索与融合重排 | `BM25Retriever`、`DenseRetriever`、`reciprocal_rank_fusion`、`mmr_select`、`RetrievedChunk` |
| `rag/generator.py` | Prompt 与生成 | `build_prompt`、`ExtractiveGenerator`、`OpenAICompatibleGenerator`、`GeneratorError` |
| `rag/pipeline.py` | 端到端门面与持久化 | `RAGPipeline`、`IndexStats`、`AnswerResult`、`RAGIndexError` |
| `rag/evaluation.py` | 检索评测 | `EvalItem`、`EvalReport`、`load_eval_set`、`evaluate_retrieval`、`evaluate_modes` |

依赖方向是单向的：`chunker` -> `embedders` -> `retrievers` -> `generator` -> `pipeline` -> `evaluation`，
不会出现循环依赖。

---

## 4. 分块策略

`split_text(text, chunk_size=400, overlap=80)` 的切分顺序：

1. 统一换行符并去首尾空白；空文本直接返回空列表。
2. **标题成边界**：Markdown 标题行（`#` ~ `######`）单独成为一个"句子级单元"，同时 `chunk_documents`
   会按标题把文档拆成章节，每个片段记录它所属的最近标题（`Chunk.section`）。
3. **句子级单元**：普通行按 `。！？；!?;…` 与英文句点切句（英文句点只在后面是空白或行尾时切，避免切碎小数与版本号）。
4. **超长句硬切**：单个单元长度超过 `chunk_size` 时按字符硬切，保证块大小可控。
5. **累加 + 重叠**：按 `chunk_size` 预算累加单元；超出预算就落一个片段，然后从尾部按整句回取不超过 `overlap`
   字符的内容作为下一片段的重叠前缀。如果重叠加上新单元仍然超限，就放弃重叠，保证不出现"无限膨胀"的块。

参数校验：`chunk_size > 0`、`0 <= overlap < chunk_size`，否则抛 `ValueError`（界面上会给出中文提示）。

`chunk_documents` 产出的片段形如：

```json
{
  "chunk_id": "f03ed7a292::chunk-003",
  "doc_id": "f03ed7a292",
  "title": "NLP Embedding 极简双塔模型: 从 0 到 1 学习指南",
  "source": "docs/v1_nlp_embedding_tutorial.md",
  "section": "1. 数据集 (Dataset & Tokenization)",
  "position": 3,
  "text": "..."
}
```

`chunk_id` 用 `{doc_id}::chunk-{position:03d}`，`doc_id` 用来源路径的 md5 前 10 位，保证同一份文档重复加载时 ID 稳定。

---

## 5. 向量器：HashingEmbedder 与 DualEncoderEmbedder

### 5.1 HashingEmbedder（免训练、确定性）

教学项目必须做到"**clone 下来就能跑**"，因此默认向量器不依赖任何训练结果：

- 特征来源三类，用前缀区分特征空间：
  - `c:` 字符 unigram（去空白后逐字）；
  - `b:` 字符 bigram（相邻两字）；
  - `w:` jieba 词（小写、长度 >= 2、过滤纯标点）。
- 每个特征用 `zlib.crc32(token) % dim` 映射到固定维度（**不用 Python 内置 `hash`**，因为它随进程随机化，
  会导致索引跨进程不可复现）。
- 词频做亚线性缩放 `1 + log(tf)`，避免高频虚词主导向量。
- 最后按行做 L2 归一化，得到 `(N, dim)` 的 float32 矩阵。
- `name = f"hashing:{dim}"`，维度默认 256。

### 5.2 DualEncoderEmbedder（复用训练成果）

`DualEncoderEmbedder(engine)` 用 duck typing 适配 `DualEncoderEngine`：
只需要 `engine.encode(texts)`、`engine.embed_dim`、`engine.model_type` 三个成员，
所以 `rag/embedders.py` 不需要 import torch 或 engine 模块。

- `dim = engine.embed_dim`
- `name = f"dual_encoder:{model_type}:{embed_dim}"`
- `encode` 调用引擎后统一再做一次 L2 归一化，保证"内积即余弦"。

在界面上把"索引向量器"切换为"双塔模型"，就可以用自己训练的双塔模型构建 RAG 索引；
因为索引 meta 里记录了 `embedder_name`，加载时会校验一致性，避免把 128 维的旧索引塞进 256 维的新空间。

---

## 6. 稀疏检索：BM25

`BM25Retriever` 手写 Okapi BM25，全部中间量（`term_freqs`、`doc_len`、`avgdl`、`doc_freq`、`idf`）都是公开属性，可打印：

```
score(q, d) = sum_t IDF(t) * ( f(t,d) * (k1 + 1) ) / ( f(t,d) + k1 * (1 - b + b * |d| / avgdl) )
IDF(t)      = log(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
```

- `k1`（默认 1.5）控制词频饱和速度；
- `b`（默认 0.75）控制文档长度归一化强度；
- `search` 按分数降序返回 `[(片段下标, 分数)]`，**分数为 0 的片段会被过滤**；
- `get_scores(query)` 返回全量分数数组，供混合检索回填 `bm25_score` 与白盒展示。

分词 `tokenize(text)` = jieba 小写词 + 中文相邻字 bigram（去空白与纯标点），
bigram 用来弥补分词边界误差，例如"混合检索"被切成"混合 / 检索"时仍能靠"混合""合检""检索"命中。

---

## 7. 稠密检索：DenseRetriever

- `fit(chunks)` 编码并 L2 归一化，优先构建 `faiss.IndexFlatIP(dim)`（内积索引，归一化后等价于余弦），
  faiss 不可用时自动退回 numpy 矩阵乘 `embeddings @ query_vec`。
- `search(query, top_k)` 返回 `[(片段下标, 余弦分数)]`。
- `embeddings` 属性暴露向量矩阵，供 MMR 复用（**不重复编码**）。
- `score_all(query)` 返回全量分数，供混合检索回填 `vector_score`。
- 加载已保存索引时用 `fit(chunks, embeddings=...)` 直接灌入磁盘上的向量，跳过编码。

---

## 8. 混合检索与 RRF

向量检索与 BM25 的失败模式互补：前者懂语义但可能漏掉型号/编号，后者字面精准但不理解同义改写。

难点是两路分数不可比（BM25 无上界，余弦在 -1 ~ 1），因此本项目用 **RRF（倒数排名融合）**，
只使用排名、不做任何分数归一化：

```
RRF(d) = sum_over_lists 1 / (k + rank(d))        # rank 从 1 开始，k 常取 60
```

实现细节：

- 两路各取 `candidate_k = max(top_k * 4, 20)` 条候选；
- 用 `reciprocal_rank_fusion([dense_hits, bm25_hits], k=60, top_k=top_k)` 融合；
- 同分时按"首次出现顺序"稳定排序，结果可复现；
- 融合结果再通过 `dense.score_all` 与 `bm25.get_scores` 回填两路原始分数，方便界面展示"这一条是靠谁召回的"。

---

## 9. MMR 最大边际相关性重排

```
MMR(d) = argmax [ lambda * sim(q, d) - (1 - lambda) * max_{s in 已选} sim(d, s) ]
```

- `lambda = 1.0` 退化为纯相关性排序；`lambda` 越小越强调多样性；
- 每轮贪心选一条，然后更新"候选与已选集合的最大相似度"，直到选满 `top_k`；
- 只需要向量之间的余弦相似度，因此直接复用 `DenseRetriever.embeddings`；
- 重排只改 `rank`，`score` 仍沿用原检索分数（保证分数可比、可解释）；
- 边界安全：`top_k` 大于候选数时自动截断；`query_vec=None` 时改用 `candidate_scores` 作为相关性项。

---

## 10. 生成阶段

### 10.1 Prompt 组装

`build_prompt(question, contexts)` 返回 `(system_prompt, user_prompt)`：

- system：只依据给定资料回答、引用标注编号如 `[1]`、资料不足时明确说明"无法从知识库确定"、不要编造；
- user：资料按 `[编号] 标题（来源）` + 正文 逐条拼接，最后附上问题；
- 若 `contexts` 为空，仍然给出一个合理的 prompt（明确告知"没有检索到任何资料"）。

### 10.2 ExtractiveGenerator（离线抽取式，默认）

不调用任何模型，完全确定性：

1. 把每个片段切成句子（去掉 Markdown 标题井号）；
2. 对每个片段挑出与问题 token 交集最多的句子（`len(sentence) >= 4` 过滤碎片）；
3. 最多取 4 句，按片段排名顺序输出，并标注 `[编号]`。

输出形态：

```
根据知识库检索结果整理（离线抽取模式，未调用大模型）：
1. 句子内容 [1]
2. 句子内容 [2]
```

若没有任何上下文，输出"知识库中没有检索到与该问题相关的内容，请尝试调整问题或先构建知识库。"

### 10.3 OpenAICompatibleGenerator（大模型）

- 只用标准库 `urllib.request` POST 到 `{base_url}/chat/completions`，不引入任何新依赖；
- 默认值来自环境变量 `RAG_LLM_BASE_URL` / `RAG_LLM_API_KEY` / `RAG_LLM_MODEL`
  （model 默认 `gpt-4o-mini`，base_url 默认 `https://api.openai.com/v1`）；
- 请求体：`{model, messages:[system, user], temperature, stream: false}`，头部 `Authorization: Bearer {api_key}`；
- 解析 `choices[0].message.content`；
- 未配置 API Key、HTTP 错误（附带响应体片段）、连接失败、超时、响应无法解析，统一包装为 `GeneratorError`，
  错误信息是中文可读的；
- `base_url` 可以指向本地 mock 服务，方便离线测试。

### 10.4 回退机制

`RAGPipeline.answer()` 捕获 `GeneratorError`（以及任何生成器内部异常）后：

1. 改用 `ExtractiveGenerator` 重新生成；
2. `AnswerResult.used_fallback = True`；
3. `AnswerResult.warning` 写明失败原因；
4. 界面上用 `st.warning` 展示该提示。

这样"配错 Key""断网""模型名写错"都不会让页面崩溃，学习者还能继续看到检索链路是否正常。

---

## 11. 索引持久化

`save("output/rag_index")` 写三个文件，`RAGPipeline.load()` 反向读取：

| 文件 | 内容 |
| :--- | :--- |
| `chunks.json` | 全部 `Chunk` 的字典数组（含 `chunk_id`、`source`、`section`、`position`、`text`） |
| `embeddings.npy` | float32 归一化向量矩阵 `(num_chunks, dim)` |
| `meta.json` | `embedder_name`、`embed_dim`、`chunk_size`、`chunk_overlap`、`created_at`、`num_docs`、`num_chunks`、`sources`、`docs`（doc_id/title/source） |

加载时的校验链（任何一步失败都抛中文 `RAGIndexError`）：

1. 三个文件是否存在；
2. JSON / npy 是否能解析；
3. `embeddings` 行数是否等于片段数、列数是否等于 `meta.embed_dim`；
4. 向量器是否一致：`embedder is None` 时仅允许 `hashing:` 索引（按 meta 维度重建）；
   双塔索引必须传入对应的 `embedder`，否则提示"该索引由双塔模型向量器构建，加载时需要传入当前模型对应的 embedder"；
5. 传入 `embedder` 时校验 `name` 与 `dim` 是否与 meta 一致。

加载后**不重新编码**：`DenseRetriever.fit(chunks, embeddings=...)` 直接灌入磁盘向量，`BM25Retriever` 由片段文本重建统计量。

本项目交付时已经预构建了内置索引（来源 `docs/*.md` + `data/rag_docs/*.md`，
`HashingEmbedder(dim=256)`、`chunk_size=400`、`chunk_overlap=80`），因此 `streamlit run app.py`
启动后第一个 Tab 可以直接提问。

---

## 12. 检索评测指标

评测集 `data/rag_eval.json` 是 JSON 数组，每项：

```json
{
  "question": "RRF 倒数排名融合的公式是什么，k 一般取多少？",
  "expected_sources": ["rag_basics.md"],
  "expected_keywords": ["RRF", "60"],
  "note": "考察混合检索的排名融合"
}
```

相关性判定 `is_relevant(chunk, item)`：片段的来源文件名（basename，兼容 `/` 与 `\`）命中 `expected_sources`，
且若 `expected_keywords` 非空，片段正文需包含其中至少一个关键词（不区分大小写）。

二值相关性下的指标：

```
Hit@K  = mean( 1[存在相关片段 in Top-K] )
RR     = 1 / rank_first_relevant        （未命中记 0）
MRR    = mean(RR)
DCG@K  = sum_{i=1..K} rel_i / log2(i + 1)
IDCG@K = sum_{i=1..R} 1 / log2(i + 1)   （R 为 Top-K 内实际召回的相关片段数）
nDCG@K = DCG@K / IDCG@K                 （未命中记 0）
```

`evaluate_modes(pipeline, items, top_k=5, modes=("vector","bm25","hybrid"))` 一次跑完三种模式，
返回 `{mode: EvalReport}`；`EvalReport.to_rows()` 直接给出适合表格展示的逐题明细。
空评测集不会除零，全部指标为 0 且 `num_questions = 0`。

实测（内置知识库、Top-K=5、12 道题）：向量检索 Hit@5 = 0.917，BM25 Hit@5 = 1.0，混合检索 Hit@5 = 1.0。

---

## 13. Streamlit 新界面说明

侧边栏分三块：

1. **[RAG 检索设置]**：检索模式（混合 / 向量 / BM25）、Top-K、MMR 开关与 lambda、索引向量器（哈希 / 双塔）。
2. **[RAG 生成设置]**：离线抽取式 / OpenAI 兼容大模型 API；选 API 时展开 base_url、api_key、model、temperature。
3. **[Embedding 训练参数]**（`expander` 收纳）：原有全部训练控件（模型架构、数据规模、推荐参数、Epochs、
   Learning Rate、Batch Size、词向量维度、开始训练、保存模型）。保存模型时除 `model_weights.pth` 与 `tokenizer.pkl`，
   额外写 `output/model_meta.json`。

主区域 5 个 Tab：

| Tab | 内容 |
| :--- | :--- |
| 1. RAG 智能问答 | 无索引时一键构建内置知识库；有索引时展示索引摘要、提问、回答、生成器/耗时/回退提示、可展开的 Prompt 与 Top-K 召回证据、历史问答 |
| 2. 知识库管理 | 数据源勾选（docs / data/rag_docs / 上传 / 粘贴）、分块参数、构建或重建索引、索引统计、来源列表、片段预览表 |
| 3. 检索对比与评测 | 同一问题三路检索对比（含毫秒耗时）、评测集加载、三模式评测汇总表与逐题明细 |
| 4. Embedding 模型实验室 | 内部再分 3 个子 Tab：训练与评估监控（Loss/Acc 曲线、相似度分布直方图）、空间特征降维（PCA）、模型预测（两句话相似度） |
| 5. 向量检索实验 (LCQMC) | 原有 LCQMC 向量库构建、`.npy`/`.pkl` 缓存、FAISS IVFFlat 倒排索引、PyTorch 与 FAISS 双轨检索耗时对比 |

Session State 在原有 `model_state / tokenizer / model_type / loss_history / acc_history / train_version / vector_db`
基础上新增 `rag_pipeline`（当前索引管线）、`rag_history`（最近 10 条问答）、`rag_index_message`（自动加载提示）。
首次运行若 `output/rag_index` 存在会自动加载；加载失败则静默置空并在界面上给出提示，不会崩溃。

---

## 14. 如何运行与扩展

```bash
pip install -r requirements.txt
D:/Python/python -m streamlit run app.py
```

可选环境变量：

```bash
RAG_LLM_BASE_URL=https://api.openai.com/v1
RAG_LLM_API_KEY=sk-xxxx
RAG_LLM_MODEL=gpt-4o-mini
```

扩展方向（都很轻量）：

- **换向量器**：实现 `BaseEmbedder` 子类（提供 `name`、`dim`、`encode`），传给 `RAGPipeline(embedder=...)` 即可；
- **换生成器**：实现带 `generator_name` 与 `generate(question, contexts)` 的类，失败时抛 `GeneratorError`；
- **换融合策略**：`reciprocal_rank_fusion` 接受任意多路结果，可以再加入第三路（例如标题检索）；
- **加评测题**：往 `data/rag_eval.json` 追加对象，重新运行评测即可，不需要改代码。

---

## 15. 已知限制

1. `HashingEmbedder` 只捕捉字面重叠（字 / bigram / 词），不具备真正的同义改写理解能力；
   语义能力需要切换到"双塔模型"向量器，或后续接入更强的预训练句向量模型。
2. `DenseRetriever` 使用暴力内积索引，适合教学规模的几千到几万片段；更大规模需要换成倒排索引（见 Tab 5 的实验）。
3. 生成器不做多轮对话与查询改写；追问能力有限。
4. 索引是全量重建式的，没有做增量更新与删除。
5. 评测集只有 12 道题，指标只用于教学对照，不代表生产效果。
6. 生成阶段不做引用对齐校验（回答里的 `[编号]` 由模型自行标注，抽取式模式天然对齐）。
