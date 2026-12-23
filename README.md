# RAG 智能检索与 Embedding 模型训练

中文 RAG（Retrieval-Augmented Generation，检索增强生成）项目。`rag/` 包用纯 Python 实现文档分块、向量化、查询改写、检索、融合、重排、生成、引用校验与评测；`app.py` 把这些环节展示在 Streamlit 界面上，分数、Prompt 与引用均可展开查看。项目同时保留原有的双塔 Embedding 训练、PCA 降维可视化与 LCQMC 向量检索实验。

## 架构

系统分为离线索引构建与在线检索生成两条链路，索引以本地文件持久化，评测模块与界面工作台直接复用同一套 `rag/` 管线。

![RAG 智能检索系统架构与全链路数据流](docs/images/rag_architecture.png)

## 功能

- RAG 管线：文档加载、分块、向量化、检索、重排、带引用生成、引用校验、评测；索引持久化为 `chunks.json`、`embeddings.npy`、`meta.json` 三个文件，启动时自动加载，不重复编码。
- 三种检索模式：稠密向量检索（FAISS 内积索引，numpy 兜底）、BM25 关键词检索（Okapi 公式）、混合检索（RRF 倒数排名融合，k=60）。
- 查询改写：规则式追问判定、历史问题补全、领域别名扩展、多查询 RRF 融合，不调用模型。
- 重排：词面相关性重排（覆盖率、标题章节命中、短语命中、原始分归一化四个分量）与 MMR 多样性重排，可组合为 `lexical+mmr`。
- 引用校验：解析回答中的 `[编号]` 与 `【编号】`，给出有效引用、无效引用与覆盖率。
- 增量索引：按来源新增或替换，内容未变化的来源不重复编码；支持列出来源与删除来源。
- 生成方式：离线抽取式（默认，不调用模型）与 OpenAI 兼容接口（标准库 `urllib` 实现），大模型失败时自动回退并给出提示。
- 评测：Hit@K、MRR、nDCG@K，以及回答级的关键词命中率、引用有效率、检索命中率；内置 16 道评测题。
- Embedding 实验：6 种双塔架构（MeanPooling、CNN、LSTM、Transformer、RoBERTa 冻结层、RoBERTa LoRA）、训练曲线、相似度分布直方图、PCA 二维投影、相似度预测、LCQMC 向量库与 FAISS IVFFlat 双轨检索对比。

## 快速开始

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

项目验证环境为 `D:/Python/python`（Python 3.11），解释器路径不同时替换命令中的 `python`。启动后访问 `http://localhost:8501`；首次启动在第一个 Tab 点击"一键构建内置知识库"即可生成 `output/rag_index`（该目录不入库），本地若已存在该索引，启动时会自动加载。

可选环境变量：

| 环境变量 | 说明 | 默认值 |
| --- | --- | --- |
| `RAG_LLM_BASE_URL` | OpenAI 兼容接口地址 | `https://api.openai.com/v1` |
| `RAG_LLM_API_KEY` | API Key，为空时生成抛错并回退到离线抽取式 | 空 |
| `RAG_LLM_MODEL` | 模型名称 | `gpt-4o-mini` |

## 界面

5 个主 Tab：

- RAG 智能问答（Tab 1）：构建内置知识库、查看索引摘要、提问、带引用的回答、引用校验结论、可展开的 Prompt / 查询改写计划 / Top-K 证据（含重排分与被回答引用两列）、历史问答与清空历史。
- 知识库管理（Tab 2）：选择数据源与分块参数，全量重建或增量更新索引，查看索引统计、来源管理与片段预览，删除所选来源。
- 检索对比与评测（Tab 3）：三路检索对比、三模式评测、增强策略对比、回答级评测，并导出 Markdown 评测报告到 `output/eval_reports/`。
- Embedding 模型实验室（Tab 4）：训练与评估监控、空间特征降维、模型预测。
- 向量检索实验 (LCQMC)（Tab 5）：构建向量库（`.npy` 与 `.pkl` 缓存）、FAISS IVFFlat 倒排索引、PyTorch 与 FAISS 双轨检索耗时对比。

### 界面截图

RAG 智能问答（Tab 1，混合检索 + 词面重排 + 查询改写，展示带引用回答、引用校验与展开的 Top-K 证据表）：

![RAG 智能问答界面](docs/images/tab1_rag_qa.png)

知识库管理（Tab 2，展示数据源与分块配置、增量更新状态、索引指标与来源管理表）：

![知识库管理界面](docs/images/tab2_kb_management.png)

检索对比与评测（Tab 3，展示三路检索并排对比、增强策略评测指标、回答级评测与报告导出状态）：

![检索对比与评测界面](docs/images/tab3_retrieval_eval.png)

侧边栏三组设置：

- `[RAG 检索设置]`：检索模式、Top-K、重排策略、MMR lambda、查询改写开关、索引向量器。
- `[RAG 生成设置]`：离线抽取式或 OpenAI 兼容大模型 API。
- `[Embedding 训练参数]`：模型架构、数据规模、Epochs、Learning Rate、Batch Size、词向量维度、开始训练、保存模型。

## 目录结构

- `app.py`：Streamlit 主入口，5 个 Tab 与侧边栏配置。
- `.streamlit/config.toml`：Streamlit 原生浅色主题配置，主色 `#0f766e`。
- `rag/`：RAG 核心包，纯 Python，不依赖 streamlit 与 torch。
  - `chunker.py`（分块与文档加载）、`embedders.py`（向量器）、`retrievers.py`（BM25 / Dense / RRF / MMR）、`query.py`（查询改写）、`rerank.py`（词面重排）。
  - `citation.py`（引用校验）、`generator.py`（Prompt 与生成器）、`pipeline.py`（RAGPipeline）、`evaluation.py`（评测）。
- `data.py`、`model.py`、`engine.py`、`train.py`：双塔 Embedding 的分词、模型、推理引擎与训练循环。
- `data/`：`lcqmc_mini.csv`、`lcqmc_2w.csv`、`lcqmc_max.csv`、`rag_eval.json`（16 道评测题）、`rag_docs/rag_basics.md`（内置 RAG 知识文档）。
- `docs/`：`v1` 至 `v5` 教学文档；`docs/images/` 存放 README 使用的架构图与界面截图。
- `output/`：运行时生成的训练权重、索引与评测报告落盘目录（不入库）。
- `tests/`：pytest 测试套件。
- `.github/workflows/ci.yml`：轻量 CI 工作流，仅安装 `pytest`、`numpy`、`jieba` 运行 `rag/` 单元测试与 `compileall`。
- `LICENSE`：MIT 开源协议。
- `requirements.txt`：依赖清单。

## 评测

内置知识库实测结果：HashingEmbedder dim=256，chunk_size=400，chunk_overlap=80，16 道题，Top-K=5。三种检索模式：

| 模式 | Hit@5 | MRR | nDCG@5 |
| --- | --- | --- | --- |
| vector | 0.875 | 0.674 | 0.717 |
| bm25 | 1.000 | 0.833 | 0.860 |
| hybrid | 1.000 | 0.766 | 0.823 |

增强策略对比，均以 hybrid 为底座：

| 策略 | Hit@5 | MRR | nDCG@5 |
| --- | --- | --- | --- |
| hybrid | 1.000 | 0.766 | 0.823 |
| hybrid+rewrite | 1.000 | 0.792 | 0.823 |
| hybrid+lexical | 1.000 | 0.859 | 0.890 |
| hybrid+rewrite+lexical | 1.000 | 0.859 | 0.878 |

回答级评测，hybrid 模式加离线抽取式生成：

| 指标 | 数值 | 定义 |
| --- | --- | --- |
| 关键词命中率 | 0.8125 | 回答中出现至少一个期望关键词的题目占比 |
| 引用有效率 | 1.0000 | 回答带引用且引用编号全部落在 `1..Top-K` 内的题目占比 |
| 检索命中率 | 1.0000 | Top-K 中至少一条片段与题目相关的题目占比 |

词面重排把 MRR 从 0.766 提升到 0.859。关键词命中率低于 1.0 源于离线抽取式生成器偏好短句，属于抽取式生成的限制，记录在 `docs/v5_rag_advanced_iteration.md` 的已知限制一节。

## 测试

```bash
D:/Python/python -m pytest tests -q
D:/Python/python -m compileall -q rag app.py
D:/Python/python -c "from streamlit.testing.v1 import AppTest; at = AppTest.from_file('app.py', default_timeout=60).run(); print('exceptions:', len(at.exception))"
```

## 文档

- `docs/v1_nlp_embedding_tutorial.md`：双塔 Embedding 基础，分词与 MeanPooling、CNN、LSTM、Transformer。
- `docs/v2_pretrained_and_lora_tutorial.md`：预训练底座与 LoRA 微调、训练加速。
- `docs/v3_retrieval_scale_and_advanced_training.md`：向量落盘缓存、FAISS 倒排索引、Warmup、Cosine 与 Early Stop。
- `docs/v4_rag_intelligent_retrieval.md`：RAG 架构、分块、向量器、BM25、混合检索、MMR、生成与回退、索引持久化、评测指标、界面说明与已知限制。
- `docs/v5_rag_advanced_iteration.md`：查询改写、词面重排、引用校验、增量索引与来源管理、回答级评测、API 变更与已知限制。
- `data/rag_docs/rag_basics.md`：内置 RAG 知识手册，同时是知识库来源与评测题来源。
