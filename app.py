# streamlit run app.py
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from engine import DualEncoderEngine
import torch
import pickle
import matplotlib.pyplot as plt
import time
import faiss
from datetime import datetime

from rag import (
    DualEncoderEmbedder,
    ExtractiveGenerator,
    HashingEmbedder,
    OpenAICompatibleGenerator,
    RAGError,
    RAGPipeline,
    evaluate_answers,
    evaluate_modes,
    evaluate_strategies,
    load_documents_from_bytes,
    load_documents_from_dir,
    load_eval_set,
    make_document_from_text,
)

RAG_INDEX_DIR = "output/rag_index"

# ============================================================================
# 全局样式（浅色知识工作台风格；与 .streamlit/config.toml 的主题色保持一致）
# ============================================================================
GLOBAL_CSS = """
:root {
  --rag-primary: #0f766e;
  --rag-primary-dark: #0b5f59;
  --rag-primary-soft: #eef7f5;
  --rag-ink: #0f172a;
  --rag-muted: #64748b;
  --rag-line: #e2e8f0;
  --rag-surface: #ffffff;
  --rag-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
}

/* ---------------------------------------------------------------- 全局与背景 */
html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"],
[data-testid="stMarkdownContainer"] {
  font-family: "Inter", "Segoe UI", "PingFang SC", "Microsoft YaHei", "Noto Sans SC", sans-serif;
}

/* 图标字体不能被上面的字体栈覆盖，否则 Material 图标会显示成连字文本 */
[data-testid="stIconMaterial"] {
  font-family: "Material Symbols Rounded", "Material Icons", sans-serif !important;
  font-feature-settings: "liga" !important;
}

[data-testid="stAppViewContainer"] {
  background-color: #f4f7fb;
  background-image:
    radial-gradient(1200px 480px at 8% -10%, rgba(15, 118, 110, 0.08), rgba(244, 247, 251, 0) 70%),
    radial-gradient(900px 420px at 96% 0%, rgba(15, 23, 42, 0.05), rgba(244, 247, 251, 0) 72%);
  background-repeat: no-repeat;
  color: #0f172a;
}

[data-testid="stMainBlockContainer"], .block-container {
  max-width: 1480px;
  padding: 2.1rem 2.4rem 3.4rem;
}

[data-testid="stHeader"] {
  background: transparent;
  box-shadow: none;
}

[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu,
footer, [data-testid="stFooter"], [data-testid="stStatusWidget"] {
  display: none !important;
}

/* 保留侧边栏折叠 / 展开控件可点击 */
[data-testid="stSidebarCollapsedControl"], [data-testid="stSidebarCollapseButton"] {
  display: flex !important;
  visibility: visible !important;
}

/* ------------------------------------------------------------------ 标题区 */
h1 {
  font-size: 34px;
  font-weight: 800;
  letter-spacing: -0.4px;
  color: #0f172a;
  line-height: 1.25;
  padding: 0 0 14px 0;
  margin: 0 0 10px 0;
  position: relative;
}

h1::after {
  content: "";
  position: absolute;
  left: 0;
  bottom: 0;
  width: 96px;
  height: 4px;
  border-radius: 4px;
  background: linear-gradient(90deg, #0f766e, rgba(15, 118, 110, 0.12));
}

/* ------------------------------------------------------------------ 正文文本 */
[data-testid="stMarkdownContainer"] p {
  font-size: 15px;
  line-height: 1.65;
}

[data-testid="stMarkdownContainer"] h2 {
  font-size: 22px;
  font-weight: 700;
  color: #0f172a;
}

[data-testid="stMarkdownContainer"] h3 {
  font-size: 18px;
  font-weight: 700;
  color: #0f172a;
  padding-left: 11px;
  border-left: 3px solid #0f766e;
  line-height: 1.45;
  margin: 10px 0 12px;
}

a, [data-testid="stMarkdownContainer"] a {
  color: #0f766e;
  text-decoration: none;
}

a:hover {
  color: #0b5f59;
  text-decoration: underline;
}

hr {
  border: none;
  border-top: 1px solid #e2e8f0;
  margin: 1.1rem 0;
}

/* -------------------------------------------------------------------- 副标题 */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
  font-size: 14.5px;
  line-height: 1.6;
  color: #64748b;
}

[data-testid="stMain"] [data-testid="stCaptionContainer"] {
  max-width: 1040px;
}

/* ------------------------------------------------------------ 顶部信息条（新增） */
.rag-hero-strip {
  margin: 6px 0 22px;
  padding: 14px 18px;
  background: #ffffff;
  border: 1px solid #e2e8f0;
  border-radius: 14px;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
}

.rag-hero-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.rag-chip {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 5px 12px;
  border-radius: 999px;
  background: #f1f5f9;
  border: 1px solid #e2e8f0;
  color: #334155;
  font-size: 13px;
  font-weight: 600;
  line-height: 1.4;
}

.rag-chip-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #0f766e;
  flex: 0 0 auto;
}

.rag-hero-note {
  margin: 10px 0 0;
  font-size: 13.5px;
  line-height: 1.6;
  color: #64748b;
}

/* -------------------------------------------------------------------- 侧边栏 */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
  border-right: 1px solid #e2e8f0;
}

[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  padding-top: 1rem;
}

[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
  font-size: 14px;
  font-weight: 700;
  letter-spacing: 0.3px;
  color: #0f172a;
  line-height: 1.45;
  padding: 0 0 0 10px;
  border-left: 3px solid #0f766e;
  border-bottom: none;
  margin: 4px 0 10px;
}

[data-testid="stSidebar"] hr {
  border-top: 1px solid #e2e8f0;
  margin: 14px 0;
}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
  font-size: 12.5px;
  line-height: 1.55;
  color: #64748b;
}

[data-testid="stSidebar"] [data-testid="stExpander"] {
  border-radius: 12px;
  box-shadow: none;
}

/* ----------------------------------------------------------------------- Tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 8px;
  flex-wrap: wrap;
  row-gap: 8px;
  background: #ffffff;
  border: 1px solid #e2e8f0;
  border-radius: 14px;
  padding: 8px;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
}

.stTabs [data-baseweb="tab"] {
  border: none;
  border-radius: 10px;
  padding: 9px 16px;
  font-size: 14px;
  font-weight: 600;
  color: #475569;
  background: transparent;
  transition: background-color 0.16s ease, color 0.16s ease;
}

.stTabs [data-baseweb="tab"]:hover {
  background: #f1f5f9;
  color: #0f172a;
}

.stTabs [data-baseweb="tab"][aria-selected="true"] {
  background: linear-gradient(135deg, #0f766e, #115e59);
  color: #ffffff;
  box-shadow: 0 2px 8px rgba(15, 118, 110, 0.28);
}

.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
  display: none !important;
}

/* 嵌套子 Tab（Embedding 模型实验室内部）用更轻的容器区分层级 */
.stTabs .stTabs [data-baseweb="tab-list"] {
  background: #f8fafc;
  box-shadow: none;
  padding: 6px;
  border-radius: 12px;
}

.stTabs .stTabs [data-baseweb="tab"] {
  font-size: 13.5px;
  padding: 7px 14px;
}

/* ---------------------------------------------------------------------- 按钮 */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
  border-radius: 10px;
  border: 1px solid #cbd5e1;
  background: #ffffff;
  color: #0f172a;
  font-size: 14px;
  font-weight: 600;
  padding: 0.5rem 1rem;
  transition: transform 0.16s ease, background-color 0.16s ease, border-color 0.16s ease;
}

.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: #0f766e;
  background: #eef7f5;
  color: #0b5f59;
  transform: translateY(-1px);
}

.stButton > button:active, .stDownloadButton > button:active {
  transform: translateY(0);
}

.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, #0f766e, #0d9488);
  border-color: #0f766e;
  color: #ffffff;
  box-shadow: 0 2px 10px rgba(15, 118, 110, 0.26);
}

.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
  background: linear-gradient(135deg, #0d8b81, #14b8a6);
  border-color: #0d8b81;
  color: #ffffff;
}

/* ------------------------------------------------------------------ 输入控件 */
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div {
  border-radius: 10px !important;
  border: 1px solid #cbd5e1 !important;
  background-color: #ffffff !important;
  font-size: 14px;
}

[data-baseweb="input"] input, [data-baseweb="textarea"] textarea {
  color: #0f172a !important;
  font-size: 14px;
}

[data-baseweb="input"]:focus-within,
[data-baseweb="textarea"]:focus-within,
[data-baseweb="select"] > div:focus-within {
  border-color: #0f766e !important;
  box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.14);
}

[data-testid="stFileUploader"] section, [data-testid="stFileUploaderDropzone"] {
  border-radius: 10px;
  border: 1px dashed #cbd5e1;
  background: #ffffff;
}

[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label, label {
  font-size: 13px;
  font-weight: 600;
  color: #334155;
}

/* -------------------------------------------------------------------- 指标卡 */
[data-testid="stMetric"] {
  position: relative;
  overflow: hidden;
  background: #ffffff;
  border: 1px solid #e2e8f0;
  border-radius: 14px;
  padding: 15px 16px 12px;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
}

[data-testid="stMetric"]::before {
  content: "";
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 3px;
  background: linear-gradient(90deg, #0f766e, #5eead4);
}

[data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] {
  font-size: 12px !important;
  font-weight: 600;
  letter-spacing: 0.2px;
  color: #64748b !important;
}

[data-testid="stMetricValue"] {
  font-size: 24px;
  font-weight: 700;
  line-height: 1.25;
  color: #0f172a;
  word-break: break-word;
}

/* -------------------------------------------------------------------- 提示框 */
[data-testid="stAlert"], [data-baseweb="notification"] {
  border-radius: 12px;
  padding: 12px 14px;
  font-size: 14px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}

[data-baseweb="notification"] {
  border-left-width: 4px !important;
  border-left-style: solid !important;
}

[data-baseweb="notification"][kind="info"] {
  border-left-color: #0284c7 !important;
}

[data-baseweb="notification"][kind="positive"] {
  border-left-color: #059669 !important;
}

[data-baseweb="notification"][kind="warning"] {
  border-left-color: #d97706 !important;
}

[data-baseweb="notification"][kind="error"] {
  border-left-color: #dc2626 !important;
}

/* -------------------------------------------------------------------- Expander */
[data-testid="stExpander"] {
  background: #ffffff;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  overflow: hidden;
  margin-bottom: 0.6rem;
}

[data-testid="stExpander"] details {
  border: none;
  background: transparent;
}

[data-testid="stExpander"] summary {
  padding: 12px 16px;
  font-size: 14px;
  font-weight: 600;
  color: #0f172a;
  background: #ffffff;
}

[data-testid="stExpander"] summary:hover {
  background: #f8fafc;
}

[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
  padding: 4px 16px 14px;
  border-top: 1px solid #f1f5f9;
}

/* -------------------------------------------------------------------- 数据表 */
[data-testid="stDataFrame"] {
  background: #ffffff;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  overflow: hidden;
}

/* -------------------------------------------------------------------- 代码块 */
.stCode pre, [data-testid="stCode"] pre, [data-testid="stCodeBlock"] pre {
  background: #0f172a !important;
  border: 1px solid #1e293b;
  border-radius: 12px;
  padding: 14px 16px;
  max-height: 360px;
  overflow: auto;
}

.stCode pre code, [data-testid="stCode"] pre code, [data-testid="stCodeBlock"] pre code {
  background: transparent !important;
  color: #e2e8f0 !important;
  font-family: "JetBrains Mono", "Cascadia Mono", "Consolas", "SFMono-Regular", monospace;
  font-size: 12.5px;
  line-height: 1.6;
  padding: 0 !important;
  border-radius: 0 !important;
}

[data-testid="stMarkdownContainer"] code {
  background: #eef7f5;
  color: #0b5f59;
  border-radius: 5px;
  padding: 1px 5px;
  font-size: 0.9em;
}

/* -------------------------------------------------------------------- 图表图片 */
.stChart, [data-testid="stVegaLiteChart"], [data-testid="stImage"], .stPyplot {
  background: #ffffff;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  padding: 10px;
}

/* ---------------------------------------------------------------------- 滚动条 */
::-webkit-scrollbar {
  width: 10px;
  height: 10px;
}

::-webkit-scrollbar-track {
  background: transparent;
}

::-webkit-scrollbar-thumb {
  background: #cbd5e1;
  border: 2px solid transparent;
  border-radius: 999px;
  background-clip: content-box;
}

::-webkit-scrollbar-thumb:hover {
  background: #94a3b8;
  background-clip: content-box;
}

/* -------------------------------------------------------------------- 响应式 */
@media (max-width: 900px) {
  [data-testid="stMainBlockContainer"], .block-container {
    padding: 1.2rem 1rem 2.5rem;
  }

  h1 {
    font-size: 26px;
  }

  .stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    padding: 6px;
  }

  .stTabs [data-baseweb="tab"] {
    font-size: 13px;
    padding: 8px 12px;
  }

  [data-testid="stMetricValue"] {
    font-size: 20px;
  }
}
"""

HERO_STRIP_HTML = """
<div class="rag-hero-strip">
  <div class="rag-hero-chips">
    <span class="rag-chip"><span class="rag-chip-dot"></span>混合检索 RRF</span>
    <span class="rag-chip"><span class="rag-chip-dot"></span>查询改写 Multi-Query</span>
    <span class="rag-chip"><span class="rag-chip-dot"></span>引用校验</span>
    <span class="rag-chip"><span class="rag-chip-dot"></span>增量索引</span>
  </div>
  <p class="rag-hero-note">知识库构建、检索、重排、生成与评测全链路可展开查看。</p>
</div>
"""


def inject_global_styles() -> None:
    """注入全局 CSS（页面启动时调用一次，统一浅色知识工作台视觉）。"""
    st.markdown("<style>" + GLOBAL_CSS + "</style>", unsafe_allow_html=True)


def render_hero_strip() -> None:
    """渲染顶部信息条：四个能力标签 + 一句流程说明（纯 CSS 色块，无图标字符）。"""
    st.markdown(HERO_STRIP_HTML, unsafe_allow_html=True)


st.set_page_config(page_title="RAG 智能检索与 Embedding 实验室", layout="wide")
inject_global_styles()
st.title("RAG 智能检索与 Embedding 实验室")
st.caption(
    "主线任务：知识库构建 -> 分块 -> 向量 / BM25 混合检索 -> 重排 -> 带引用生成 -> 检索评测；"
    "同时保留原有的双塔 Embedding 训练、PCA 可视化与 LCQMC 向量检索实验。"
)
render_hero_strip()

# ============================================================================
# 侧边栏 1：RAG 检索设置
# ============================================================================
st.sidebar.header("[RAG 检索设置]")
retrieval_mode_label = st.sidebar.selectbox(
    "检索模式",
    ["混合检索 (向量 + BM25 + RRF)", "向量检索 (Dense)", "BM25 关键词检索"],
    index=0,
    key="rag_mode_select",
)
RAG_MODE_MAP = {
    "混合检索 (向量 + BM25 + RRF)": "hybrid",
    "向量检索 (Dense)": "vector",
    "BM25 关键词检索": "bm25",
}
rag_mode = RAG_MODE_MAP[retrieval_mode_label]

rag_top_k = st.sidebar.slider("召回数量 Top-K", min_value=1, max_value=20, value=5, key="rag_top_k")

# 重排策略：把 v4 的"启用 MMR"复选框升级为一条可组合的重排链
RERANK_OPTIONS = {
    "不重排": "none",
    "词面相关性重排 (Lexical)": "lexical",
    "MMR 多样性重排": "mmr",
    "词面重排 + MMR": "lexical+mmr",
}
rag_rerank_label = st.sidebar.selectbox(
    "重排策略",
    list(RERANK_OPTIONS.keys()),
    index=0,
    key="rag_rerank_select",
)
rag_rerank = RERANK_OPTIONS[rag_rerank_label]
rag_mmr_lambda = st.sidebar.slider(
    "MMR lambda (相关性 <-> 多样性)",
    min_value=0.3,
    max_value=1.0,
    value=0.7,
    step=0.05,
    key="rag_mmr_lambda",
)
st.sidebar.caption("MMR lambda 仅在重排策略包含 MMR 时生效：lambda 越大越偏向相关性，越小越强调多样性。")

rag_rewrite_query = st.sidebar.checkbox(
    "启用查询改写 (追问补全 + 别名扩展 + 多查询融合)",
    value=True,
    key="rag_rewrite_cb",
)
embedder_label = st.sidebar.selectbox(
    "索引向量器 (构建知识库时使用)",
    ["内置哈希向量器 (免训练)", "双塔模型 (使用当前训练结果)"],
    index=0,
    key="rag_embedder_select",
)

# ============================================================================
# 侧边栏 2：RAG 生成设置
# ============================================================================
st.sidebar.markdown("---")
st.sidebar.header("[RAG 生成设置]")
generator_label = st.sidebar.radio(
    "回答生成方式",
    ["离线抽取式回答 (无需 API)", "OpenAI 兼容大模型 API"],
    index=0,
    key="rag_generator_radio",
)

llm_base_url = os.environ.get("RAG_LLM_BASE_URL", "https://api.openai.com/v1")
llm_api_key = os.environ.get("RAG_LLM_API_KEY", "")
llm_model = os.environ.get("RAG_LLM_MODEL", "gpt-4o-mini")
llm_temperature = 0.2
if generator_label.startswith("OpenAI"):
    llm_base_url = st.sidebar.text_input("API Base URL", value=llm_base_url, key="rag_llm_base_url")
    llm_api_key = st.sidebar.text_input("API Key", value=llm_api_key, type="password", key="rag_llm_api_key")
    llm_model = st.sidebar.text_input("模型名称 (model)", value=llm_model, key="rag_llm_model")
    llm_temperature = st.sidebar.slider(
        "temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.05, key="rag_llm_temperature"
    )
    st.sidebar.caption("也可以通过环境变量 RAG_LLM_BASE_URL / RAG_LLM_API_KEY / RAG_LLM_MODEL 配置。")
else:
    st.sidebar.caption("离线抽取式直接从召回片段中挑句子，不调用大模型，零配置即可运行。")

# ============================================================================
# 侧边栏 3：Embedding 训练参数（收纳进 expander，保留原有全部能力）
# ============================================================================
with st.sidebar.expander("Embedding 训练参数", expanded=False):
    st.markdown("[训练参数]")
    model_arch = st.selectbox(
        "模型架构",
        [
            "MeanPooling 极简双塔",
            "CNN 双塔",
            "LSTM 双塔",
            "Transformer 双塔",
            "RoBERTa 预训练双塔 (冻结层)",
            "RoBERTa LoRA 双塔",
        ],
        index=0,
        key="train_model_arch",
    )
    model_type_map = {
        "MeanPooling 极简双塔": "mean_pooling",
        "CNN 双塔": "cnn",
        "LSTM 双塔": "lstm",
        "Transformer 双塔": "transformer",
        "RoBERTa 预训练双塔 (冻结层)": "pretrained",
        "RoBERTa LoRA 双塔": "lora",
    }
    selected_model_type = model_type_map[model_arch]
    is_pretrained = selected_model_type in ("pretrained", "lora")

    dataset_scale = st.selectbox(
        "训练数据规模",
        [
            "全量集 (lcqmc_max, 约24w条)",
            "中型集 (lcqmc_2w, 约2w条)",
            "迷你集 (lcqmc_mini, 5k条)",
        ],
        index=0,
        key="train_dataset_scale",
    )
    dataset_map = {
        "全量集 (lcqmc_max, 约24w条)": "data/lcqmc_max.csv",
        "中型集 (lcqmc_2w, 约2w条)": "data/lcqmc_2w.csv",
        "迷你集 (lcqmc_mini, 5k条)": "data/lcqmc_mini.csv",
    }
    selected_dataset_path = dataset_map[dataset_scale]

    st.markdown("---")
    st.subheader("[推荐参数设置]")
    if is_pretrained:
        # 预训练模型使用独立的超参推荐策略 (低学习率、少轮次)
        if "max" in selected_dataset_path:
            st.info("[预训练-大语料] LR: 2e-5 | Epochs: 1-2 | Batch: 32")
            default_epochs, default_lr, default_batch = 1, 2e-5, 1
        elif "2w" in selected_dataset_path:
            st.info("[预训练-中语料] LR: 2e-5 | Epochs: 2-3 | Batch: 32")
            default_epochs, default_lr, default_batch = 2, 2e-5, 1
        else:
            st.info("[预训练-微语料] LR: 3e-5 | Epochs: 3-5 | Batch: 16")
            default_epochs, default_lr, default_batch = 3, 3e-5, 0
    else:
        if "max" in selected_dataset_path:
            st.info("大语料建议：Epochs: 1-3 | LR: 0.0005 | Batch Size: 128或256")
            default_epochs, default_lr, default_batch = 2, 0.0005, 3
        elif "2w" in selected_dataset_path:
            st.info("中语料建议：Epochs: 5-10 | LR: 0.001 | Batch Size: 64")
            default_epochs, default_lr, default_batch = 5, 0.001, 2
        else:
            st.info("微语料建议：Epochs: 15-30 | LR: 0.005 | Batch Size: 16")
            default_epochs, default_lr, default_batch = 15, 0.005, 0

    epochs = st.slider("Epochs", min_value=1, max_value=50, value=default_epochs, key="train_epochs")
    lr = st.number_input("Learning Rate", value=default_lr, format="%.6f", key="train_lr")
    batch_size = st.selectbox("Batch Size", [16, 32, 64, 128, 256], index=default_batch, key="train_batch_size")
    # 预训练模型底座固定 768 维，投影层输出仍可调节
    embed_dim = st.slider("词向量维度 (投影输出)", min_value=8, max_value=256, value=128, key="train_embed_dim")
    if is_pretrained:
        if selected_model_type == "lora":
            st.caption("注: LoRA 全量冻结底座, 仅训练 Q/V 低秩矩阵 + Pooling + 投影层")
        else:
            st.caption("注: RoBERTa 底座 hidden_size=768，此处控制投影层输出维度")

    st.markdown("---")
    start_train = st.button("开始训练", use_container_width=True, key="train_start_btn")
    if st.session_state.get("model_state") is not None:
        if st.button("保存模型到本地", use_container_width=True, key="train_save_btn"):
            os.makedirs("output", exist_ok=True)
            torch.save(st.session_state.model_state, "output/model_weights.pth")
            with open("output/tokenizer.pkl", "wb") as f:
                pickle.dump(st.session_state.tokenizer, f)
            # 额外落盘一份模型元信息，便于后续复用（如双塔向量器）
            import json

            meta = {"model_type": st.session_state.model_type, "embed_dim": int(embed_dim)}
            with open("output/model_meta.json", "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
            st.success("模型权重、词表与元信息已保存至 `output/` 目录！")

# ============================================================================
# Session State 初始化 + 索引自动加载
# ============================================================================
_SESSION_DEFAULTS = {
    "model_state": None,
    "tokenizer": None,
    "model_type": "mean_pooling",
    "loss_history": [],
    "acc_history": [],
    "train_version": 0,
    "vector_db": None,
    "rag_pipeline": None,
    "rag_history": [],
    "rag_index_message": "",
}
for _state_key, _state_value in _SESSION_DEFAULTS.items():
    if _state_key not in st.session_state:
        st.session_state[_state_key] = _state_value

if "rag_auto_load_done" not in st.session_state:
    st.session_state.rag_auto_load_done = True
    if os.path.isdir(RAG_INDEX_DIR):
        try:
            st.session_state.rag_pipeline = RAGPipeline.load(RAG_INDEX_DIR)
            st.session_state.rag_index_message = f"已自动加载本地索引：{RAG_INDEX_DIR}"
        except Exception as exc:  # noqa: BLE001 - 自动加载失败不应让页面崩溃
            st.session_state.rag_pipeline = None
            st.session_state.rag_index_message = f"自动加载 {RAG_INDEX_DIR} 失败：{exc}"

# ============================================================================
# Tabs（先定义容器，再处理训练逻辑，保证嵌套顺序正确）
# ============================================================================
tab_rag, tab_kb, tab_eval, tab_lab, tab_lcqmc = st.tabs(
    [
        "1. RAG 智能问答",
        "2. 知识库管理",
        "3. 检索对比与评测",
        "4. Embedding 模型实验室",
        "5. 向量检索实验 (LCQMC)",
    ]
)

with tab_lab:
    lab_t1, lab_t2, lab_t3 = st.tabs(["训练与评估监控", "空间特征降维", "模型预测"])


# ============================================================================
# 公共辅助函数
# ============================================================================
@st.cache_resource
def get_cached_engine(model_type, model_state_bytes, _tokenizer):
    """缓存加载的模型引擎，避免每次重新构建和加载权重。"""
    import io

    buffer = io.BytesIO(model_state_bytes)
    state = torch.load(buffer, weights_only=False)
    engine = DualEncoderEngine(model_type, embed_dim=embed_dim, tokenizer=_tokenizer, model_state=state)
    return engine


def get_loaded_engine():
    """从 session_state 中的权重重建（或命中缓存）双塔引擎。"""
    if not st.session_state.model_state or not st.session_state.tokenizer:
        return None
    import io

    buffer = io.BytesIO()
    torch.save(st.session_state.model_state, buffer)
    engine = get_cached_engine(st.session_state.model_type, buffer.getvalue(), st.session_state.tokenizer)
    return engine


device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


@st.cache_data
def compute_similarity_distribution(version, _engine, dataset_path):
    """计算数据集的全局相似度分布，通过 version 参数控制刷新"""
    df = pd.read_csv(dataset_path)

    # 使用统一推理引擎
    s1_list = df["sentence1"].tolist()
    s2_list = df["sentence2"].tolist()
    labels = df["label"].values

    sim_vals = _engine.predict_similarity(s1_list, s2_list, batch_size=256)

    pos_sims = sim_vals[labels == 1].tolist()
    neg_sims = sim_vals[labels == 0].tolist()

    return pos_sims, neg_sims


@st.cache_data
def get_pca_data(version, _engine, sentences):
    """缓存 PCA 降维坐标"""
    embs = _engine.encode(sentences, batch_size=256)
    if len(embs) > 0:
        coords = PCA(n_components=2).fit_transform(embs)
        return coords
    return np.array([])


def resolve_rag_embedder(choice_label):
    """根据侧边栏选择解析出向量器，返回 (embedder, 错误提示)。"""
    if str(choice_label).startswith("双塔"):
        engine = get_loaded_engine()
        if engine is None:
            return None, "当前没有已训练的双塔模型，请先在侧边栏【Embedding 训练参数】中训练，或切换为内置哈希向量器。"
        return DualEncoderEmbedder(engine), ""
    return HashingEmbedder(), ""


def build_generator(generator_label, base_url, api_key, model, temperature):
    """根据侧边栏配置构造生成器（OpenAI 配置错误会在生成时抛 GeneratorError 并由管线回退）。"""
    if str(generator_label).startswith("OpenAI"):
        return OpenAICompatibleGenerator(
            base_url=base_url,
            api_key=api_key,
            model=model,
            temperature=temperature,
        )
    return ExtractiveGenerator()


def contexts_to_rows(contexts, cited_indices=None):
    """把召回结果整理成表格行（白盒展示：排名、分数、两路分数、重排分、来源、预览）。

    Args:
        contexts: 召回结果列表。
        cited_indices: 回答实际引用的证据编号（1-based）；为 None 时"被回答引用"列显示 "-"。
    """
    cited_set = {int(index) for index in cited_indices} if cited_indices is not None else None
    rows = []
    for number, item in enumerate(contexts, start=1):
        if cited_set is None:
            cited_flag = "-"
        else:
            cited_flag = "是" if number in cited_set else "否"
        rows.append(
            {
                "排名": item.rank,
                "分数": round(float(item.score), 4),
                "向量分": f"{float(item.vector_score):.4f}" if item.vector_score is not None else "-",
                "BM25分": f"{float(item.bm25_score):.4f}" if item.bm25_score is not None else "-",
                "重排分": f"{float(item.rerank_score):.4f}" if item.rerank_score is not None else "-",
                "来源": item.chunk.source,
                "章节": item.chunk.section or "-",
                "被回答引用": cited_flag,
                "片段预览": item.chunk.text.replace("\n", " ")[:100],
            }
        )
    return rows


def build_full_index(documents, embedder, chunk_size, chunk_overlap):
    """全量构建知识库索引并落盘，返回 (pipeline, stats, saved_dir)。"""
    pipeline = RAGPipeline(embedder, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    stats = pipeline.build_index(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    saved_dir = pipeline.save(RAG_INDEX_DIR)
    return pipeline, stats, saved_dir


def markdown_table(rows):
    """把 list[dict] 渲染成 Markdown 表格文本（无数据时返回占位说明）。"""
    if not rows:
        return "（无数据）\n"
    headers = list(rows[0].keys())
    lines = [
        "| " + " | ".join(str(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        cells = [
            str(row.get(header, "")).replace("|", "/").replace("\n", " ").strip()
            for header in headers
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def build_eval_markdown(
    pipeline,
    eval_items,
    mode_reports,
    strategy_reports,
    answer_report,
    top_k,
    rerank,
    rewrite_query,
):
    """把三类评测结果拼成一份 Markdown 报告文本（用于"导出评测报告"）。"""
    stats = pipeline.stats if pipeline is not None else None
    lines = ["# RAG 评测报告", ""]
    lines.append(f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- 评测集题目数：{len(eval_items)}")
    lines.append(f"- Top-K：{top_k}")
    lines.append(f"- 重排策略：{rerank}")
    lines.append(f"- 查询改写：{'开启' if rewrite_query else '关闭'}")
    if stats is not None:
        lines.append(
            f"- 索引统计：{stats.num_docs} 篇文档 / {stats.num_chunks} 个片段 / "
            f"向量器 {stats.embedder_name}(dim={stats.embed_dim}) / 分块 {stats.chunk_size}，重叠 {stats.chunk_overlap}"
        )
    lines.append("")

    lines.append("## 1. 三种基础检索模式")
    lines.append("")
    summary_rows = []
    for mode_name, report in mode_reports.items():
        summary_rows.append(
            {
                "检索模式": mode_name,
                f"Hit@{report.top_k}": round(report.hit_rate, 4),
                "MRR": round(report.mrr, 4),
                f"nDCG@{report.top_k}": round(report.ndcg, 4),
                "平均耗时(ms)": round(report.avg_latency_ms, 2),
                "题目数": report.num_questions,
            }
        )
    lines.append(markdown_table(summary_rows))
    for mode_name, report in mode_reports.items():
        lines.append(f"### {mode_name} 逐题明细")
        lines.append("")
        lines.append(markdown_table(report.to_rows()))
    lines.append("")

    lines.append("## 2. 增强策略对比")
    lines.append("")
    strategy_rows = []
    for strategy_name, report in strategy_reports.items():
        strategy_rows.append(
            {
                "策略": strategy_name,
                f"Hit@{report.top_k}": round(report.hit_rate, 4),
                "MRR": round(report.mrr, 4),
                f"nDCG@{report.top_k}": round(report.ndcg, 4),
                "平均耗时(ms)": round(report.avg_latency_ms, 2),
                "题目数": report.num_questions,
            }
        )
    lines.append(markdown_table(strategy_rows))
    for strategy_name, report in strategy_reports.items():
        lines.append(f"### {strategy_name} 逐题明细")
        lines.append("")
        lines.append(markdown_table(report.to_rows()))
    lines.append("")

    lines.append("## 3. 回答级评测")
    lines.append("")
    lines.append(
        f"- 关键词命中率：{answer_report.keyword_hit_rate:.4f}\n"
        f"- 引用有效率：{answer_report.citation_valid_rate:.4f}\n"
        f"- 检索命中率：{answer_report.retrieval_hit_rate:.4f}\n"
        f"- 平均耗时(ms)：{answer_report.avg_latency_ms:.2f}\n"
    )
    lines.append(markdown_table(answer_report.to_rows()))
    return "\n".join(lines)


# ============================================================================
# 训练处理（必须在 lab_t1 定义之后执行）
# ============================================================================
if start_train:
    st.session_state.loss_history = []
    st.session_state.acc_history = []
    st.session_state.train_version += 1  # 训练版本加一，让旧图表缓存失效

    with lab_t1:
        st.subheader("模型训练与收敛状态")
        progress_bar = st.progress(0)
        status_text = st.empty()

        engine = DualEncoderEngine(selected_model_type, embed_dim=embed_dim)

        if is_pretrained:
            st.info("正在加载 RoBERTa-wwm-ext 预训练权重 (首次运行会自动下载约400MB)...")

        with st.spinner("正在加载与预处理数据集 (全量集首次 Tokenize 可能需要2-3分钟，建立缓存后将极速加载)..."):
            if is_pretrained:
                from data import get_pretrained_dataloader

                mock_dl = get_pretrained_dataloader(selected_dataset_path, engine.tokenizer, batch_size=batch_size)
            else:
                from data import get_dataloader

                mock_dl, mock_tk = get_dataloader(
                    selected_dataset_path, batch_size=batch_size, tokenizer_type=engine.tok_type
                )
        total_batches = len(mock_dl)
        total_steps = epochs * total_batches

        def train_callback(epoch, batch_idx, loss, batch_acc):
            st.session_state.loss_history.append(loss)
            st.session_state.acc_history.append(batch_acc)
            current_step = epoch * total_batches + batch_idx + 1
            progress_bar.progress(current_step / total_steps)
            if batch_idx == total_batches - 1:
                status_text.text(f"Epoch {epoch+1}/{epochs} 完成 | 平均Loss: {loss:.4f} | 末尾Acc: {batch_acc:.4f}")

        with st.spinner(f"模型 ({model_arch}) 正在学习语义分布中..."):
            engine.train(selected_dataset_path, epochs=epochs, batch_size=batch_size, lr=lr, callback=train_callback)
            st.session_state.model_state = engine.model.state_dict()
            st.session_state.tokenizer = engine.tokenizer
            st.session_state.model_type = selected_model_type

        st.success(f"训练完成（{model_arch}）！可在下方查看曲线，也可到其他 Tab 查看效果。")

# ============================================================================
# Tab 4：Embedding 模型实验室（原 Tab1 / Tab2 / Tab3）
# ============================================================================
with lab_t1:
    if not start_train:
        st.subheader("模型训练与收敛状态")
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.write("[Loss (均方误差) 曲线]")
        if st.session_state.loss_history:
            st.line_chart(st.session_state.loss_history)
        else:
            st.info("等待数据。")
    with col_c2:
        st.write("[Accuracy (批次准确率) 曲线]")
        if st.session_state.acc_history:
            st.line_chart(st.session_state.acc_history)
        else:
            st.info("等待数据。")

    if start_train:
        st.caption("以上曲线为本次训练实时写入的结果。")
    elif st.session_state.loss_history:
        st.success("这是当前存留的模型训练走势。")
    else:
        st.info("请先在侧边栏的【Embedding 训练参数】中点击【开始训练】。")

    st.divider()
    st.subheader("[全局预测分布透视图] (相似度分布直方图)")
    if st.session_state.model_state:
        engine = get_loaded_engine()

        with st.spinner("计算全局相似度分布 (已利用 GPU 批处理提速 & 数据缓存)..."):
            pos_sims, neg_sims = compute_similarity_distribution(
                st.session_state.train_version, engine, selected_dataset_path
            )

            fig, ax = plt.subplots(figsize=(8, 3))
            ax.hist(pos_sims, bins=np.linspace(-1, 1, 21), alpha=0.6, label="Similar (Label=1)", color="green")
            ax.hist(neg_sims, bins=np.linspace(-1, 1, 21), alpha=0.6, label="Dissimilar (Label=0)", color="red")
            ax.set_title("Cosine Similarity Distribution Analysis")
            ax.set_xlabel("Cosine Similarity Score")
            ax.set_ylabel("Frequency")
            ax.legend(loc="upper right")
            st.pyplot(fig)
            st.markdown(
                "**怎么看这张图？** 绿色直方图越靠右 (趋近 1)，红色直方图越靠左 (趋近 -1)，重叠部分越少，"
                "说明模型“区分句子相似与否的能力”越强（两极分化越好）！"
            )
    else:
        st.info("尚未完成训练，无法查看分布直方图。")

with lab_t2:
    st.subheader("二维句子空间分布 (PCA降维)")
    st.markdown("将高维的句子向量压缩至2D平面，距离相近的点代表模型认为它们语义相似。")
    if st.session_state.model_state:
        engine = get_loaded_engine()
        df = pd.read_csv(selected_dataset_path)
        sentences = list(set(df["sentence1"].tolist()[:30] + df["sentence2"].tolist()[:30]))

        with st.spinner("抽取高维特征并计算 PCA..."):
            coords = get_pca_data(st.session_state.train_version, engine, sentences)
            chart_df = pd.DataFrame({"X": coords[:, 0], "Y": coords[:, 1], "Text": sentences})

            c1, c2 = st.columns([2, 1])
            with c1:
                st.scatter_chart(chart_df, x="X", y="Y")
            with c2:
                st.dataframe(chart_df[["X", "Y", "Text"]], use_container_width=True)
                st.caption("左侧图表为点位分布，对照此表可查找具体句子所在坐标。")
    else:
        st.info("请先在侧边栏的【Embedding 训练参数】中点击【开始训练】。")

with lab_t3:
    st.subheader("输入两句话，预测相似度指数")
    engine = get_loaded_engine()

    col1, col2 = st.columns(2)
    s1 = col1.text_input("第一句话", "苹果手机怎么截图", key="lab_sentence_1")
    s2 = col2.text_input("第二句话", "iPhone屏显怎么截", key="lab_sentence_2")

    if st.button("计算相似度", type="primary", key="lab_predict_btn"):
        if engine:
            sims = engine.predict_similarity([s1], [s2])
            similarity_score = sims[0]

            st.metric(label="Cosine Similarity (余弦相似度)", value=f"{similarity_score:.4f}")
            if similarity_score > 0.5:
                st.success("判断：它们大概率是 **相似** 的！")
            else:
                st.warning("判断：它们可能 **不相似**。")
        else:
            st.error("出错： 模型未初始化，请先训练！")

# ============================================================================
# Tab 5：向量检索实验 (LCQMC) —— 保留原有 FAISS IVF 对比实验
# ============================================================================
with tab_lcqmc:
    st.subheader("构建本地微型向量库与加速检索体验")
    st.markdown(
        "将全量数据集的句子映射成特征向量存入“向量库”，体验通过一句话瞬间找回最相似的 Top-K 条语料。"
        "通过对比普通「PyTorch 暴力矩阵算分」与大厂使用的「FAISS 近似检索引擎」，直观感受性能差异。"
    )

    col_v1, col_v2 = st.columns([1, 2])
    with col_v1:
        st.info("提示：必须先训练或加载模型，才能将其能力用于构建向量库。")
        build_db_btn = st.button(
            "根据当前语料库构建全量向量索引",
            type="primary",
            use_container_width=True,
            key="lcqmc_build_db_btn",
        )

    if build_db_btn:
        if not st.session_state.model_state:
            st.error("出错： 当前无可用模型！请先在侧拉栏点击【开始训练】。")
        else:
            engine = get_loaded_engine()
            df = pd.read_csv(selected_dataset_path)

            dataset_basename = os.path.basename(selected_dataset_path).replace(".csv", "")
            npy_path = f"output/doc_cache_{selected_model_type}_{dataset_basename}_embed{embed_dim}.npy"
            pkl_path = f"output/doc_meta_{selected_model_type}_{dataset_basename}_embed{embed_dim}.pkl"

            if os.path.exists(npy_path) and os.path.exists(pkl_path):
                with st.spinner("正在检测本地缓存..."):
                    time.sleep(0.5)  # 稍微展示一下UI提示，让体验更自然

                    np_embeddings = np.load(npy_path)
                    with open(pkl_path, "rb") as f:
                        meta_data = pickle.load(f)

                    sentences = meta_data["sentences"]
                    labels = meta_data["labels"]

                    # 取出原始嵌入重新规范化与转Device
                    norms = np.linalg.norm(np_embeddings, axis=1, keepdims=True)
                    np_embeddings = np_embeddings / np.clip(norms, 1e-9, None)
                    full_tensor = torch.tensor(np_embeddings).to(engine.device)

                    np_embeddings_f32 = np_embeddings.astype("float32")

                    #  FAISS 百万级进阶：从暴力穷举 (Flat) 升级至 倒排索引 (IVF)
                    # 1. 建立基础量化器 (依然使用内积 IP 衡量余弦距离)
                    quantizer = faiss.IndexFlatIP(embed_dim)
                    # 2. 动态决定聚类中心桶的数量 (nlist)
                    # 经验法则: nlist = 4 * sqrt(N)
                    nlist = max(50, int(4 * np.sqrt(len(np_embeddings_f32))))
                    faiss_index = faiss.IndexIVFFlat(quantizer, embed_dim, nlist, faiss.METRIC_INNER_PRODUCT)

                    # 3. 必须先使用数据训练聚类中心，然后再把数据添加进去
                    faiss_index.train(np_embeddings_f32)
                    faiss_index.add(np_embeddings_f32)

                    # 查询时搜索的桶数量 (nprobe), nprobe 越大越准, 但也越慢, 默认是 1
                    faiss_index.nprobe = min(nlist, max(5, int(nlist * 0.1)))

                st.session_state.vector_db = {
                    "tensor": full_tensor,
                    "faiss": faiss_index,
                    "texts": sentences,
                    "labels": labels,
                }
                st.success(
                    f"已从本地缓存极速恢复！一共有 {len(sentences)} 根不重复向量。 "
                    f"[已开启倒排索引聚类加速(nlist={faiss_index.nlist}, nprobe={faiss_index.nprobe})]"
                )
            else:
                with st.spinner("1/3 正在提取唯一句子字典 (过滤重复语句)..."):
                    # 为了防止两两配对数据里大量重复句子占用显存，首先去重
                    s1_unique = df[["sentence1", "label"]].rename(columns={"sentence1": "text"})
                    s2_unique = df[["sentence2", "label"]].rename(columns={"sentence2": "text"})
                    # 由于相同的句子如果在原表中遇到过正样本又遇到负样本，保留第一次出现的，仅作为检索结果参考
                    unique_df = (
                        pd.concat([s1_unique, s2_unique])
                        .drop_duplicates(subset=["text"], keep="first")
                        .reset_index(drop=True)
                    )
                    sentences = unique_df["text"].tolist()
                    labels = unique_df["label"].tolist()

                with st.spinner(f"2/3 正在使用 GPU 将 {len(sentences)} 条语句编码为高维特征 (可能耗时数十秒)..."):
                    np_embeddings = engine.encode(sentences, batch_size=256)

                    #  新增本地向量缓存落地逻辑
                    os.makedirs("output", exist_ok=True)
                    np.save(npy_path, np_embeddings)
                    with open(pkl_path, "wb") as f:
                        pickle.dump({"sentences": sentences, "labels": labels}, f)

                    norms = np.linalg.norm(np_embeddings, axis=1, keepdims=True)
                    np_embeddings = np_embeddings / np.clip(norms, 1e-9, None)
                    full_tensor = torch.tensor(np_embeddings).to(engine.device)

                with st.spinner("3/3 正在训练并构建 FAISS 倒排索引 (IVFFlat)..."):
                    np_embeddings_f32 = np_embeddings.astype("float32")

                    #  FAISS 百万级进阶：从暴力穷举 (Flat) 升级至 倒排索引 (IVF)
                    quantizer = faiss.IndexFlatIP(embed_dim)
                    nlist = max(50, int(4 * np.sqrt(len(np_embeddings_f32))))
                    faiss_index = faiss.IndexIVFFlat(quantizer, embed_dim, nlist, faiss.METRIC_INNER_PRODUCT)

                    faiss_index.train(np_embeddings_f32)
                    faiss_index.add(np_embeddings_f32)
                    faiss_index.nprobe = min(nlist, max(5, int(nlist * 0.1)))

                st.session_state.vector_db = {
                    "tensor": full_tensor,
                    "faiss": faiss_index,
                    "texts": sentences,
                    "labels": labels,
                }
                st.success(
                    f"成功构建并缓存了向量库！一共编入 {len(sentences)} 根不重复向量。"
                    f"[已开启倒排索引聚类加速(nlist={faiss_index.nlist}, nprobe={faiss_index.nprobe})]"
                )

    if st.session_state.vector_db:
        st.divider()
        st.markdown("### 开始语义检索寻找相似语句")

        c_q1, c_q2 = st.columns([3, 1])
        with c_q1:
            lcqmc_query = st.text_input(
                "请输入想要寻找相似句子的检索语句 (Query):", "北京天气咋样", key="lcqmc_query_input"
            )
        with c_q2:
            lcqmc_top_k = st.slider(
                "想要召回的数量 (Top-K):", min_value=1, max_value=50, value=10, key="lcqmc_top_k_slider"
            )

        if st.button("开始双轨平行检索", use_container_width=True, key="lcqmc_search_btn"):
            engine = get_loaded_engine()

            # 1. 编码用户的查询语句
            q_emb_np = engine.encode([lcqmc_query])
            norms = np.linalg.norm(q_emb_np, axis=1, keepdims=True)
            q_emb_np = q_emb_np / np.clip(norms, 1e-9, None)

            q_emb_tensor = torch.tensor(q_emb_np).to(engine.device)

            db = st.session_state.vector_db

            # 轨 1: PyTorch 纯矩阵暴力点乘算分
            pt_start = time.time()
            all_scores = torch.matmul(q_emb_tensor, db["tensor"].t())
            top_scores, top_indices = torch.topk(all_scores, k=lcqmc_top_k, dim=1)
            pt_end = time.time()
            pt_time_ms = (pt_end - pt_start) * 1000

            # 轨 2: FAISS 高速相似度查表算分
            np_q = q_emb_np.astype("float32")
            faiss_start = time.time()
            f_scores, f_indices = db["faiss"].search(np_q, lcqmc_top_k)
            faiss_end = time.time()
            faiss_time_ms = (faiss_end - faiss_start) * 1000
            st.markdown(f"**检索性能对比:** `PyTorch:` **{pt_time_ms:.2f} 毫秒** vs `FAISS:` **{faiss_time_ms:.2f} 毫秒**")

            # 组装召回结果为直观表格
            results = []

            idx_list = f_indices[0]
            score_list = f_scores[0]

            for r_i, (idx, score) in enumerate(zip(idx_list, score_list)):
                results.append(
                    {
                        "排名 (Rank)": r_i + 1,
                        "召回的句子 (Sentence)": db["texts"][idx],
                        "余弦相似度": f"{score:.4f}",
                        "原始语境判定(Label)": "由于环境关联 (1)" if db["labels"][idx] == 1 else "环境无关 (0)",
                    }
                )

            st.dataframe(pd.DataFrame(results), use_container_width=True)

# ============================================================================
# Tab 1：RAG 智能问答
# ============================================================================
with tab_rag:
    st.subheader("RAG 智能问答")
    st.markdown(
        "流程：问题 -> 检索知识库 Top-K 片段 -> 组装带编号的 Prompt -> 生成带引用的回答。"
        "离线抽取式无需任何 API；切换到 OpenAI 兼容接口即可接入真实大模型。"
    )
    if st.session_state.rag_index_message:
        st.caption(st.session_state.rag_index_message)

    if st.session_state.rag_pipeline is None or not st.session_state.rag_pipeline.is_ready:
        st.info("当前还没有可用的知识库索引。点击下面的按钮，用项目内置文档 (docs/ 与 data/rag_docs/) 一键构建。")
        if st.button("一键构建内置知识库 (docs + data/rag_docs)", type="primary", key="rag_build_builtin_btn"):
            embedder, embedder_error = resolve_rag_embedder(embedder_label)
            if embedder is None:
                st.error(embedder_error)
            else:
                try:
                    built_documents = load_documents_from_dir(["docs", "data/rag_docs"])
                    new_pipeline, new_stats, saved_dir = build_full_index(built_documents, embedder, 400, 80)
                    st.session_state.rag_pipeline = new_pipeline
                    st.session_state.rag_index_message = f"内置知识库索引已保存到 {saved_dir}"
                    st.success(
                        f"内置知识库构建完成：{new_stats.num_docs} 篇文档 / {new_stats.num_chunks} 个片段 / "
                        f"向量器 {new_stats.embedder_name}（分块 {new_stats.chunk_size}，重叠 {new_stats.chunk_overlap}）"
                    )
                except (RAGError, ValueError, OSError) as exc:
                    st.error(f"构建知识库失败：{exc}")

    rag_pipeline = st.session_state.rag_pipeline
    if rag_pipeline is not None and rag_pipeline.is_ready:
        stats = rag_pipeline.stats
        if stats is not None:
            col_s1, col_s2, col_s3, col_s4 = st.columns(4)
            col_s1.metric("文档数", stats.num_docs)
            col_s2.metric("片段数", stats.num_chunks)
            col_s3.metric("向量器", stats.embedder_name)
            col_s4.metric("分块 / 重叠", f"{stats.chunk_size} / {stats.chunk_overlap}")

        selected_embedder, selected_embedder_error = resolve_rag_embedder(embedder_label)
        index_embedder_name = rag_pipeline.embedder.name
        if selected_embedder is None:
            st.warning(selected_embedder_error)
        elif selected_embedder.name != index_embedder_name:
            st.warning(
                f"侧边栏选择的向量器（{selected_embedder.name}）与当前索引使用的向量器（{index_embedder_name}）不一致；"
                "检索仍使用索引自身的向量器。如需切换，请到【2. 知识库管理】重建索引。"
            )

        question = st.text_input(
            "请输入问题",
            value="RAG 中的混合检索和 RRF 是怎么工作的？",
            key="rag_question_input",
        )
        if st.button("开始检索并回答", type="primary", key="rag_answer_btn"):
            if not question.strip():
                st.error("请输入问题后再检索。")
            else:
                generator = build_generator(generator_label, llm_base_url, llm_api_key, llm_model, llm_temperature)
                with st.spinner("正在检索知识库并生成回答..."):
                    result = rag_pipeline.answer(
                        question.strip(),
                        top_k=rag_top_k,
                        mode=rag_mode,
                        generator=generator,
                        rerank=rag_rerank,
                        mmr_lambda=rag_mmr_lambda,
                        rewrite_query=rag_rewrite_query,
                        history=st.session_state.rag_history,
                    )

                st.markdown("### 回答")
                st.markdown(result.answer)
                st.caption(
                    f"生成器: {result.generator_name} | 检索模式: {result.mode} | 重排: {result.rerank} | "
                    f"查询改写: {'开启' if result.query_plan is not None else '关闭'} | "
                    f"耗时: {result.elapsed_ms:.1f} ms | 是否回退: {'是' if result.used_fallback else '否'}"
                )
                if result.used_fallback:
                    st.warning(result.warning)

                citation_report = result.citation_report
                if citation_report is not None:
                    if citation_report.invalid_indices:
                        invalid_text = "、".join(f"[{index}]" for index in citation_report.invalid_indices)
                        st.warning(
                            f"引用校验: 回答引用了不存在的证据编号 {invalid_text}"
                            f"（本次仅召回 {len(result.contexts)} 条证据），请谨慎采信。"
                        )
                    elif not citation_report.has_citations:
                        st.info("引用校验: 回答未标注 [编号] 引用，无法逐条溯源。")
                    else:
                        st.caption(
                            f"引用校验: 有效引用 {' '.join(citation_report.markers)}，"
                            f"覆盖 {len(citation_report.cited_indices)}/{len(result.contexts)} 条召回证据，无无效引用。"
                        )

                with st.expander("查看提示词 (Prompt)"):
                    st.markdown("**System Prompt**")
                    st.code(result.prompt_system, language="text")
                    st.markdown("**User Prompt**")
                    st.code(result.prompt_user, language="text")

                with st.expander("查看查询改写 (Query Rewrite)"):
                    plan = result.query_plan
                    if plan is None:
                        st.info("未启用查询改写：本次检索直接使用原始问题。")
                    else:
                        st.markdown(f"**原始问题**：{plan.original}")
                        st.markdown(f"**改写后查询**：{plan.rewritten}")
                        if plan.used_history:
                            st.markdown(f"**是否使用历史**：是（补全所用历史问题：{plan.history_question}）")
                        else:
                            st.markdown("**是否使用历史**：否")
                        st.markdown(f"**多查询列表（共 {len(plan.expanded_queries)} 条，用于 RRF 融合）**")
                        for query_index, expanded in enumerate(plan.expanded_queries, start=1):
                            st.markdown(f"{query_index}. {expanded}")
                        st.markdown(f"**关键词**：{'、'.join(plan.keywords) if plan.keywords else '-'}")
                        st.markdown(f"**命中的别名扩展**：{'、'.join(plan.expansions) if plan.expansions else '-'}")

                cited_indices = citation_report.cited_indices if citation_report is not None else None
                with st.expander("查看召回证据 (Top-K)"):
                    rows = contexts_to_rows(result.contexts, cited_indices)
                    if rows:
                        st.dataframe(pd.DataFrame(rows), use_container_width=True)
                    else:
                        st.info("没有召回任何片段。")
                    for number, item in enumerate(result.contexts, start=1):
                        st.markdown(
                            f"**[{number}] {item.chunk.title}（{item.chunk.source}，第 {item.chunk.position} 块）**"
                        )
                        st.write(item.chunk.text)

                history_entry = {
                    "question": question.strip(),
                    "answer": result.answer,
                    "generator_name": result.generator_name,
                    "mode": result.mode,
                    "rerank": result.rerank,
                    "rewritten": result.query_plan.rewritten if result.query_plan is not None else "",
                    "cited_indices": list(cited_indices) if cited_indices else [],
                    "elapsed_ms": result.elapsed_ms,
                }
                st.session_state.rag_history = (st.session_state.rag_history + [history_entry])[-10:]

        if st.session_state.rag_history:
            col_hist1, col_hist2 = st.columns([1, 3])
            with col_hist1:
                if st.button("清空对话历史", key="rag_clear_history_btn", use_container_width=True):
                    st.session_state.rag_history = []
                    st.info("已清空对话历史。")
            with col_hist2:
                st.caption(f"当前历史 {len(st.session_state.rag_history)} 条（最多保留最近 10 条）。")

        if st.session_state.rag_history:
            with st.expander("历史问答 (最近 10 条)"):
                for entry in reversed(st.session_state.rag_history):
                    st.markdown(f"**问：{entry['question']}**")
                    st.write(entry["answer"])
                    cited_text = "".join(f"[{index}]" for index in entry.get("cited_indices", []) or [])
                    st.caption(
                        f"生成器: {entry['generator_name']} | 模式: {entry['mode']} | "
                        f"重排: {entry.get('rerank', 'none')} | 改写后: {entry.get('rewritten') or '-'} | "
                        f"引用: {cited_text or '-'} | 耗时: {entry['elapsed_ms']:.1f} ms"
                    )
                    st.divider()

# ============================================================================
# Tab 2：知识库管理
# ============================================================================
with tab_kb:
    st.subheader("知识库管理")
    st.markdown("选择数据源与分块参数，构建（或重建）知识库索引。索引会保存到 `output/rag_index/`，下次启动自动加载。")

    col_src1, col_src2 = st.columns(2)
    with col_src1:
        kb_use_docs = st.checkbox("项目教学文档 (docs/*.md)", value=True, key="kb_use_docs")
    with col_src2:
        kb_use_rag_docs = st.checkbox("内置 RAG 知识文档 (data/rag_docs/*.md)", value=True, key="kb_use_rag_docs")

    kb_uploaded_files = st.file_uploader(
        "上传自定义文档 (.md / .txt)",
        type=["md", "txt"],
        accept_multiple_files=True,
        key="kb_uploader",
    )

    col_custom1, col_custom2 = st.columns([1, 3])
    with col_custom1:
        kb_custom_title = st.text_input("自定义文本标题", value="", key="kb_custom_title")
    with col_custom2:
        kb_custom_text = st.text_area("粘贴自定义文本内容", value="", height=120, key="kb_custom_text")

    col_chunk1, col_chunk2 = st.columns(2)
    with col_chunk1:
        kb_chunk_size = st.slider("分块大小 chunk_size", min_value=100, max_value=1000, value=400, step=50, key="kb_chunk_size")
    with col_chunk2:
        kb_chunk_overlap = st.slider("分块重叠 chunk_overlap", min_value=0, max_value=200, value=80, step=10, key="kb_chunk_overlap")
    chunk_params_valid = kb_chunk_overlap < kb_chunk_size
    if not chunk_params_valid:
        st.error("分块重叠 (chunk_overlap) 必须小于分块大小 (chunk_size)，请调整参数。")

    kb_update_mode = st.radio(
        "索引更新方式",
        ["全量重建索引", "增量添加 / 更新来源 (仅编码新增或变化的来源)"],
        index=0,
        key="kb_update_mode",
    )

    if st.button("构建 / 重建知识库索引", type="primary", key="kb_build_btn"):
        if not chunk_params_valid:
            st.error("分块参数不合法，请先调整 chunk_size / chunk_overlap。")
        else:
            try:
                kb_documents = []
                if kb_use_docs:
                    kb_documents.extend(load_documents_from_dir("docs"))
                if kb_use_rag_docs:
                    kb_documents.extend(load_documents_from_dir("data/rag_docs"))
                if kb_uploaded_files:
                    kb_documents.extend(
                        load_documents_from_bytes([(item.name, item.getvalue()) for item in kb_uploaded_files])
                    )
                if kb_custom_text.strip():
                    kb_documents.append(
                        make_document_from_text(kb_custom_title.strip() or "自定义文本", kb_custom_text)
                    )
            except (ValueError, OSError) as exc:
                kb_documents = []
                st.error(f"读取文档失败：{exc}")

            if not kb_documents:
                st.error("没有可用的文档，请至少勾选一个数据源，或上传 / 粘贴文档。")
            else:
                embedder, embedder_error = resolve_rag_embedder(embedder_label)
                if embedder is None:
                    st.error(embedder_error)
                elif kb_update_mode.startswith("增量"):
                    existing_pipeline = st.session_state.rag_pipeline
                    if existing_pipeline is None or not existing_pipeline.is_ready:
                        # 还没有可用索引时，增量等价于全量构建
                        try:
                            kb_pipeline, kb_stats, kb_saved_dir = build_full_index(
                                kb_documents, embedder, kb_chunk_size, kb_chunk_overlap
                            )
                            st.session_state.rag_pipeline = kb_pipeline
                            st.session_state.rag_index_message = f"知识库索引已保存到 {kb_saved_dir}"
                            st.success(
                                f"当前还没有可用索引，已改为全量构建并保存到 `{kb_saved_dir}`："
                                f"{kb_stats.num_docs} 篇文档 / {kb_stats.num_chunks} 个片段 / 向量器 {kb_stats.embedder_name}"
                            )
                        except (RAGError, ValueError) as exc:
                            st.error(f"构建索引失败：{exc}")
                    elif existing_pipeline.embedder.name != embedder.name:
                        st.error(
                            f"当前索引使用的向量器（{existing_pipeline.embedder.name}）与侧边栏选择的向量器"
                            f"（{embedder.name}）不一致，无法增量更新；请改用「全量重建索引」或切换回原向量器。"
                        )
                    else:
                        try:
                            kb_stats = existing_pipeline.add_documents(
                                kb_documents, chunk_size=kb_chunk_size, chunk_overlap=kb_chunk_overlap
                            )
                            kb_saved_dir = existing_pipeline.save(RAG_INDEX_DIR)
                            st.session_state.rag_pipeline = existing_pipeline
                            st.session_state.rag_index_message = f"知识库索引已增量更新并保存到 {kb_saved_dir}"
                            st.success(
                                f"增量更新完成（仅编码新增或变化的来源）并已保存到 `{kb_saved_dir}`："
                                f"{kb_stats.num_docs} 篇文档 / {kb_stats.num_chunks} 个片段 / 向量器 {kb_stats.embedder_name}"
                            )
                        except (RAGError, ValueError) as exc:
                            st.error(
                                f"增量更新失败：{exc}。若分块参数与当前索引不一致，请切换为「全量重建索引」。"
                            )
                else:
                    try:
                        kb_pipeline, kb_stats, kb_saved_dir = build_full_index(
                            kb_documents, embedder, kb_chunk_size, kb_chunk_overlap
                        )
                        st.session_state.rag_pipeline = kb_pipeline
                        st.session_state.rag_index_message = f"知识库索引已保存到 {kb_saved_dir}"
                        st.success(
                            f"索引构建完成并已保存到 `{kb_saved_dir}`：{kb_stats.num_docs} 篇文档 / "
                            f"{kb_stats.num_chunks} 个片段 / 向量器 {kb_stats.embedder_name}"
                        )
                    except (RAGError, ValueError) as exc:
                        st.error(f"构建索引失败：{exc}")

    st.divider()
    st.markdown("### 当前索引状态")
    current_pipeline = st.session_state.rag_pipeline
    if current_pipeline is not None and current_pipeline.is_ready and current_pipeline.stats is not None:
        kb_stats_view = current_pipeline.stats
        col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
        col_m1.metric("文档数", kb_stats_view.num_docs)
        col_m2.metric("片段数", kb_stats_view.num_chunks)
        col_m3.metric("向量维度", kb_stats_view.embed_dim)
        col_m4.metric("分块大小", kb_stats_view.chunk_size)
        col_m5.metric("分块重叠", kb_stats_view.chunk_overlap)
        st.caption(
            f"向量器: {kb_stats_view.embedder_name} | 索引目录: {RAG_INDEX_DIR} | 来源数: {len(kb_stats_view.sources)}"
        )

        st.markdown("### 来源管理")
        source_rows = current_pipeline.list_sources()
        if source_rows:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "来源": row["source"],
                            "标题": row["title"],
                            "片段数": row["num_chunks"],
                            "字符数": row["num_chars"],
                        }
                        for row in source_rows
                    ]
                ),
                use_container_width=True,
            )
            source_options = [row["source"] for row in source_rows]
            kb_remove_source = st.selectbox(
                "选择要删除的来源",
                source_options,
                index=0,
                key="kb_remove_source_select",
            )
            if st.button("删除所选来源", key="kb_remove_source_btn"):
                try:
                    removed_stats = current_pipeline.remove_source(kb_remove_source)
                except RAGError as exc:
                    st.error(f"删除来源失败：{exc}")
                else:
                    if removed_stats is None:
                        st.session_state.rag_pipeline = None
                        removed_files = []
                        for index_file in ("chunks.json", "embeddings.npy", "meta.json"):
                            file_path = os.path.join(RAG_INDEX_DIR, index_file)
                            if os.path.exists(file_path):
                                os.remove(file_path)
                                removed_files.append(index_file)
                        st.session_state.rag_index_message = "知识库索引已清空（所有来源都已删除）"
                        st.info(
                            f"已删除来源 `{kb_remove_source}`，索引已清空；同时清理了 {RAG_INDEX_DIR} 下的 "
                            f"{len(removed_files)} 个索引文件。请重新构建知识库。"
                        )
                    else:
                        try:
                            saved_dir = current_pipeline.save(RAG_INDEX_DIR)
                        except RAGError as exc:
                            st.error(f"删除成功，但保存索引失败：{exc}")
                        else:
                            st.session_state.rag_index_message = f"已删除来源并更新索引：{saved_dir}"
                            st.success(
                                f"已删除来源 `{kb_remove_source}`：剩余 {removed_stats.num_docs} 篇文档 / "
                                f"{removed_stats.num_chunks} 个片段，索引已保存到 `{saved_dir}`。"
                            )
        else:
            st.info("当前索引没有来源信息。")

        chunk_rows = []
        for chunk in current_pipeline.chunks:
            chunk_rows.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "来源": chunk.source,
                    "章节": chunk.section or "-",
                    "字符数": len(chunk.text),
                    "预览": chunk.text.replace("\n", " ")[:120],
                }
            )
        st.markdown("### 片段预览")
        if chunk_rows:
            st.dataframe(pd.DataFrame(chunk_rows), use_container_width=True)
        else:
            st.info("当前索引没有片段。")
    else:
        st.info("当前没有可用索引。请在上方选择数据源后点击【构建 / 重建知识库索引】。")

# ============================================================================
# Tab 3：检索对比与评测
# ============================================================================
with tab_eval:
    st.subheader("检索模式对比")
    st.markdown("同一个问题，分别用向量检索、BM25 检索、混合检索 (RRF) 各召回一次，直观对比命中与耗时。")
    compare_query = st.text_input(
        "对比查询语句",
        value="BM25 和向量检索如何做混合融合？",
        key="compare_query_input",
    )
    compare_rewrite_cb = st.checkbox("启用查询改写 (多查询 RRF)", value=False, key="compare_rewrite_cb")
    if st.button("运行三路检索对比", key="compare_btn"):
        compare_pipeline = st.session_state.rag_pipeline
        if compare_pipeline is None or not compare_pipeline.is_ready:
            st.error("知识库尚未构建，请先在【1. RAG 智能问答】或【2. 知识库管理】中构建索引。")
        elif not compare_query.strip():
            st.error("请输入查询语句。")
        else:
            timings = {}
            results_by_mode = {}
            for compare_mode in ("vector", "bm25", "hybrid"):
                compare_start = time.perf_counter()
                results_by_mode[compare_mode] = compare_pipeline.search(
                    compare_query.strip(),
                    top_k=rag_top_k,
                    mode=compare_mode,
                    rerank=rag_rerank,
                    mmr_lambda=rag_mmr_lambda,
                    rewrite_query=compare_rewrite_cb,
                )
                timings[compare_mode] = (time.perf_counter() - compare_start) * 1000.0

            st.caption(
                f"重排策略: {rag_rerank} | 查询改写: {'开启' if compare_rewrite_cb else '关闭'} | "
                f"Top-K: {rag_top_k}"
            )
            mode_columns = st.columns(3)
            mode_specs = (
                ("vector", "向量检索 (Dense)"),
                ("bm25", "BM25 关键词检索"),
                ("hybrid", "混合检索 (向量 + BM25 + RRF)"),
            )
            for column, (compare_mode, mode_title) in zip(mode_columns, mode_specs):
                with column:
                    st.markdown(f"**{mode_title}**")
                    st.caption(f"耗时 {timings[compare_mode]:.2f} ms，召回 {len(results_by_mode[compare_mode])} 条")
                    compare_rows = contexts_to_rows(results_by_mode[compare_mode])
                    if compare_rows:
                        st.dataframe(pd.DataFrame(compare_rows), use_container_width=True)
                    else:
                        st.info("无召回结果。")

    st.divider()
    st.subheader("检索质量评测")
    eval_path = "data/rag_eval.json"
    eval_items = []
    try:
        eval_items = load_eval_set(eval_path)
        st.caption(f"评测集：{eval_path}，共 {len(eval_items)} 道题；指标：Hit@K / MRR / nDCG@K。")
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"评测集加载失败：{exc}")

    if st.button("运行评测 (vector / bm25 / hybrid)", key="eval_run_btn"):
        eval_pipeline = st.session_state.rag_pipeline
        if not eval_items:
            st.error("评测集为空或加载失败，无法评测。")
        elif eval_pipeline is None or not eval_pipeline.is_ready:
            st.error("知识库尚未构建，请先构建索引后再运行评测。")
        else:
            with st.spinner("正在对三种检索模式逐题评测..."):
                eval_reports = evaluate_modes(
                    eval_pipeline,
                    eval_items,
                    top_k=rag_top_k,
                    modes=("vector", "bm25", "hybrid"),
                    rerank=rag_rerank,
                    rewrite_query=False,
                )
            summary_rows = []
            for eval_mode, report in eval_reports.items():
                summary_rows.append(
                    {
                        "检索模式": eval_mode,
                        f"Hit@{report.top_k}": round(report.hit_rate, 4),
                        "MRR": round(report.mrr, 4),
                        f"nDCG@{report.top_k}": round(report.ndcg, 4),
                        "平均耗时(ms)": round(report.avg_latency_ms, 2),
                        "题目数": report.num_questions,
                    }
                )
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

            for eval_mode, report in eval_reports.items():
                with st.expander(f"{eval_mode} 逐题明细"):
                    detail_rows = report.to_rows()
                    if detail_rows:
                        st.dataframe(pd.DataFrame(detail_rows), use_container_width=True)
                    else:
                        st.info("没有逐题明细。")

    if st.button("运行增强策略对比", key="eval_enhance_btn"):
        eval_pipeline = st.session_state.rag_pipeline
        if not eval_items:
            st.error("评测集为空或加载失败，无法评测。")
        elif eval_pipeline is None or not eval_pipeline.is_ready:
            st.error("知识库尚未构建，请先构建索引后再运行评测。")
        else:
            with st.spinner("正在对比 4 种增强策略（基线 / 查询改写 / 词面重排 / 两者叠加）..."):
                strategy_reports = evaluate_strategies(eval_pipeline, eval_items, top_k=rag_top_k)
            strategy_rows = []
            for strategy_name, report in strategy_reports.items():
                strategy_rows.append(
                    {
                        "策略": strategy_name,
                        f"Hit@{report.top_k}": round(report.hit_rate, 4),
                        "MRR": round(report.mrr, 4),
                        f"nDCG@{report.top_k}": round(report.ndcg, 4),
                        "平均耗时(ms)": round(report.avg_latency_ms, 2),
                        "题目数": report.num_questions,
                    }
                )
            st.dataframe(pd.DataFrame(strategy_rows), use_container_width=True)
            for strategy_name, report in strategy_reports.items():
                with st.expander(f"{strategy_name} 逐题明细"):
                    detail_rows = report.to_rows()
                    if detail_rows:
                        st.dataframe(pd.DataFrame(detail_rows), use_container_width=True)
                    else:
                        st.info("没有逐题明细。")

    if st.button("运行回答级评测", key="eval_answer_btn"):
        eval_pipeline = st.session_state.rag_pipeline
        if not eval_items:
            st.error("评测集为空或加载失败，无法评测。")
        elif eval_pipeline is None or not eval_pipeline.is_ready:
            st.error("知识库尚未构建，请先构建索引后再运行评测。")
        else:
            with st.spinner("正在逐题生成回答并统计回答级指标..."):
                answer_report = evaluate_answers(
                    eval_pipeline,
                    eval_items,
                    top_k=rag_top_k,
                    mode="hybrid",
                    rerank=rag_rerank,
                    rewrite_query=rag_rewrite_query,
                )
            col_a1, col_a2, col_a3, col_a4 = st.columns(4)
            col_a1.metric("关键词命中率", f"{answer_report.keyword_hit_rate:.4f}")
            col_a2.metric("引用有效率", f"{answer_report.citation_valid_rate:.4f}")
            col_a3.metric("检索命中率", f"{answer_report.retrieval_hit_rate:.4f}")
            col_a4.metric("平均耗时(ms)", f"{answer_report.avg_latency_ms:.1f}")
            st.caption(
                f"回答级评测 | 模式: {answer_report.mode} | Top-K: {answer_report.top_k} | "
                f"重排: {rag_rerank} | 查询改写: {'开启' if rag_rewrite_query else '关闭'} | "
                f"题目数: {answer_report.num_questions}"
            )
            answer_rows = answer_report.to_rows()
            if answer_rows:
                st.dataframe(pd.DataFrame(answer_rows), use_container_width=True)
            else:
                st.info("没有逐题明细。")

    if st.button("导出评测报告 (Markdown)", key="eval_export_btn"):
        eval_pipeline = st.session_state.rag_pipeline
        if not eval_items:
            st.error("评测集为空或加载失败，无法导出评测报告。")
        elif eval_pipeline is None or not eval_pipeline.is_ready:
            st.error("知识库尚未构建，请先构建索引后再导出评测报告。")
        else:
            try:
                with st.spinner("正在运行三类评测并生成 Markdown 报告..."):
                    export_mode_reports = evaluate_modes(
                        eval_pipeline,
                        eval_items,
                        top_k=rag_top_k,
                        modes=("vector", "bm25", "hybrid"),
                        rerank=rag_rerank,
                        rewrite_query=False,
                    )
                    export_strategy_reports = evaluate_strategies(eval_pipeline, eval_items, top_k=rag_top_k)
                    export_answer_report = evaluate_answers(
                        eval_pipeline,
                        eval_items,
                        top_k=rag_top_k,
                        mode="hybrid",
                        rerank=rag_rerank,
                        rewrite_query=rag_rewrite_query,
                    )
                    report_text = build_eval_markdown(
                        eval_pipeline,
                        eval_items,
                        export_mode_reports,
                        export_strategy_reports,
                        export_answer_report,
                        rag_top_k,
                        rag_rerank,
                        rag_rewrite_query,
                    )
                    report_dir = os.path.join("output", "eval_reports")
                    os.makedirs(report_dir, exist_ok=True)
                    report_path = os.path.join(
                        report_dir, f"rag_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
                    )
                    with open(report_path, "w", encoding="utf-8") as report_file:
                        report_file.write(report_text)
            except (RAGError, ValueError, OSError) as exc:
                st.error(f"导出评测报告失败：{exc}")
            else:
                st.success(f"评测报告已保存到 `{report_path}`（含三模式、增强策略与回答级评测）。")
