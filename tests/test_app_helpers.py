"""app.py 纯函数测试：证据表整理、Markdown 渲染、报告拼装与全量建库。

这些函数被 Tab1 / Tab3 的界面逻辑复用，且与 Streamlit 运行时无关，
因此直接在 bare 模式下导入 app 模块做单测（不写仓库目录，全部使用 tmp_path）。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from rag.chunker import Document
from rag.embedders import HashingEmbedder
from rag.evaluation import EvalItem, evaluate_answers, evaluate_modes, evaluate_strategies
from rag.pipeline import RAGPipeline
from rag.retrievers import RetrievedChunk

REPO_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_DOC = Document(
    doc_id="doc-rag",
    title="RAG 简介",
    source="kb/rag.md",
    text=(
        "# RAG 简介\n\n"
        "RAG 把检索与大模型生成结合起来，先从知识库召回片段，再把片段作为证据交给大模型。\n"
        "这样可以减少大模型的幻觉问题，并让答案可以溯源到具体来源。\n\n"
        "## 混合检索\n\n"
        "混合检索同时使用向量检索与 BM25 关键词检索，再用 RRF 融合两路排名，常用 k 取 60。\n"
    ),
)


@pytest.fixture(scope="module")
def app_module():
    """以 bare 模式导入 app.py（只取纯函数，不触发 Streamlit 运行时）。"""
    spec = importlib.util.spec_from_file_location("app_module_under_test", REPO_ROOT / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tiny_pipeline() -> RAGPipeline:
    """一篇小文档的管线，用于生成真实评测报告。"""
    pipeline = RAGPipeline(HashingEmbedder(dim=128), chunk_size=200, chunk_overlap=50)
    pipeline.build_index([SAMPLE_DOC], chunk_size=200, chunk_overlap=50)
    return pipeline


@pytest.fixture(scope="module")
def tiny_item() -> EvalItem:
    """一道考察 rag.md 的小评测题。"""
    return EvalItem(question="RAG 为什么能减少幻觉？", expected_sources=["rag.md"], expected_keywords=["幻觉"])


# ------------------------------------------------------------------ markdown_table
def test_markdown_table_without_rows_returns_placeholder(app_module):
    """无数据时返回占位说明，不抛异常。"""
    assert app_module.markdown_table([]) == "（无数据）\n"


def test_markdown_table_renders_header_and_rows(app_module):
    """表头 + 分隔行 + 数据行，列顺序与字典键一致。"""
    text = app_module.markdown_table(
        [
            {"问题": "问题一", "是否命中": "命中"},
            {"问题": "问题二", "是否命中": "未命中"},
        ]
    )
    lines = text.strip().split("\n")

    assert lines[0] == "| 问题 | 是否命中 |"
    assert lines[1] == "| --- | --- |"
    assert lines[2] == "| 问题一 | 命中 |"
    assert lines[3] == "| 问题二 | 未命中 |"


def test_markdown_table_escapes_pipes_and_newlines(app_module):
    """单元格里的竖线与换行会被替换，避免破坏 Markdown 表格结构。"""
    text = app_module.markdown_table([{"问题": "a|b", "回答": "第一行\n第二行"}])

    assert "| a/b | 第一行 第二行 |" in text


# ---------------------------------------------------------------- contexts_to_rows
def _sample_chunk():
    """取一个真实片段用于构造 RetrievedChunk。"""
    pipeline = RAGPipeline(HashingEmbedder(dim=64), chunk_size=200, chunk_overlap=50)
    pipeline.build_index([SAMPLE_DOC], chunk_size=200, chunk_overlap=50)
    return pipeline.chunks[0]


def test_contexts_to_rows_marks_rerank_score_and_cited_flag(app_module):
    """证据表行包含重排分与被回答引用列；未重排 / 未引用时展示占位符。"""
    chunk = _sample_chunk()
    contexts = [
        RetrievedChunk(chunk=chunk, score=0.9, rank=1, vector_score=0.9, bm25_score=0.5, retriever="hybrid"),
        RetrievedChunk(
            chunk=chunk,
            score=0.5,
            rank=2,
            vector_score=0.5,
            bm25_score=0.1,
            retriever="hybrid",
            rerank_score=0.4321,
            rerank_detail={"final": 0.4321},
        ),
    ]

    rows = app_module.contexts_to_rows(contexts, cited_indices=[2])

    assert len(rows) == 2
    assert set(rows[0]) == {
        "排名",
        "分数",
        "向量分",
        "BM25分",
        "重排分",
        "来源",
        "章节",
        "被回答引用",
        "片段预览",
    }
    assert rows[0]["重排分"] == "-"
    assert rows[0]["被回答引用"] == "否"
    assert rows[1]["重排分"] == "0.4321"
    assert rows[1]["被回答引用"] == "是"


def test_contexts_to_rows_without_cited_indices_shows_dash(app_module):
    """不传 cited_indices（如三路对比场景）时"被回答引用"列显示占位符。"""
    chunk = _sample_chunk()
    contexts = [RetrievedChunk(chunk=chunk, score=0.9, rank=1, retriever="vector")]

    rows = app_module.contexts_to_rows(contexts)

    assert rows[0]["被回答引用"] == "-"
    assert rows[0]["向量分"] == "-"
    assert rows[0]["BM25分"] == "-"


# ------------------------------------------------------------- build_eval_markdown
def test_build_eval_markdown_contains_three_sections(app_module, tiny_pipeline, tiny_item):
    """导出报告应包含三模式、增强策略、回答级评测三大部分与关键字段。"""
    items = [tiny_item]
    mode_reports = evaluate_modes(tiny_pipeline, items, top_k=3)
    strategy_reports = evaluate_strategies(tiny_pipeline, items, top_k=3)
    answer_report = evaluate_answers(tiny_pipeline, items, top_k=3)

    text = app_module.build_eval_markdown(
        tiny_pipeline, items, mode_reports, strategy_reports, answer_report, 3, "none", False
    )

    assert text.startswith("# RAG 评测报告")
    assert "评测集题目数：1" in text
    assert "Top-K：3" in text
    assert "重排策略：none" in text
    assert "查询改写：关闭" in text
    assert "索引统计：1 篇文档" in text

    assert "## 1. 三种基础检索模式" in text
    assert "| 检索模式 |" in text
    assert "| vector |" in text
    assert "| hybrid |" in text
    assert "### hybrid 逐题明细" in text

    assert "## 2. 增强策略对比" in text
    assert "| 策略 |" in text
    for strategy in ("hybrid", "hybrid+rewrite", "hybrid+lexical", "hybrid+rewrite+lexical"):
        assert strategy in text

    assert "## 3. 回答级评测" in text
    assert "关键词命中率：" in text
    assert "引用有效率：" in text
    assert "检索命中率：" in text
    assert "| 关键词命中 | 引用有效 | 检索命中 |" in text


def test_build_eval_markdown_reflects_rerank_and_rewrite_flags(app_module, tiny_pipeline, tiny_item):
    """报告头部的重排 / 改写开关应与调用参数一致。"""
    items = [tiny_item]
    mode_reports = evaluate_modes(tiny_pipeline, items, top_k=3, rerank="lexical", rewrite_query=True)
    strategy_reports = evaluate_strategies(tiny_pipeline, items, top_k=3)
    answer_report = evaluate_answers(tiny_pipeline, items, top_k=3)

    text = app_module.build_eval_markdown(
        tiny_pipeline, items, mode_reports, strategy_reports, answer_report, 3, "lexical", True
    )

    assert "重排策略：lexical" in text
    assert "查询改写：开启" in text


# ---------------------------------------------------------------- build_full_index
def test_build_full_index_writes_index_files(app_module, tmp_path, monkeypatch):
    """build_full_index 会建库、落盘三个索引文件并返回 (pipeline, stats, 目录)。"""
    index_dir = tmp_path / "rag_index"
    monkeypatch.setattr(app_module, "RAG_INDEX_DIR", str(index_dir))

    pipeline, stats, saved_dir = app_module.build_full_index(
        [SAMPLE_DOC], HashingEmbedder(dim=128), 200, 50
    )

    assert saved_dir == str(index_dir)
    assert pipeline.is_ready is True
    assert stats.num_docs == 1
    assert stats.num_chunks == len(pipeline.chunks)
    assert stats.chunk_size == 200 and stats.chunk_overlap == 50
    for name in ("chunks.json", "embeddings.npy", "meta.json"):
        assert (index_dir / name).exists(), f"缺少索引文件: {name}"

    loaded = RAGPipeline.load(index_dir)
    assert loaded.stats.num_chunks == stats.num_chunks
    assert loaded.search("混合检索 RRF", top_k=3, mode="hybrid")
