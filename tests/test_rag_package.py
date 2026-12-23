"""rag 包级别的契约测试：无 torch 依赖与公开 API 导出。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# 设计要求 rag 包对外暴露的公开符号
EXPECTED_PUBLIC_API = [
    "Document",
    "Chunk",
    "split_text",
    "chunk_documents",
    "load_documents_from_dir",
    "load_documents_from_bytes",
    "make_document_from_text",
    "BaseEmbedder",
    "HashingEmbedder",
    "DualEncoderEmbedder",
    "l2_normalize",
    "RetrievedChunk",
    "tokenize",
    "segment_words",
    "BM25Retriever",
    "DenseRetriever",
    "reciprocal_rank_fusion",
    "mmr_select",
    # 迭代二：查询改写 / 词面重排 / 引用校验
    "STOPWORDS",
    "DEFAULT_ALIAS_MAP",
    "QueryPlan",
    "QueryRewriter",
    "extract_keywords",
    "is_follow_up",
    "LexicalRerankWeights",
    "LexicalReranker",
    "CitationReport",
    "parse_citations",
    "check_citations",
    "GeneratedAnswer",
    "GeneratorError",
    "build_prompt",
    "ExtractiveGenerator",
    "OpenAICompatibleGenerator",
    "get_generator",
    "RAGError",
    "RAGIndexError",
    "IndexStats",
    "AnswerResult",
    "RAGPipeline",
    "EvalItem",
    "EvalReport",
    "AnswerEvalReport",
    "load_eval_set",
    "is_relevant",
    "evaluate_retrieval",
    "evaluate_modes",
    "evaluate_strategies",
    "evaluate_answers",
]


def test_import_rag_package_does_not_import_torch():
    """在干净的子进程中导入 rag 包，不应把 torch / streamlit 拉进来。"""
    code = (
        "import sys\n"
        "import rag\n"
        "forbidden = [name for name in ('torch', 'streamlit', 'transformers', 'peft') if name in sys.modules]\n"
        "assert not forbidden, f'rag 包不应依赖这些重量级库: {forbidden}'\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, f"导入 rag 包失败: {result.stderr}"
    assert "ok" in result.stdout


def test_public_api_is_exported():
    """rag 包的 __all__ 与模块属性应包含全部公开符号。"""
    import rag

    missing_from_all = [name for name in EXPECTED_PUBLIC_API if name not in rag.__all__]
    missing_attrs = [name for name in EXPECTED_PUBLIC_API if not hasattr(rag, name)]
    assert not missing_from_all, f"__all__ 缺少符号: {missing_from_all}"
    assert not missing_attrs, f"模块缺少符号: {missing_attrs}"


@pytest.mark.parametrize(
    "module_name",
    ["chunker", "embedders", "retrievers", "generator", "pipeline", "evaluation", "query", "rerank", "citation"],
)
def test_rag_submodules_are_importable(module_name):
    """每个子模块都能单独导入（彼此解耦，便于单测）。"""
    __import__(f"rag.{module_name}")


def test_iteration2_symbols_are_exported():
    """迭代二新增符号应全部出现在 __all__ 中（避免只在子模块里可用）。"""
    import rag

    new_symbols = [
        "QueryRewriter",
        "QueryPlan",
        "extract_keywords",
        "is_follow_up",
        "DEFAULT_ALIAS_MAP",
        "STOPWORDS",
        "LexicalReranker",
        "LexicalRerankWeights",
        "CitationReport",
        "check_citations",
        "parse_citations",
        "segment_words",
        "AnswerEvalReport",
        "evaluate_answers",
        "evaluate_strategies",
    ]
    for name in new_symbols:
        assert name in rag.__all__, f"__all__ 缺少迭代二符号: {name}"
        assert hasattr(rag, name), f"模块缺少迭代二符号: {name}"


def test_alias_map_and_stopwords_are_non_empty():
    """别名表与停用词表应包含实际内容（供查询改写与关键词抽取使用）。"""
    import rag

    assert len(rag.DEFAULT_ALIAS_MAP) >= 20
    assert all(isinstance(aliases, list) and aliases for aliases in rag.DEFAULT_ALIAS_MAP.values())
    assert "的" in rag.STOPWORDS
    assert "the" in rag.STOPWORDS
