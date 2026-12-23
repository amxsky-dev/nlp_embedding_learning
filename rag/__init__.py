"""RAG 智能检索核心包。

本包提供与界面完全解耦的纯 Python 实现，覆盖 RAG 全链路：
文档分块 -> 向量化 -> 查询改写 -> 向量/BM25 检索 -> 混合融合(RRF) -> 重排(Lexical / MMR)
-> 生成 -> 引用校验 -> 评测（检索级 + 回答级）。

设计原则（见 .agents/rules/nlp-embedding.md）：
1. KISS：不引入额外第三方依赖，BM25、生成器、查询改写均用标准库实现。
2. 白盒化：每个环节的中间结果（分数、排名、改写计划、引用报告、Prompt）都可被打印与展示。
3. 无 torch 强依赖：`DualEncoderEmbedder` 采用 duck typing 适配引擎，导入本包不需要 torch。
"""

from .chunker import (
    Chunk,
    Document,
    chunk_documents,
    load_documents_from_bytes,
    load_documents_from_dir,
    make_document_from_text,
    split_text,
)
from .embedders import BaseEmbedder, DualEncoderEmbedder, HashingEmbedder, l2_normalize
from .retrievers import (
    BM25Retriever,
    DenseRetriever,
    RetrievedChunk,
    mmr_select,
    reciprocal_rank_fusion,
    segment_words,
    tokenize,
)
from .query import (
    DEFAULT_ALIAS_MAP,
    STOPWORDS,
    QueryPlan,
    QueryRewriter,
    extract_keywords,
    is_follow_up,
)
from .rerank import LexicalReranker, LexicalRerankWeights
from .citation import CitationReport, check_citations, parse_citations
from .generator import (
    ExtractiveGenerator,
    GeneratedAnswer,
    GeneratorError,
    OpenAICompatibleGenerator,
    build_prompt,
    get_generator,
)
from .pipeline import (
    AnswerResult,
    IndexStats,
    RAGError,
    RAGIndexError,
    RAGPipeline,
)
from .evaluation import (
    AnswerEvalReport,
    EvalItem,
    EvalReport,
    evaluate_answers,
    evaluate_modes,
    evaluate_retrieval,
    evaluate_strategies,
    is_relevant,
    load_eval_set,
)

__all__ = [
    # chunker
    "Document",
    "Chunk",
    "split_text",
    "chunk_documents",
    "load_documents_from_dir",
    "load_documents_from_bytes",
    "make_document_from_text",
    # embedders
    "BaseEmbedder",
    "HashingEmbedder",
    "DualEncoderEmbedder",
    "l2_normalize",
    # retrievers
    "RetrievedChunk",
    "tokenize",
    "segment_words",
    "BM25Retriever",
    "DenseRetriever",
    "reciprocal_rank_fusion",
    "mmr_select",
    # query（查询改写）
    "STOPWORDS",
    "DEFAULT_ALIAS_MAP",
    "QueryPlan",
    "QueryRewriter",
    "extract_keywords",
    "is_follow_up",
    # rerank（词面相关性重排）
    "LexicalRerankWeights",
    "LexicalReranker",
    # citation（引用校验）
    "CitationReport",
    "parse_citations",
    "check_citations",
    # generator
    "GeneratedAnswer",
    "GeneratorError",
    "build_prompt",
    "ExtractiveGenerator",
    "OpenAICompatibleGenerator",
    "get_generator",
    # pipeline
    "RAGError",
    "RAGIndexError",
    "IndexStats",
    "AnswerResult",
    "RAGPipeline",
    # evaluation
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
