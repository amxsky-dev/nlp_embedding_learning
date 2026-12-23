"""pipeline 迭代二集成测试：重排链、查询改写、引用校验与增量索引。

覆盖范围：
1. 旧调用兼容：`use_mmr=True` 与 `rerank="mmr"` 等价，`AnswerResult` 新字段默认值合理；
2. 重排链：`none` / `lexical` / `mmr` / `lexical+mmr` / `mmr+lexical`，非法 token 抛 ValueError；
3. 查询改写：别名扩展 -> 多查询 RRF 融合（`+multiquery`）、追问补全（history）；
4. 引用校验：离线抽取式回答自带合法引用，注入假生成器可验证"无引用 / 无效引用 / 异常回退"；
5. 增量索引：`add_documents` / `remove_source` / `list_sources` 的语义与持久化往返。
"""

from __future__ import annotations

import numpy as np
import pytest

from rag.chunker import Document, chunk_documents
from rag.embedders import HashingEmbedder
from rag.generator import GeneratedAnswer
from rag.pipeline import RAGIndexError, RAGPipeline

# 与 conftest 中小型知识库一致的"未变化来源"文本（kb/rag.md）
UNCHANGED_DOC = Document(
    doc_id="doc-rag",
    title="RAG 简介",
    source="kb/rag.md",
    text=(
        "# RAG 简介\n\n"
        "RAG 把检索与大模型生成结合起来，先从知识库召回片段，再把片段作为证据交给大模型。\n"
        "这样可以减少大模型的幻觉问题，并让答案可以溯源到具体来源。\n\n"
        "## 混合检索\n\n"
        "混合检索同时使用向量检索与 BM25 关键词检索，再用 RRF 融合两路排名。\n"
        "RRF 的公式是对每一路取 1/(k+rank) 后求和，常用 k 取 60。\n"
    ),
)

NEW_DOC = Document(
    doc_id="doc-extra",
    title="增量索引说明",
    source="kb/extra.md",
    text=(
        "# 增量索引说明\n\n"
        "增量索引按来源（source）新增或替换文档，未变化的来源不会重复编码。\n"
        "删除来源后索引会自动重建检索器，删空则重置管线。\n\n"
        "## 引用校验\n\n"
        "引用校验会检查回答里的 [编号] 是否落在本次召回的证据区间内。\n"
    ),
)


class _StaticGenerator:
    """返回固定文本的假生成器，用于验证引用校验与回退逻辑。"""

    def __init__(self, text: str, generator_name: str = "static") -> None:
        self._text = text
        self.generator_name = generator_name

    def generate(self, question, contexts):
        """忽略问题与证据，直接返回预置文本。"""
        return GeneratedAnswer(text=self._text, generator_name=self.generator_name)


class _ExplodingGenerator:
    """抛出非 GeneratorError 异常的生成器，用于验证兜底回退。"""

    generator_name = "exploding"

    def generate(self, question, contexts):
        raise RuntimeError("模拟生成器内部异常")


# ------------------------------------------------------------------ 旧调用兼容性
def test_legacy_use_mmr_equals_rerank_mmr(built_pipeline):
    """旧的 `use_mmr=True` 与新参数 `rerank="mmr"` 结果完全一致。"""
    legacy = built_pipeline.search("检索 排名 融合", top_k=3, mode="hybrid", use_mmr=True, mmr_lambda=0.5)
    modern = built_pipeline.search("检索 排名 融合", top_k=3, mode="hybrid", rerank="mmr", mmr_lambda=0.5)

    assert [item.chunk.chunk_id for item in legacy] == [item.chunk.chunk_id for item in modern]
    assert [item.rank for item in legacy] == [item.rank for item in modern]


def test_answer_records_rerank_chain_and_use_mmr_flag(built_pipeline):
    """`answer(use_mmr=True)` 的 use_mmr / rerank 字段如实反映实际生效的重排链。"""
    result = built_pipeline.answer("检索 排名", top_k=3, use_mmr=True, mmr_lambda=0.6)

    assert result.use_mmr is True
    assert result.rerank == "mmr"


def test_answer_result_new_fields_have_sane_defaults(built_pipeline):
    """未启用改写 / 重排时，新字段默认值合理：query_plan 为 None、rerank 为 none。"""
    result = built_pipeline.answer("RAG 如何减少幻觉？", top_k=3, mode="hybrid")

    assert result.query_plan is None
    assert result.rerank == "none"
    assert result.use_mmr is False
    assert result.citation_report is not None
    assert all(context.rerank_score is None for context in result.contexts)


# --------------------------------------------------------------------- 重排链行为
def test_lexical_rerank_fills_rerank_score(built_pipeline):
    """`rerank="lexical"` 时每条结果的 rerank_score 非空，rank 连续。"""
    results = built_pipeline.search("混合检索 RRF 融合排名", top_k=3, mode="hybrid", rerank="lexical")

    assert results
    assert [item.rank for item in results] == list(range(1, len(results) + 1))
    assert all(item.rerank_score is not None for item in results)
    assert all("coverage" in item.rerank_detail for item in results)
    scores = [item.rerank_score for item in results]
    assert scores == sorted(scores, reverse=True)


def test_answer_records_lexical_rerank_without_mmr(built_pipeline):
    """`rerank="lexical"` 时 AnswerResult.rerank 为 lexical 且 use_mmr 为 False。"""
    result = built_pipeline.answer("混合检索 RRF 融合排名", top_k=3, mode="hybrid", rerank="lexical")

    assert result.rerank == "lexical"
    assert result.use_mmr is False
    assert all(context.rerank_score is not None for context in result.contexts)


def test_lexical_plus_mmr_applies_both_stages(built_pipeline):
    """`rerank="lexical+mmr"`：词面重排分被保留，同时 MMR 生效。"""
    result = built_pipeline.answer("混合检索 RRF 融合排名", top_k=3, mode="hybrid", rerank="lexical+mmr")

    assert result.rerank == "lexical+mmr"
    assert result.use_mmr is True
    assert result.contexts
    assert all(context.rerank_score is not None for context in result.contexts)
    assert [context.rank for context in result.contexts] == list(range(1, len(result.contexts) + 1))


def test_mmr_plus_lexical_order_is_accepted(built_pipeline):
    """重排链顺序可交换：`rerank="mmr+lexical"` 同样可用。"""
    result = built_pipeline.answer("混合检索 RRF 融合排名", top_k=3, mode="hybrid", rerank="mmr+lexical")

    assert result.rerank == "mmr+lexical"
    assert result.use_mmr is True
    assert all(context.rerank_score is not None for context in result.contexts)


@pytest.mark.parametrize("rerank", ["bogus", "lexical+bogus", "mmr+unknown"])
def test_invalid_rerank_token_raises_value_error(built_pipeline, rerank):
    """非法重排 token 必须抛 ValueError，且错误信息说明可选值。"""
    with pytest.raises(ValueError, match="不支持的重排策略"):
        built_pipeline.search("任意查询", top_k=3, rerank=rerank)


@pytest.mark.parametrize("rerank", ["lexical,mmr", "lexical+mmr", "lexical+mmr+lexical"])
def test_rerank_chain_accepts_comma_and_duplicate_tokens(built_pipeline, rerank):
    """重排链支持逗号分隔与重复 token（去重后等价于 lexical+mmr）。"""
    result = built_pipeline.answer("混合检索 RRF 融合排名", top_k=3, mode="hybrid", rerank=rerank)

    assert result.rerank == "lexical+mmr"
    assert result.use_mmr is True


def test_rerank_none_keeps_results_untouched(built_pipeline):
    """`rerank="none"` 不填充 rerank_score，行为与迭代一一致。"""
    results = built_pipeline.search("BM25 的 k1 参数", top_k=3, mode="hybrid")

    assert results
    assert all(item.rerank_score is None for item in results)
    assert all(item.rerank_detail == {} for item in results)


# --------------------------------------------------------------------- 查询改写
def test_rewrite_query_disabled_keeps_single_query_path(built_pipeline):
    """`rewrite_query=False` 时不产生 QueryPlan，retriever 保持原模式。"""
    result = built_pipeline.answer("混合检索怎么实现", top_k=3, mode="hybrid")

    assert result.query_plan is None
    assert result.contexts
    assert all(context.retriever == "hybrid" for context in result.contexts)


def test_rewrite_query_expands_alias_and_uses_multiquery_fusion(built_pipeline):
    """命中别名时走多查询 RRF 融合，retriever 带 +multiquery 后缀。"""
    result = built_pipeline.answer("混合检索怎么实现", top_k=3, mode="hybrid", rewrite_query=True)

    assert result.query_plan is not None
    assert len(result.query_plan.expanded_queries) >= 2
    assert result.query_plan.expansions, "应记录命中的别名扩展"
    assert result.contexts
    assert all(context.retriever == "hybrid+multiquery" for context in result.contexts)
    assert [context.rank for context in result.contexts] == list(range(1, len(result.contexts) + 1))


def test_rewrite_query_without_alias_keeps_original_retriever(built_pipeline):
    """没有别名命中时只有一条查询，沿用单查询检索路径（retriever 不带 multiquery）。"""
    result = built_pipeline.answer("今天天气不错", top_k=3, mode="hybrid", rewrite_query=True)

    assert result.query_plan is not None
    assert result.query_plan.expanded_queries == [result.query_plan.rewritten]
    assert all(context.retriever == "hybrid" for context in result.contexts)


def test_rewrite_query_completes_follow_up_with_history(built_pipeline):
    """追问（带 history）时补全上一问，used_history 为真且 rewritten 含上一问。"""
    history = [{"question": "BM25 的 k1 参数是什么", "answer": "k1 控制词频饱和。"}]
    result = built_pipeline.answer("那 b 呢", top_k=3, mode="hybrid", rewrite_query=True, history=history)

    assert result.query_plan is not None
    assert result.query_plan.used_history is True
    assert result.query_plan.history_question == "BM25 的 k1 参数是什么"
    assert "BM25 的 k1 参数是什么" in result.query_plan.rewritten
    assert result.question == "那 b 呢", "AnswerResult.question 仍保留用户原始输入"


def test_rewrite_query_uses_rewritten_question_in_prompt(built_pipeline):
    """改写后的查询用于组装 Prompt（便于白盒核对）。"""
    history = [{"question": "BM25 的 k1 参数是什么"}]
    result = built_pipeline.answer("那 b 呢", top_k=3, mode="hybrid", rewrite_query=True, history=history)

    assert "BM25 的 k1 参数是什么 那 b 呢" in result.prompt_user


def test_rewrite_query_with_lexical_rerank_combines(built_pipeline):
    """查询改写与词面重排可叠加使用。"""
    result = built_pipeline.answer(
        "混合检索怎么实现",
        top_k=3,
        mode="hybrid",
        rewrite_query=True,
        rerank="lexical",
    )

    assert result.query_plan is not None
    assert result.rerank == "lexical"
    assert all(context.rerank_score is not None for context in result.contexts)


# --------------------------------------------------------------------- 引用校验
def test_extractive_answer_has_valid_citations(built_pipeline):
    """离线抽取式回答自带合法引用，覆盖率为正。"""
    result = built_pipeline.answer("RAG 如何减少幻觉？", top_k=3, mode="hybrid")

    report = result.citation_report
    assert report is not None
    assert report.valid is True
    assert report.has_citations is True
    assert report.coverage > 0.0
    assert report.cited_indices
    assert max(report.cited_indices) <= len(result.contexts)


def test_answer_without_citations_is_reported(built_pipeline):
    """生成器返回无引用文本时，citation_report 标记为"未标注引用"。"""
    result = built_pipeline.answer("RAG 如何减少幻觉？", top_k=3, generator=_StaticGenerator("这是一段没有引用的回答。"))

    report = result.citation_report
    assert report is not None
    assert report.has_citations is False
    assert report.valid is True
    assert report.is_grounded is False
    assert result.used_fallback is False


def test_answer_with_invalid_citation_index_is_reported(built_pipeline):
    """回答引用了不存在的证据编号时，invalid_indices 记录该编号且 valid 为 False。"""
    result = built_pipeline.answer("RAG 如何减少幻觉？", top_k=3, generator=_StaticGenerator("结论见 [99]。"))

    report = result.citation_report
    assert report is not None
    assert report.invalid_indices == [99]
    assert report.valid is False
    assert report.has_citations is True
    assert report.is_grounded is False


def test_generator_runtime_error_warning_contains_exception_type(built_pipeline):
    """生成器抛 RuntimeError 时回退，warning 中带上异常类型名。"""
    result = built_pipeline.answer("RAG 如何减少幻觉？", top_k=3, generator=_ExplodingGenerator())

    assert result.used_fallback is True
    assert result.generator_name == "extractive"
    assert "RuntimeError" in result.warning
    assert result.answer
    assert result.citation_report is not None


# --------------------------------------------------------------------- 增量索引
def _encode_spy(monkeypatch, embedder):
    """把 embedder.encode 包一层计数器，返回记录到的调用批次列表。"""
    calls: list[list[str]] = []
    original = embedder.encode

    def _counting(texts):
        calls.append(list(texts))
        return original(texts)

    monkeypatch.setattr(embedder, "encode", _counting)
    return calls


def test_add_documents_on_empty_pipeline_equals_build_index(small_documents):
    """未建库时 add_documents 等价于 build_index。"""
    incremental = RAGPipeline(HashingEmbedder(dim=128), chunk_size=200, chunk_overlap=50)
    baseline = RAGPipeline(HashingEmbedder(dim=128), chunk_size=200, chunk_overlap=50)

    stats = incremental.add_documents(small_documents, chunk_size=200, chunk_overlap=50)
    baseline_stats = baseline.build_index(small_documents, chunk_size=200, chunk_overlap=50)

    assert stats.num_docs == baseline_stats.num_docs == 3
    assert stats.num_chunks == baseline_stats.num_chunks
    assert stats.sources == baseline_stats.sources
    assert [chunk.text for chunk in incremental.chunks] == [chunk.text for chunk in baseline.chunks]
    assert incremental.is_ready is True


def test_add_documents_rejects_empty_documents(built_pipeline):
    """没有任何有效文档时 add_documents 抛 RAGIndexError。"""
    with pytest.raises(RAGIndexError, match="没有可用的文档"):
        built_pipeline.add_documents([])
    with pytest.raises(RAGIndexError, match="没有可用的文档"):
        built_pipeline.add_documents([Document("d", "t", "kb/x.md", "   ")])


def test_add_documents_skips_encoding_for_unchanged_source(built_pipeline, monkeypatch):
    """未变化的来源不重新编码：embedder.encode 一次都不被调用。"""
    before_chunks = built_pipeline.stats.num_chunks
    calls = _encode_spy(monkeypatch, built_pipeline.embedder)

    stats = built_pipeline.add_documents([UNCHANGED_DOC])

    assert calls == [], "未变化来源不应触发任何编码"
    assert stats.num_chunks == before_chunks
    assert stats.sources == ["kb/bm25.md", "kb/mmr.md", "kb/rag.md"]


def test_add_documents_encodes_only_new_source_chunks(built_pipeline, monkeypatch):
    """新增来源只编码新片段，且 list_sources 增加一条。"""
    before = built_pipeline.stats
    expected_new_chunks = len(chunk_documents([NEW_DOC], chunk_size=200, overlap=50))
    calls = _encode_spy(monkeypatch, built_pipeline.embedder)

    stats = built_pipeline.add_documents([NEW_DOC])

    assert len(calls) == 1
    assert len(calls[0]) == expected_new_chunks
    assert stats.num_chunks == before.num_chunks + expected_new_chunks
    assert stats.num_docs == before.num_docs + 1
    assert stats.sources == ["kb/bm25.md", "kb/extra.md", "kb/mmr.md", "kb/rag.md"]
    sources = [row["source"] for row in built_pipeline.list_sources()]
    assert "kb/extra.md" in sources


def test_add_documents_replaces_changed_source(built_pipeline, monkeypatch):
    """内容变化的来源：旧片段被移除，新片段出现，只编码新片段。"""
    changed = Document(
        doc_id="doc-mmr",
        title="MMR 重排",
        source="kb/mmr.md",
        text="# MMR 重排\n\n改写后的 MMR 段落：lambda 越大越偏向相关性。\n",
    )
    old_texts = [chunk.text for chunk in built_pipeline.chunks if chunk.source == "kb/mmr.md"]
    calls = _encode_spy(monkeypatch, built_pipeline.embedder)

    stats = built_pipeline.add_documents([changed])

    new_texts = [chunk.text for chunk in built_pipeline.chunks if chunk.source == "kb/mmr.md"]
    assert calls and len(calls[0]) == len(new_texts)
    assert new_texts and all("改写后的 MMR 段落" in text for text in new_texts)
    assert not (set(old_texts) & set(new_texts))
    assert stats.sources == ["kb/bm25.md", "kb/mmr.md", "kb/rag.md"]
    assert stats.num_docs == 3


def test_add_documents_duplicate_source_uses_last_one(built_pipeline):
    """同一次调用中重复来源以最后一次为准。"""
    first = Document("doc-dup", "第一版", "kb/dup.md", "# 第一版\n\n这是第一版的内容。\n")
    second = Document("doc-dup", "第二版", "kb/dup.md", "# 第二版\n\n这是第二版的内容。\n")

    stats = built_pipeline.add_documents([first, second])

    dup_texts = [chunk.text for chunk in built_pipeline.chunks if chunk.source == "kb/dup.md"]
    assert dup_texts and all("第二版" in text for text in dup_texts)
    assert stats.sources.count("kb/dup.md") == 1
    assert stats.num_docs == 4


def test_add_documents_rejects_changed_chunk_params(built_pipeline):
    """已建库时修改分块参数会抛 RAGIndexError（必须走全量重建）。"""
    with pytest.raises(RAGIndexError, match="分块参数"):
        built_pipeline.add_documents([NEW_DOC], chunk_size=300)
    with pytest.raises(RAGIndexError, match="分块参数"):
        built_pipeline.add_documents([NEW_DOC], chunk_overlap=10)


def test_add_documents_rejects_mismatched_embedder_output(built_pipeline, monkeypatch):
    """向量器返回的向量条数与新增片段数不一致时抛 RAGIndexError。"""

    def _wrong_count(texts):
        return np.zeros((len(texts) + 1, 256), dtype=np.float32)

    monkeypatch.setattr(built_pipeline.embedder, "encode", _wrong_count)

    with pytest.raises(RAGIndexError, match="不一致"):
        built_pipeline.add_documents([NEW_DOC])


def test_remove_source_exact_match(built_pipeline):
    """按完整来源删除：该来源的片段全部消失，其余保留。"""
    stats = built_pipeline.remove_source("kb/bm25.md")

    assert stats is not None
    assert stats.sources == ["kb/mmr.md", "kb/rag.md"]
    assert stats.num_docs == 2
    assert all(chunk.source != "kb/bm25.md" for chunk in built_pipeline.chunks)
    assert built_pipeline.is_ready is True
    assert built_pipeline.search("MMR 的 lambda", top_k=3, mode="hybrid")


def test_remove_source_matches_basename_and_backslash(built_pipeline):
    """按文件名（basename）匹配，且兼容 Windows 反斜杠路径。"""
    stats = built_pipeline.remove_source("mmr.md")
    assert stats is not None and stats.sources == ["kb/bm25.md", "kb/rag.md"]

    stats2 = built_pipeline.remove_source("kb\\bm25.md")
    assert stats2 is not None and stats2.sources == ["kb/rag.md"]


def test_remove_source_unknown_raises_index_error(built_pipeline):
    """找不到来源时抛 RAGIndexError。"""
    with pytest.raises(RAGIndexError, match="未找到来源"):
        built_pipeline.remove_source("kb/no-such.md")


def test_remove_source_on_empty_pipeline_raises_index_error():
    """未建库时 remove_source 抛 RAGIndexError。"""
    pipeline = RAGPipeline(HashingEmbedder(dim=32))
    with pytest.raises(RAGIndexError, match="尚未构建"):
        pipeline.remove_source("kb/rag.md")


def test_remove_last_source_resets_pipeline(built_pipeline):
    """删空后管线被重置：is_ready False、stats None、chunks 与 list_sources 为空。"""
    for source in ["kb/rag.md", "kb/bm25.md", "kb/mmr.md"]:
        result = built_pipeline.remove_source(source)

    assert result is None
    assert built_pipeline.is_ready is False
    assert built_pipeline.stats is None
    assert built_pipeline.chunks == []
    assert built_pipeline.documents == []
    assert built_pipeline.list_sources() == []
    with pytest.raises(RAGIndexError):
        built_pipeline.search("任意查询")


def test_incremental_index_save_load_roundtrip(built_pipeline, tmp_path):
    """增量新增 + 删除后落盘再加载，片段与检索结果保持一致。"""
    built_pipeline.add_documents([NEW_DOC])
    built_pipeline.remove_source("kb/bm25.md")
    index_dir = tmp_path / "rag_index"
    built_pipeline.save(index_dir)

    loaded = RAGPipeline.load(index_dir)

    assert loaded.is_ready is True
    assert [chunk.chunk_id for chunk in loaded.chunks] == [chunk.chunk_id for chunk in built_pipeline.chunks]
    assert loaded.stats.num_chunks == built_pipeline.stats.num_chunks
    assert loaded.stats.sources == built_pipeline.stats.sources
    assert "kb/extra.md" in loaded.stats.sources
    assert "kb/bm25.md" not in loaded.stats.sources

    for mode in ("vector", "bm25", "hybrid"):
        before = built_pipeline.search("引用校验 编号 证据", top_k=3, mode=mode)
        after = loaded.search("引用校验 编号 证据", top_k=3, mode=mode)
        assert [item.chunk.chunk_id for item in after] == [item.chunk.chunk_id for item in before]


def test_save_after_reset_raises_index_error(built_pipeline, tmp_path):
    """删空后管线不可保存（未就绪），抛 RAGIndexError。"""
    for source in ["kb/rag.md", "kb/bm25.md", "kb/mmr.md"]:
        built_pipeline.remove_source(source)

    with pytest.raises(RAGIndexError, match="尚未构建"):
        built_pipeline.save(tmp_path / "rag_index")


# -------------------------------------------------------------------- list_sources
def test_list_sources_fields_and_order(built_pipeline):
    """list_sources 返回来源 / 标题 / 片段数 / 字符数，并按来源排序。"""
    rows = built_pipeline.list_sources()

    assert [row["source"] for row in rows] == ["kb/bm25.md", "kb/mmr.md", "kb/rag.md"]
    for row in rows:
        assert set(row) == {"source", "title", "num_chunks", "num_chars"}
        assert row["title"]
        assert row["num_chunks"] >= 1
        assert row["num_chars"] > 0
    assert sum(row["num_chunks"] for row in rows) == built_pipeline.stats.num_chunks


def test_list_sources_on_empty_pipeline_returns_empty_list():
    """未建库时 list_sources 返回空列表。"""
    assert RAGPipeline(HashingEmbedder(dim=32)).list_sources() == []
