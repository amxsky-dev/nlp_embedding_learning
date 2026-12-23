"""rerank 模块单元测试：词面相关性重排（Lexical Reranker）。

覆盖迭代二新增的可解释重排能力：
- `LexicalReranker.score`：coverage / title_hit / phrase_hit / base_norm 四个分量与线性加权；
- `LexicalRerankWeights`：默认权重与自定义权重覆盖；
- `LexicalReranker.rerank`：min-max 归一化、稳定排序、rank 重编号、原分数保留、边界输入。
"""

from __future__ import annotations

import pytest

from rag.chunker import Chunk
from rag.rerank import LexicalReranker, LexicalRerankWeights
from rag.retrievers import RetrievedChunk

DEFAULT_TOLERANCE = 1e-6


def _chunk(index: int, text: str, title: str = "", section: str = "", source: str = "kb/rag.md") -> Chunk:
    """构造一个片段。"""
    return Chunk(
        chunk_id=f"doc::chunk-{index:03d}",
        doc_id="doc",
        title=title,
        source=source,
        section=section,
        position=index,
        text=text,
    )


def _result(
    index: int,
    text: str,
    score: float,
    rank: int = 1,
    title: str = "",
    section: str = "",
    retriever: str = "hybrid",
    vector_score: float | None = None,
    bm25_score: float | None = None,
) -> RetrievedChunk:
    """构造一条召回结果。"""
    return RetrievedChunk(
        chunk=_chunk(index, text, title=title, section=section),
        score=score,
        rank=rank,
        vector_score=vector_score,
        bm25_score=bm25_score,
        retriever=retriever,
    )


# ------------------------------------------------------------------------- score
def test_score_components_and_weighted_sum():
    """四个分量取值正确，且 final 等于默认权重的线性加权和。"""
    reranker = LexicalReranker()
    chunk = _chunk(0, "混合检索使用 RRF 融合排名", title="混合检索", section="RRF")

    final, detail = reranker.score("混合检索 RRF", chunk, 0.5)

    assert detail["coverage"] == pytest.approx(1.0)
    assert detail["title_hit"] == pytest.approx(1.0)
    assert detail["phrase_hit"] == pytest.approx(1.0)
    assert detail["base_norm"] == pytest.approx(0.5)
    assert detail["final"] == pytest.approx(final)

    weights = LexicalRerankWeights()
    expected = (
        weights.coverage * detail["coverage"]
        + weights.title * detail["title_hit"]
        + weights.phrase * detail["phrase_hit"]
        + weights.base * detail["base_norm"]
    )
    assert final == pytest.approx(expected)
    assert set(detail) == {"coverage", "title_hit", "phrase_hit", "base_norm", "final"}


def test_default_weights_sum_to_one():
    """默认权重之和为 1（分数落在 0~1 区间，便于跨查询比较）。"""
    weights = LexicalRerankWeights()
    total = weights.coverage + weights.title + weights.phrase + weights.base
    assert total == pytest.approx(1.0)
    assert (weights.coverage, weights.title, weights.phrase, weights.base) == (0.55, 0.15, 0.15, 0.15)


def test_score_without_keyword_overlap_is_zero():
    """关键词完全没被片段覆盖时，所有分量为 0。"""
    reranker = LexicalReranker()
    chunk = _chunk(1, "完全无关的内容", title="其他", section="")

    final, detail = reranker.score("混合检索 RRF", chunk, 0.0)

    assert final == pytest.approx(0.0)
    assert detail["coverage"] == 0.0
    assert detail["title_hit"] == 0.0
    assert detail["phrase_hit"] == 0.0


def test_phrase_hit_requires_adjacent_keywords():
    """关键词都出现但顺序打散时 phrase_hit 为 0；相邻成短语时为 1。"""
    reranker = LexicalReranker()
    scattered = _chunk(0, "检索 与 混合 分开出现，顺序不同。", title="其他")
    adjacent = _chunk(1, "混合检索 的顺序一致。", title="其他")

    _, scattered_detail = reranker.score("混合检索", scattered, 0.4)
    _, adjacent_detail = reranker.score("混合检索", adjacent, 0.4)

    assert scattered_detail["coverage"] == pytest.approx(1.0)
    assert scattered_detail["phrase_hit"] == 0.0
    assert adjacent_detail["phrase_hit"] == 1.0
    assert adjacent_detail["final"] > scattered_detail["final"]


def test_title_hit_counts_heading_and_section():
    """关键词出现在标题 / 章节里时 title_hit 命中，正文不含关键词也能得分。"""
    reranker = LexicalReranker()
    chunk = _chunk(2, "完全无关的正文内容", title="混合检索", section="检索")

    final, detail = reranker.score("混合检索", chunk, 0.4)

    assert detail["coverage"] == pytest.approx(1.0), "coverage 统计正文 + 标题 + 章节"
    assert detail["title_hit"] == pytest.approx(1.0)
    assert final > 0.0


def test_title_hit_is_zero_without_heading():
    """没有标题与章节时 title_hit 恒为 0（不做除零）。"""
    reranker = LexicalReranker()
    chunk = _chunk(3, "没有标题也没有章节的内容", title="", section="")

    _, detail = reranker.score("标题", chunk, 0.0)

    assert detail["title_hit"] == 0.0


def test_custom_weights_override_defaults():
    """自定义权重会被使用，权重为 0 的分量不参与打分。"""
    reranker = LexicalReranker(LexicalRerankWeights(coverage=1.0, title=0.0, phrase=0.0, base=0.0))
    chunk = _chunk(0, "混合检索使用 RRF 融合排名", title="混合检索", section="RRF")

    final, detail = reranker.score("混合检索 RRF", chunk, 0.5)

    assert final == pytest.approx(detail["coverage"])
    assert reranker.weights.coverage == 1.0


def test_score_accepts_query_without_any_keyword():
    """查询抽不出关键词时不抛异常，得分只来自 base_norm。"""
    reranker = LexicalReranker()
    chunk = _chunk(0, "任意正文内容")

    final, detail = reranker.score("的了吗呢", chunk, 0.6)

    assert detail["coverage"] == 0.0
    assert final == pytest.approx(0.15 * 0.6, abs=DEFAULT_TOLERANCE)


# ------------------------------------------------------------------------ rerank
def test_rerank_returns_empty_for_empty_results_or_non_positive_top_k():
    """空结果 / top_k <= 0 一律返回空列表。"""
    reranker = LexicalReranker()
    items = [_result(0, "混合检索", score=0.5)]

    assert reranker.rerank("混合检索", [], 5) == []
    assert reranker.rerank("混合检索", items, 0) == []
    assert reranker.rerank("混合检索", items, -1) == []


def test_rerank_promotes_lexically_relevant_chunk():
    """词面相关但原始分低的片段应被提到第一名。"""
    reranker = LexicalReranker()
    items = [
        _result(0, "完全无关的内容", score=0.9, rank=1, title="其他", retriever="vector", vector_score=0.9),
        _result(1, "混合检索 RRF 融合排名", score=0.1, rank=2, title="混合检索", bm25_score=0.2),
    ]

    reranked = reranker.rerank("混合检索 RRF", items, top_k=2)

    assert [item.chunk.chunk_id for item in reranked] == [
        items[1].chunk.chunk_id,
        items[0].chunk.chunk_id,
    ]
    assert reranked[0].rerank_score > reranked[1].rerank_score


def test_rerank_renumbers_rank_and_fills_rerank_fields():
    """重排后 rank 从 1 连续递增，rerank_score / rerank_detail 已填充。"""
    reranker = LexicalReranker()
    items = [
        _result(0, "无关", score=0.8, rank=1, title="x"),
        _result(1, "混合检索 RRF", score=0.4, rank=2, title="混合检索"),
        _result(2, "RRF 融合", score=0.2, rank=3, title="RRF"),
    ]

    reranked = reranker.rerank("混合检索 RRF", items, top_k=3)

    assert [item.rank for item in reranked] == [1, 2, 3]
    assert all(item.rerank_score is not None for item in reranked)
    assert all(item.rerank_detail for item in reranked)
    scores = [item.rerank_score for item in reranked]
    assert scores == sorted(scores, reverse=True)
    for item in reranked:
        assert item.rerank_detail["final"] == pytest.approx(item.rerank_score)


def test_rerank_preserves_original_scores_and_retriever():
    """原始 score / vector_score / bm25_score / retriever 原样保留。"""
    reranker = LexicalReranker()
    items = [
        _result(0, "无关内容", score=0.9, rank=1, retriever="vector", vector_score=0.9, bm25_score=None),
        _result(1, "混合检索 RRF", score=0.1, rank=2, retriever="hybrid", vector_score=0.1, bm25_score=0.2),
    ]

    reranked = reranker.rerank("混合检索 RRF", items, top_k=2)
    by_id = {item.chunk.chunk_id: item for item in reranked}

    assert by_id[items[0].chunk.chunk_id].score == pytest.approx(0.9)
    assert by_id[items[0].chunk.chunk_id].retriever == "vector"
    assert by_id[items[0].chunk.chunk_id].vector_score == pytest.approx(0.9)
    assert by_id[items[0].chunk.chunk_id].bm25_score is None
    assert by_id[items[1].chunk.chunk_id].score == pytest.approx(0.1)
    assert by_id[items[1].chunk.chunk_id].retriever == "hybrid"
    assert by_id[items[1].chunk.chunk_id].bm25_score == pytest.approx(0.2)


def test_rerank_does_not_mutate_input_objects_or_list():
    """入参列表与其中的 RetrievedChunk 对象都不被原地修改。"""
    reranker = LexicalReranker()
    items = [
        _result(0, "无关内容", score=0.9, rank=1),
        _result(1, "混合检索 RRF", score=0.1, rank=2),
    ]
    snapshot = [(item.chunk.chunk_id, item.rank, item.rerank_score) for item in items]

    reranker.rerank("混合检索 RRF", items, top_k=2)

    assert [(item.chunk.chunk_id, item.rank, item.rerank_score) for item in items] == snapshot
    assert [item.rank for item in items] == [1, 2]
    assert all(item.rerank_score is None for item in items)


def test_rerank_truncates_to_top_k():
    """top_k 截断生效，返回条数不超过 top_k。"""
    reranker = LexicalReranker()
    items = [_result(index, f"混合检索 片段 {index}", score=0.1 * (index + 1), rank=index + 1) for index in range(5)]

    assert len(reranker.rerank("混合检索", items, top_k=2)) == 2
    assert len(reranker.rerank("混合检索", items, top_k=10)) == 5


def test_rerank_normalizes_equal_zero_scores_to_zero():
    """base 分全为 0 时 base_norm 全为 0（不做除零）。"""
    reranker = LexicalReranker()
    items = [
        _result(0, "混合检索", score=0.0, rank=1),
        _result(1, "混合检索", score=0.0, rank=2),
    ]

    reranked = reranker.rerank("混合检索", items, top_k=2)

    assert all(item.rerank_detail["base_norm"] == 0.0 for item in reranked)


def test_rerank_normalizes_equal_positive_scores_to_one():
    """base 分全相等且为正时 base_norm 全为 1。"""
    reranker = LexicalReranker()
    items = [
        _result(0, "混合检索", score=0.5, rank=1),
        _result(1, "混合检索", score=0.5, rank=2),
    ]

    reranked = reranker.rerank("混合检索", items, top_k=2)

    assert all(item.rerank_detail["base_norm"] == 1.0 for item in reranked)


def test_rerank_breaks_ties_by_original_rank():
    """重排分完全相同时按原始排名稳定排序。"""
    reranker = LexicalReranker()
    items = [
        _result(0, "同一段文本", score=0.5, rank=1),
        _result(1, "同一段文本", score=0.5, rank=2),
        _result(2, "同一段文本", score=0.5, rank=3),
    ]

    reranked = reranker.rerank("同一段文本", items, top_k=3)

    assert [item.chunk.chunk_id for item in reranked] == [item.chunk.chunk_id for item in items]
    assert [item.rank for item in reranked] == [1, 2, 3]


def test_rerank_single_result_is_kept():
    """只有一条候选时也能正常返回（min == max 的退化情况）。"""
    reranker = LexicalReranker()
    items = [_result(0, "混合检索", score=0.7, rank=1)]

    reranked = reranker.rerank("混合检索", items, top_k=3)

    assert len(reranked) == 1
    assert reranked[0].rank == 1
    assert reranked[0].rerank_detail["base_norm"] == 1.0
