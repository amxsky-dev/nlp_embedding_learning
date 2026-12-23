"""retrievers 模块单元测试：BM25 / 稠密检索 / RRF 融合 / MMR 重排。"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from rag.chunker import Chunk
from rag.embedders import HashingEmbedder
from rag.retrievers import (
    BM25Retriever,
    DenseRetriever,
    RetrievedChunk,
    mmr_select,
    reciprocal_rank_fusion,
    tokenize,
)


def _chunk(index: int, text: str, source: str = "kb/test.md") -> Chunk:
    """构造一个测试用片段。"""
    return Chunk(
        chunk_id=f"doc::chunk-{index:03d}",
        doc_id="doc",
        title="测试文档",
        source=source,
        section="",
        position=index,
        text=text,
    )


# ------------------------------------------------------------------- tokenize
def test_tokenize_mixes_words_and_cjk_bigrams():
    """分词结果同时包含 jieba 小写词与中文相邻字 bigram。"""
    tokens = tokenize("RAG 混合检索")
    assert "rag" in tokens
    assert "混合" in tokens and "检索" in tokens
    # bigram 用于弥补分词边界误差
    assert "合检" in tokens


def test_tokenize_empty_and_noise_input():
    """空文本返回空列表；纯标点不产生任何 token。"""
    assert tokenize("") == []
    assert tokenize(None) == []
    assert tokenize("，。！？ ... ---") == []


def test_tokenize_keeps_duplicates_for_term_frequency():
    """重复词会被保留（BM25 需要词频）。"""
    tokens = tokenize("检索 检索 检索")
    assert tokens.count("检索") >= 3


# --------------------------------------------------------------------- BM25Retriever
def test_bm25_search_hits_relevant_chunk(small_chunks):
    """BM25 应把包含关键词的片段排在最前面。"""
    retriever = BM25Retriever().fit(small_chunks)
    results = retriever.search("BM25 公式里的 k1 控制什么", top_k=3)

    assert results, "BM25 应有召回结果"
    top_index, top_score = results[0]
    assert small_chunks[top_index].source.endswith("bm25.md")
    assert top_score > 0.0


def test_bm25_scores_are_descending_and_positive(small_chunks):
    """返回结果按分数降序，且过滤掉 0 分片段。"""
    retriever = BM25Retriever().fit(small_chunks)
    results = retriever.search("RRF 融合排名 k 取 60", top_k=len(small_chunks))

    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)
    assert all(score > 0.0 for score in scores)
    assert len(results) < len(small_chunks), "不相关片段应被 0 分过滤掉"


def test_bm25_get_scores_shape_and_zero_for_unknown_term(small_chunks):
    """get_scores 返回长度为片段数的分数数组；完全无关的词全为 0。"""
    retriever = BM25Retriever().fit(small_chunks)
    scores = retriever.get_scores("BM25 的 k1 参数")
    assert scores.shape == (len(small_chunks),)
    assert float(scores.max()) > 0.0

    # 纯 ASCII 生僻词不会与语料产生任何 bigram 重合，因此分数全为 0
    unknown = retriever.get_scores("zzzz qqqq xxxx")
    assert unknown.shape == (len(small_chunks),)
    assert float(unknown.sum()) == 0.0
    assert retriever.search("zzzz qqqq xxxx", top_k=5) == []


def test_bm25_returns_empty_for_empty_corpus():
    """空语料：fit 后 search 返回空列表，get_scores 返回空数组。"""
    retriever = BM25Retriever().fit([])
    assert retriever.search("任意查询", top_k=5) == []
    assert retriever.get_scores("任意查询").shape == (0,)


def test_bm25_returns_empty_for_empty_query(small_chunks):
    """空查询或纯标点查询返回空列表。"""
    retriever = BM25Retriever().fit(small_chunks)
    assert retriever.search("", top_k=5) == []
    assert retriever.search("   ", top_k=5) == []
    assert retriever.search("，。！？", top_k=5) == []


@pytest.mark.parametrize("top_k", [0, -1, -10])
def test_bm25_non_positive_top_k_returns_empty(small_chunks, top_k):
    """top_k <= 0 返回空列表。"""
    retriever = BM25Retriever().fit(small_chunks)
    assert retriever.search("BM25 k1", top_k=top_k) == []


def test_bm25_respects_top_k_limit(small_chunks):
    """返回条数不超过 top_k。"""
    retriever = BM25Retriever().fit(small_chunks)
    assert len(retriever.search("检索 参数 排名", top_k=1)) <= 1
    assert len(retriever.search("检索 参数 排名", top_k=2)) <= 2


def test_bm25_unfitted_search_returns_empty():
    """未 fit 直接 search 不报错，返回空列表。"""
    assert BM25Retriever().search("BM25", top_k=5) == []


# -------------------------------------------------------------------- DenseRetriever
def test_dense_retriever_requires_embedder():
    """embedder 为 None 必须抛 ValueError。"""
    with pytest.raises(ValueError, match="embedder"):
        DenseRetriever(None)


def test_dense_search_hits_relevant_chunk(small_chunks):
    """稠密检索应把语义/字面最接近的片段排在首位。"""
    retriever = DenseRetriever(HashingEmbedder(dim=512)).fit(small_chunks)
    results = retriever.search("BM25 公式中的 k1 控制词频饱和", top_k=3)

    assert results
    top_index, top_score = results[0]
    assert small_chunks[top_index].source.endswith("bm25.md")
    assert 0.0 < top_score <= 1.0 + 1e-4


def test_dense_embeddings_shape_and_normalization(small_chunks):
    """embeddings 属性暴露 (N, dim) 的归一化向量矩阵，供 MMR 复用。"""
    embedder = HashingEmbedder(dim=128)
    retriever = DenseRetriever(embedder).fit(small_chunks)

    assert retriever.dim == 128
    assert retriever.embeddings.shape == (len(small_chunks), 128)
    assert np.allclose(np.linalg.norm(retriever.embeddings, axis=1), 1.0, atol=1e-5)


def test_dense_score_all_is_consistent_with_search(small_chunks):
    """score_all 的分数应与 search 返回的分数一致。"""
    retriever = DenseRetriever(HashingEmbedder(dim=256)).fit(small_chunks)
    query = "MMR 的 lambda 如何权衡多样性与相关性"

    scores = retriever.score_all(query)
    results = retriever.search(query, top_k=3)
    assert scores.shape == (len(small_chunks),)
    for index, score in results:
        assert score == pytest.approx(float(scores[index]), abs=1e-5)
    # search 结果本身按分数降序
    values = [score for _, score in results]
    assert values == sorted(values, reverse=True)


def test_dense_fit_accepts_precomputed_embeddings(small_chunks):
    """fit 可以接收预计算向量（加载索引时复用，不重新编码）。"""
    embedder = HashingEmbedder(dim=64)
    precomputed = embedder.encode([chunk.text for chunk in small_chunks])
    retriever = DenseRetriever(embedder).fit(small_chunks, embeddings=precomputed)

    assert np.allclose(retriever.embeddings, precomputed, atol=1e-6)
    assert retriever.search("BM25 k1", top_k=2)


def test_dense_empty_corpus_returns_empty(small_chunks):
    """空语料：search / score_all 都返回空，不报错。"""
    retriever = DenseRetriever(HashingEmbedder(dim=32)).fit([])
    assert retriever.search("任意查询", top_k=5) == []
    assert retriever.score_all("任意查询").shape == (0,)
    assert retriever.embeddings.shape == (0, 32)


@pytest.mark.parametrize("top_k", [0, -5])
def test_dense_non_positive_top_k_returns_empty(small_chunks, top_k):
    """top_k <= 0 返回空列表。"""
    retriever = DenseRetriever(HashingEmbedder(dim=64)).fit(small_chunks)
    assert retriever.search("BM25 k1", top_k=top_k) == []


def test_dense_numpy_fallback_when_faiss_unavailable(small_chunks, monkeypatch):
    """faiss 不可用时应自动退回 numpy 内积，结果与 faiss 路径一致。"""
    embedder = HashingEmbedder(dim=256)
    with_faiss = DenseRetriever(embedder).fit(small_chunks)
    faiss_results = with_faiss.search("BM25 公式中的 k1 控制词频饱和", top_k=3)

    # 让 `import faiss` 抛 ImportError，触发 numpy 兜底分支
    monkeypatch.setitem(sys.modules, "faiss", None)
    fallback = DenseRetriever(embedder).fit(small_chunks)

    assert fallback.using_faiss is False
    fallback_results = fallback.search("BM25 公式中的 k1 控制词频饱和", top_k=3)
    assert [index for index, _ in fallback_results] == [index for index, _ in faiss_results]
    for (_, fallback_score), (_, faiss_score) in zip(fallback_results, faiss_results):
        assert fallback_score == pytest.approx(faiss_score, abs=1e-5)


def test_dense_encode_query_returns_unit_vector(small_chunks):
    """encode_query 返回一维单位向量。"""
    retriever = DenseRetriever(HashingEmbedder(dim=64)).fit(small_chunks)
    vector = retriever.encode_query("BM25 检索")
    assert vector.shape == (64,)
    assert float(np.linalg.norm(vector)) == pytest.approx(1.0, abs=1e-5)


# --------------------------------------------------------- reciprocal_rank_fusion
def test_rrf_fuses_ranks_from_multiple_lists():
    """RRF 按 1/(k+rank) 累加，只使用排名不使用原始分数。"""
    fused = reciprocal_rank_fusion(
        [
            [(0, 9.9), (1, 0.5)],
            [(1, 8.8), (2, 0.1)],
        ],
        k=60,
    )
    assert [index for index, _ in fused] == [1, 0, 2]
    scores = dict(fused)
    assert scores[1] == pytest.approx(1 / 62 + 1 / 61, abs=1e-6)
    assert scores[0] == pytest.approx(1 / 61, abs=1e-6)
    assert scores[2] == pytest.approx(1 / 62, abs=1e-6)


def test_rrf_k_controls_score_gap():
    """k 越大，头部排名的分数优势越平缓。"""
    lists = [[(0, 1.0), (1, 1.0)]]
    small_k = dict(reciprocal_rank_fusion(lists, k=1))
    large_k = dict(reciprocal_rank_fusion(lists, k=1000))

    assert small_k[0] > small_k[1]
    assert (small_k[0] - small_k[1]) > (large_k[0] - large_k[1])


def test_rrf_tie_keeps_first_appearance_order():
    """同分时按首次出现顺序稳定排序。"""
    fused = reciprocal_rank_fusion([[(5, 1.0)], [(7, 1.0)]], k=60)
    assert [index for index, _ in fused] == [5, 7]

    reversed_order = reciprocal_rank_fusion([[(7, 1.0)], [(5, 1.0)]], k=60)
    assert [index for index, _ in reversed_order] == [7, 5]


def test_rrf_top_k_truncates():
    """top_k 只保留前若干条，None 表示全部返回。"""
    lists = [[(0, 1.0), (1, 1.0), (2, 1.0)]]
    assert len(reciprocal_rank_fusion(lists, k=60)) == 3
    assert len(reciprocal_rank_fusion(lists, k=60, top_k=2)) == 2
    assert reciprocal_rank_fusion(lists, k=60, top_k=0) == []


def test_rrf_handles_empty_input():
    """空结果列表返回空。"""
    assert reciprocal_rank_fusion([], k=60) == []
    assert reciprocal_rank_fusion([[], []], k=60) == []
    assert reciprocal_rank_fusion(None, k=60) == []


def test_rrf_non_positive_k_raises_value_error():
    """k <= 0 必须抛 ValueError。"""
    with pytest.raises(ValueError, match="k"):
        reciprocal_rank_fusion([[(0, 1.0)]], k=0)
    with pytest.raises(ValueError, match="k"):
        reciprocal_rank_fusion([[(0, 1.0)]], k=-3)


# ------------------------------------------------------------------------- mmr_select
def _mmr_candidates():
    """构造 3 个候选：0 与 1 几乎重复，2 与它们方向差异大。"""
    vectors = np.array(
        [
            [0.9, 0.43589, 0.0],
            [0.9, 0.43589, 0.0],
            [0.5, -0.86603, 0.0],
        ],
        dtype=np.float32,
    )
    return vectors, [10, 11, 12], [0.9, 0.9, 0.5]


def test_mmr_returns_at_most_top_k():
    """MMR 返回数量不超过 top_k。"""
    vectors, indices, scores = _mmr_candidates()
    selected = mmr_select(np.array([1.0, 0.0, 0.0], dtype=np.float32), vectors, indices, scores, top_k=2)
    assert len(selected) == 2
    assert set(selected) <= set(indices)


def test_mmr_truncates_when_top_k_exceeds_candidates():
    """top_k 大于候选数时自动截断为候选数。"""
    vectors, indices, scores = _mmr_candidates()
    selected = mmr_select(np.array([1.0, 0.0, 0.0], dtype=np.float32), vectors, indices, scores, top_k=10)
    assert sorted(selected) == sorted(indices)


def test_mmr_lambda_one_follows_relevance_order():
    """lambda=1 时退化为纯相关性排序：重复候选按原顺序依次选出。"""
    vectors, indices, scores = _mmr_candidates()
    selected = mmr_select(
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        vectors,
        indices,
        scores,
        top_k=3,
        lambda_param=1.0,
    )
    assert selected == [10, 11, 12]


def test_mmr_lower_lambda_prefers_diversity():
    """lambda 较小时，与已选片段高度重复的候选会被推后。"""
    vectors, indices, scores = _mmr_candidates()
    selected = mmr_select(
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        vectors,
        indices,
        scores,
        top_k=3,
        lambda_param=0.5,
    )
    assert selected[0] == 10
    assert selected[1] == 12, "与已选片段重复的 11 应被推到后面"


def test_mmr_without_query_vector_uses_candidate_scores():
    """query_vec 为 None 时改用 candidate_scores 作为相关性项。"""
    vectors, indices, scores = _mmr_candidates()
    selected = mmr_select(None, vectors, indices, scores, top_k=3, lambda_param=1.0)
    assert selected == [10, 11, 12]


def test_mmr_handles_invalid_or_empty_candidates():
    """空候选 / top_k <= 0 返回空列表。"""
    vectors, indices, scores = _mmr_candidates()
    assert mmr_select(None, vectors, indices, scores, top_k=0) == []
    assert mmr_select(None, vectors, [], [], top_k=3) == []
    assert mmr_select(None, np.zeros((0, 3), dtype=np.float32), [1, 2], [0.5, 0.4], top_k=2) == []
    assert mmr_select(None, np.zeros((2, 3), dtype=np.float32), None, None, top_k=2) == []


def test_retrieved_chunk_defaults():
    """RetrievedChunk 的默认字段：两路分数为空、检索器为空串。"""
    item = RetrievedChunk(chunk=_chunk(0, "文本"), score=0.5, rank=1)
    assert item.vector_score is None
    assert item.bm25_score is None
    assert item.retriever == ""
