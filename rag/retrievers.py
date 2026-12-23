"""检索器模块：稀疏(BM25) / 稠密(Dense) / 融合(RRF) / 重排(MMR)。

白盒化说明：
- `BM25Retriever` 手写 Okapi BM25 公式，`get_scores` 可以直接把每个文档的分数打印出来；
- `DenseRetriever` 用 FAISS `IndexFlatIP` 做内积检索（向量已 L2 归一化，内积即余弦），
  faiss 不可用时自动退回 numpy 矩阵乘，保证环境可移植；
- `reciprocal_rank_fusion` 实现 RRF，`mmr_select` 实现最大边际相关性重排。

本模块不 import streamlit / torch。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

import jieba
import numpy as np

from .chunker import Chunk
from .embedders import BaseEmbedder, l2_normalize

# 标点与空白（用于生成紧致文本做 bigram）
_NOISE_RE = re.compile(r"[^0-9a-zA-Z\u4e00-\u9fff]+")
_VALID_TOKEN_RE = re.compile(r"[0-9a-zA-Z\u4e00-\u9fff]")


@dataclass
class RetrievedChunk:
    """一条召回结果。

    `rerank_score` / `rerank_detail` 为迭代二新增的可选字段（带默认值）：
    只有经过词面相关性重排（Lexical Reranker）后才会被填充，
    旧代码用 `RetrievedChunk(chunk=..., score=..., rank=...)` 构造时不受影响。
    """

    chunk: Chunk
    score: float
    rank: int
    vector_score: float | None = None
    bm25_score: float | None = None
    retriever: str = ""
    rerank_score: float | None = None
    rerank_detail: dict[str, float] = field(default_factory=dict)


def _is_cjk(char: str) -> bool:
    """判断字符是否为中日韩统一表意文字。"""
    return "\u4e00" <= char <= "\u9fff"


def _segment_words(text: str) -> list[str]:
    """用 jieba 做词级切分（统一走 jieba.cut，兼容各版本 jieba）。"""
    if not text:
        return []
    return [str(word) for word in jieba.cut(text)]


def segment_words(text: str) -> list[str]:
    """公开的词级切分工具：jieba 切词 -> 去空白 -> 小写。

    与 `tokenize` 的区别：这里不做中文 bigram 扩展，也不做去重，
    保留"词"这一粒度，供查询改写（关键词抽取）等上层模块复用。
    """
    if not text:
        return []
    words: list[str] = []
    for word in _segment_words(str(text)):
        token = word.strip().lower()
        if token:
            words.append(token)
    return words


def tokenize(text: str) -> list[str]:
    """检索用分词：jieba 小写词 + 中文相邻字 bigram 混合。

    bigram 用于弥补分词边界误差（"混合检索" 被切成 "混合/检索" 时仍能靠 "混合""合检""检索" 命中）。
    返回的列表允许重复（BM25 需要词频）。
    """
    if not text:
        return []
    source = str(text)
    tokens: list[str] = []

    for word in _segment_words(source):
        token = word.strip().lower()
        if not token or not _VALID_TOKEN_RE.search(token):
            continue
        tokens.append(token)

    compact = _NOISE_RE.sub("", source.lower())
    for index in range(len(compact) - 1):
        left, right = compact[index], compact[index + 1]
        if _is_cjk(left) or _is_cjk(right):
            tokens.append(left + right)

    return tokens


class BM25Retriever:
    """Okapi BM25 稀疏检索器（纯 Python 实现，白盒可打印）。

    公式：
        score(q, d) = sum_t IDF(t) * (f(t, d) * (k1 + 1)) / (f(t, d) + k1 * (1 - b + b * |d| / avgdl))
        IDF(t) = log(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

    参数含义：
    - `k1`：词频饱和系数，越大越"奖励"词频高的文档（常用 1.2 ~ 2.0）；
    - `b`：文档长度归一化系数，1 表示完全按长度归一，0 表示不归一（常用 0.75）。
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.chunks: list[Chunk] = []
        self.term_freqs: list[Counter] = []
        self.doc_len: np.ndarray = np.zeros((0,), dtype=np.float32)
        self.avgdl: float = 0.0
        self.doc_freq: dict[str, int] = {}
        self.idf: dict[str, float] = {}

    def fit(self, chunks: Sequence[Chunk]) -> "BM25Retriever":
        """统计 tf / df / 文档长度 / 平均长度，构建 IDF 表。"""
        self.chunks = list(chunks or [])
        self.term_freqs = [Counter(tokenize(chunk.text)) for chunk in self.chunks]
        self.doc_len = np.array([len(counter) for counter in self.term_freqs], dtype=np.float32)
        total = float(self.doc_len.sum()) if self.doc_len.size > 0 else 0.0
        self.avgdl = float(total / len(self.chunks)) if self.chunks and total > 0 else 0.0

        document_freq: dict[str, int] = {}
        for counter in self.term_freqs:
            for term in counter.keys():
                document_freq[term] = document_freq.get(term, 0) + 1
        self.doc_freq = document_freq

        total_docs = len(self.chunks)
        self.idf = {
            term: math.log(1.0 + (total_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in document_freq.items()
        }
        return self

    def get_scores(self, query: str) -> np.ndarray:
        """返回查询对全部片段的 BM25 分数数组（未排序，便于白盒观察）。"""
        num_docs = len(self.chunks)
        scores = np.zeros((num_docs,), dtype=np.float32)
        if num_docs == 0:
            return scores
        query_tokens = tokenize(query)
        if not query_tokens:
            return scores

        avgdl = self.avgdl if self.avgdl > 0 else 1.0
        for term in query_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for index, counter in enumerate(self.term_freqs):
                freq = counter.get(term, 0)
                if freq <= 0:
                    continue
                denominator = freq + self.k1 * (1.0 - self.b + self.b * (float(self.doc_len[index]) / avgdl))
                if denominator <= 0:
                    continue
                scores[index] += idf * (freq * (self.k1 + 1.0)) / denominator
        return scores

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        """返回 [(片段下标, BM25 分数)]，按分数降序；分数为 0 的片段会被过滤。"""
        top_k = int(top_k)
        if top_k <= 0 or not self.chunks:
            return []
        scores = self.get_scores(query)
        if scores.size == 0:
            return []
        order = np.argsort(-scores, kind="stable")
        results: list[tuple[int, float]] = []
        for index in order:
            score = float(scores[index])
            if score <= 0.0:
                continue
            results.append((int(index), score))
            if len(results) >= top_k:
                break
        return results


class DenseRetriever:
    """稠密向量检索器：FAISS 内积索引优先，numpy 兜底。"""

    def __init__(self, embedder: BaseEmbedder) -> None:
        if embedder is None:
            raise ValueError("DenseRetriever 需要传入 embedder")
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self._embeddings: np.ndarray = np.zeros((0, int(embedder.dim)), dtype=np.float32)
        self._faiss_index: object | None = None
        self._use_faiss: bool = False

    @property
    def embeddings(self) -> np.ndarray:
        """已建库的片段向量矩阵 (N, dim)，供 MMR 等下游复用。"""
        return self._embeddings

    @property
    def dim(self) -> int:
        """向量维度。"""
        return int(self.embedder.dim)

    @property
    def using_faiss(self) -> bool:
        """当前是否使用 FAISS 索引。"""
        return self._use_faiss

    def fit(self, chunks: Sequence[Chunk], embeddings: np.ndarray | None = None) -> "DenseRetriever":
        """编码（或接收已算好的）向量并建立索引。

        Args:
            chunks: 片段列表。
            embeddings: 可选的预计算向量（加载已保存索引时使用，避免重复编码）。
        """
        self.chunks = list(chunks or [])
        if embeddings is None:
            if self.chunks:
                raw = self.embedder.encode([chunk.text for chunk in self.chunks])
            else:
                raw = np.zeros((0, self.dim), dtype=np.float32)
        else:
            raw = np.asarray(embeddings, dtype=np.float32)

        if raw.size == 0:
            self._embeddings = np.zeros((0, self.dim), dtype=np.float32)
        else:
            if raw.ndim == 1:
                raw = raw.reshape(1, -1)
            self._embeddings = l2_normalize(raw)
        self._build_index()
        return self

    def _build_index(self) -> None:
        """优先构建 FAISS 内积索引；不可用时退回 numpy 暴力内积。"""
        self._faiss_index = None
        self._use_faiss = False
        if self._embeddings.shape[0] == 0:
            return
        try:
            import faiss  # 延迟导入，允许无 faiss 环境继续运行
        except ImportError:
            return
        try:
            index = faiss.IndexFlatIP(int(self._embeddings.shape[1]))
            index.add(np.ascontiguousarray(self._embeddings, dtype=np.float32))
            self._faiss_index = index
            self._use_faiss = True
        except Exception:  # noqa: BLE001 - faiss 内部异常类型不统一，失败即回退 numpy
            self._faiss_index = None
            self._use_faiss = False

    def encode_query(self, query: str) -> np.ndarray:
        """把查询编码为归一化向量 (dim,)。"""
        vectors = self.embedder.encode([str(query or "")])
        array = np.asarray(vectors, dtype=np.float32)
        if array.size == 0:
            return np.zeros((self.dim,), dtype=np.float32)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        return l2_normalize(array)[0]

    def score_all(self, query: str) -> np.ndarray:
        """返回查询对全部片段的内积（= 余弦）分数数组。"""
        if self._embeddings.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)
        query_vec = self.encode_query(query)
        return (self._embeddings @ query_vec).astype(np.float32)

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        """返回 [(片段下标, 余弦分数)]，按分数降序。"""
        top_k = int(top_k)
        if top_k <= 0 or not self.chunks or self._embeddings.shape[0] == 0:
            return []
        k = min(top_k, int(self._embeddings.shape[0]))
        query_vec = self.encode_query(query).reshape(1, -1).astype(np.float32)

        if self._use_faiss and self._faiss_index is not None:
            scores, indices = self._faiss_index.search(query_vec, k)  # type: ignore[attr-defined]
            results = [
                (int(index), float(score))
                for index, score in zip(indices[0], scores[0])
                if int(index) >= 0
            ]
            return results

        sims = (self._embeddings @ query_vec[0]).astype(np.float32)
        order = np.argsort(-sims, kind="stable")[:k]
        return [(int(index), float(sims[index])) for index in order]


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[tuple[int, float]]],
    k: int = 60,
    top_k: int | None = None,
) -> list[tuple[int, float]]:
    """倒数排名融合（Reciprocal Rank Fusion）。

    只使用"排名"而不使用原始分数，因此无需为向量分与 BM25 分做任何量纲归一化：
        RRF(d) = sum_over_lists 1 / (k + rank(d))

    Args:
        result_lists: 多路检索结果，每路是 [(文档下标, 原始分数)]，已按相关度降序。
        k: 平滑常数，常取 60（越大则头部排名的相对优势越平缓）。
        top_k: 只返回前 top_k 条；None 表示全部返回。

    Returns:
        [(文档下标, RRF 分数)]，分数降序；同分时按"首次出现顺序"稳定排序。
    """
    if k <= 0:
        raise ValueError("RRF 的 k 必须为正整数")
    scores: dict[int, float] = {}
    order: list[int] = []
    for results in result_lists or []:
        for rank, pair in enumerate(results, start=1):
            index = int(pair[0])
            if index not in scores:
                scores[index] = 0.0
                order.append(index)
            scores[index] += 1.0 / (k + rank)

    position = {index: pos for pos, index in enumerate(order)}
    ranked = sorted(order, key=lambda index: (-scores[index], position[index]))
    if top_k is not None:
        ranked = ranked[:max(0, int(top_k))]
    return [(index, float(round(scores[index], 6))) for index in ranked]


def mmr_select(
    query_vec: np.ndarray | None,
    candidate_vecs: np.ndarray,
    candidate_indices: Sequence[int],
    candidate_scores: Sequence[float],
    top_k: int = 5,
    lambda_param: float = 0.7,
) -> list[int]:
    """最大边际相关性重排（Maximal Marginal Relevance）。

    逐轮贪心选择，得分函数：
        MMR(d) = lambda * sim(q, d) - (1 - lambda) * max_{s in selected} sim(d, s)

    - `lambda = 1.0`：完全退化为按查询相关性排序；
    - `lambda` 越小：越强调与已选片段的"差异"，结果更多样但相关性略降。

    Args:
        query_vec: 查询向量；传 None 时改用 `candidate_scores` 作为相关性项。
        candidate_vecs: 候选向量矩阵 (M, dim)。
        candidate_indices: 候选向量对应的全局下标（返回值使用这套下标）。
        candidate_scores: 候选的检索分数（仅在 query_vec 为 None 时作为相关性使用，
            其余情况下保留该参数以便调用方对齐与日志记录）。
        top_k: 最多返回几个下标（大于候选数时自动截断）。
        lambda_param: 相关性权重，取值 [0, 1]。

    Returns:
        被选中的全局下标列表，顺序即重排后的排名顺序。
    """
    top_k = int(top_k)
    if top_k <= 0:
        return []
    indices = [int(item) for item in candidate_indices or []]
    if not indices:
        return []

    vectors = np.asarray(candidate_vecs, dtype=np.float32)
    if vectors.size == 0 or vectors.ndim != 2:
        return []
    count = min(len(indices), int(vectors.shape[0]))
    if count <= 0:
        return []
    indices = indices[:count]
    vectors = l2_normalize(vectors[:count])

    lam = float(min(max(lambda_param, 0.0), 1.0))

    if query_vec is None:
        relevance = np.asarray(candidate_scores, dtype=np.float32)[:count].astype(np.float32)
        if relevance.shape[0] < count:
            relevance = np.pad(relevance, (0, count - relevance.shape[0]))
    else:
        query_array = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(query_array))
        if norm > 1e-9:
            query_array = query_array / norm
        relevance = (vectors @ query_array).astype(np.float32)

    selected_positions: list[int] = []
    remaining = list(range(count))
    max_sim_to_selected = np.full((count,), -np.inf, dtype=np.float32)

    limit = min(top_k, count)
    while len(selected_positions) < limit and remaining:
        best_position = -1
        best_score = -np.inf
        for position in remaining:
            if selected_positions:
                score = lam * float(relevance[position]) - (1.0 - lam) * float(max_sim_to_selected[position])
            else:
                score = lam * float(relevance[position])
            if score > best_score + 1e-12:
                best_score = score
                best_position = position
        if best_position < 0:
            break
        selected_positions.append(best_position)
        remaining.remove(best_position)
        similarity = (vectors @ vectors[best_position]).astype(np.float32)
        max_sim_to_selected = np.maximum(max_sim_to_selected, similarity)

    return [indices[position] for position in selected_positions]
