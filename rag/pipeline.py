"""RAG 主流程管线：索引构建 -> 检索 -> 重排 -> 生成 -> 引用校验 -> 持久化。

`RAGPipeline` 是整条链路的门面（Facade），对外暴露：
    build_index() / add_documents() / remove_source() / list_sources()
    search() / answer() / save() / load()

设计要点（迭代二）：
- 检索模式支持 vector（稠密）/ bm25（稀疏）/ hybrid（RRF 融合）；
- 查询改写（`rewrite_query=True`）：追问补全 + 别名扩展 + 多查询 RRF 融合；
- 重排链（`rerank`）：`lexical`（词面相关性重排）与 `mmr`（多样性重排）可用 `+` 组合，
  旧的 `use_mmr=True` 等价于 `rerank="mmr"`；
- 生成后做引用校验（`check_citations`），把"合法引用 / 无效引用 / 覆盖率"写进 `AnswerResult`；
- 生成失败（GeneratorError）自动回退到离线抽取式，界面不崩；
- 增量索引：按来源（source）新增或替换，未变化的来源**不重新编码**；
- 索引持久化为 chunks.json + embeddings.npy + meta.json 三个文件（KISS，不引入向量数据库）。

本模块不 import streamlit。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np

from .chunker import Chunk, Document, chunk_documents
from .citation import CitationReport, check_citations
from .embedders import BaseEmbedder, HashingEmbedder
from .generator import (
    ExtractiveGenerator,
    GeneratorError,
    build_prompt,
)
from .query import QueryPlan, QueryRewriter
from .rerank import LexicalReranker
from .retrievers import (
    BM25Retriever,
    DenseRetriever,
    RetrievedChunk,
    mmr_select,
    reciprocal_rank_fusion,
)

VALID_MODES: tuple[str, ...] = ("vector", "bm25", "hybrid")
DEFAULT_INDEX_DIR = "output/rag_index"
RRF_K = 60
# 重排链允许出现的 token（可用 + 或 , 组合，如 "lexical+mmr"）
VALID_RERANK_TOKENS: tuple[str, ...] = ("lexical", "mmr")
_RERANK_SPLIT_RE = re.compile(r"[+,]")


class RAGError(Exception):
    """RAG 模块通用异常基类。"""


class RAGIndexError(RAGError):
    """索引相关的异常（未构建、文件缺失、损坏、向量器不匹配等）。"""


@dataclass
class IndexStats:
    """索引统计信息，用于界面展示与索引校验。"""

    num_docs: int
    num_chunks: int
    embedder_name: str
    embed_dim: int
    chunk_size: int
    chunk_overlap: int
    sources: list[str] = field(default_factory=list)


@dataclass
class AnswerResult:
    """一次完整问答的结果，包含可白盒展示的 Prompt、召回证据与引用校验报告。"""

    question: str
    answer: str
    generator_name: str
    used_fallback: bool
    warning: str
    contexts: list[RetrievedChunk]
    mode: str
    use_mmr: bool
    elapsed_ms: float
    prompt_system: str
    prompt_user: str
    query_plan: QueryPlan | None = None
    citation_report: CitationReport | None = None
    rerank: str = "none"


def _source_basename(source: str) -> str:
    """取来源路径的文件名部分（同时兼容 / 与 \\ 分隔符）。"""
    normalized = str(source or "").replace("\\", "/")
    return Path(normalized).name


class RAGPipeline:
    """RAG 端到端管线。"""

    def __init__(
        self,
        embedder: BaseEmbedder | None = None,
        chunk_size: int = 400,
        chunk_overlap: int = 80,
    ) -> None:
        self.embedder: BaseEmbedder = embedder if embedder is not None else HashingEmbedder()
        self.chunk_size: int = int(chunk_size)
        self.chunk_overlap: int = int(chunk_overlap)
        self._documents: list[Document] = []
        self._chunks: list[Chunk] = []
        self._dense: DenseRetriever | None = None
        self._bm25: BM25Retriever | None = None
        self._chunk_index: dict[str, int] = {}
        self._stats: IndexStats | None = None

    # ------------------------------------------------------------------ 属性
    @property
    def is_ready(self) -> bool:
        """索引是否已就绪（可检索）。"""
        return self._dense is not None and self._bm25 is not None and len(self._chunks) > 0

    @property
    def stats(self) -> IndexStats | None:
        """索引统计信息；未构建时为 None。"""
        return self._stats

    @property
    def chunks(self) -> list[Chunk]:
        """当前索引中的全部片段。"""
        return list(self._chunks)

    @property
    def documents(self) -> list[Document]:
        """当前索引中的文档元信息列表。"""
        return list(self._documents)

    # ------------------------------------------------------------------ 内部工具
    def _build_stats(self) -> IndexStats:
        """按当前 `_documents` / `_chunks` 重新统计索引信息。"""
        sources = sorted({chunk.source for chunk in self._chunks})
        num_docs = len(self._documents) if self._documents else len(sources)
        return IndexStats(
            num_docs=int(num_docs),
            num_chunks=len(self._chunks),
            embedder_name=str(self.embedder.name),
            embed_dim=int(self.embedder.dim),
            chunk_size=int(self.chunk_size),
            chunk_overlap=int(self.chunk_overlap),
            sources=sources,
        )

    def _rebuild_retrievers(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> None:
        """用给定的片段与（已对齐的）向量矩阵重建稠密/稀疏检索器。"""
        dense = DenseRetriever(self.embedder)
        dense.fit(chunks, embeddings=embeddings)
        bm25 = BM25Retriever()
        bm25.fit(chunks)
        self._dense = dense
        self._bm25 = bm25
        self._chunk_index = {chunk.chunk_id: index for index, chunk in enumerate(chunks)}

    def _reset_empty(self) -> None:
        """把管线重置为"未建库"状态（删除来源后没有剩余片段时使用）。"""
        self._documents = []
        self._chunks = []
        self._dense = None
        self._bm25 = None
        self._chunk_index = {}
        self._stats = None

    # ------------------------------------------------------------------ 建库
    def build_index(
        self,
        documents: Sequence[Document],
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> IndexStats:
        """切块并构建稠密 + 稀疏双路索引。

        Args:
            documents: 文档列表；全部为空时抛 RAGIndexError。
            chunk_size: 覆盖构造时的分块大小。
            chunk_overlap: 覆盖构造时的重叠大小。

        Returns:
            构建后的索引统计信息。
        """
        docs = [doc for doc in (documents or []) if doc is not None and doc.text and doc.text.strip()]
        if not docs:
            raise RAGIndexError("没有可用的文档内容，无法构建知识库索引，请先提供文档")

        size = int(chunk_size) if chunk_size is not None else self.chunk_size
        overlap = int(chunk_overlap) if chunk_overlap is not None else self.chunk_overlap
        if overlap >= size:
            raise RAGIndexError(f"分块重叠 ({overlap}) 必须小于分块大小 ({size})")

        chunks = chunk_documents(docs, chunk_size=size, overlap=overlap)
        if not chunks:
            raise RAGIndexError("文档切分后没有得到任何片段，请检查文档内容与分块参数")

        dense = DenseRetriever(self.embedder)
        dense.fit(chunks)
        bm25 = BM25Retriever()
        bm25.fit(chunks)

        self._documents = docs
        self._chunks = chunks
        self._dense = dense
        self._bm25 = bm25
        self._chunk_index = {chunk.chunk_id: index for index, chunk in enumerate(chunks)}
        self.chunk_size = size
        self.chunk_overlap = overlap
        self._stats = self._build_stats()
        return self._stats

    # ------------------------------------------------------------------ 增量索引
    def add_documents(
        self,
        documents: Sequence[Document],
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> IndexStats:
        """按来源（source）增量新增或替换文档，未变化的来源不重新编码。

        语义：
        - 未建库时等价于 `build_index`；
        - 已建库时不允许修改分块参数（否则抛 RAGIndexError）；
        - 同 source 且切出的片段文本序列完全一致 -> 视为未变化，保留原片段与原向量；
        - 同 source 但内容变化 -> 删除旧片段，只对新片段编码；
        - 新 source -> 追加，只对新片段编码；
        - 同一次调用中重复 source 以最后一次为准。

        Args:
            documents: 待新增/更新的文档列表。
            chunk_size: 分块大小；与当前索引不一致时抛 RAGIndexError。
            chunk_overlap: 分块重叠；与当前索引不一致时抛 RAGIndexError。

        Returns:
            更新后的索引统计信息。

        Raises:
            RAGIndexError: 没有有效文档、分块参数变化、切分结果为空。
        """
        docs = [doc for doc in (documents or []) if doc is not None and doc.text and doc.text.strip()]
        if not docs:
            raise RAGIndexError("没有可用的文档内容，无法增量更新知识库索引，请先提供文档")

        if not self.is_ready:
            return self.build_index(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        size = int(chunk_size) if chunk_size is not None else self.chunk_size
        overlap = int(chunk_overlap) if chunk_overlap is not None else self.chunk_overlap
        if size != self.chunk_size or overlap != self.chunk_overlap:
            raise RAGIndexError("增量更新不能修改分块参数，请改用全量重建索引")

        # 1) 同一次调用中重复 source 以最后一次为准（保持首次出现的位置）
        order: list[str] = []
        by_source: dict[str, Document] = {}
        for doc in docs:
            source = str(doc.source or "")
            if source not in by_source:
                order.append(source)
            by_source[source] = doc

        # 2) 逐来源切块，并判断"是否未变化"
        old_chunks = list(self._chunks)
        old_embeddings = np.asarray(self._dense.embeddings if self._dense is not None else np.zeros((0, 0)), dtype=np.float32)
        old_chunks_by_source: dict[str, list[tuple[Chunk, np.ndarray]]] = {}
        for index, chunk in enumerate(old_chunks):
            vector = old_embeddings[index] if index < old_embeddings.shape[0] else np.zeros((0,), dtype=np.float32)
            old_chunks_by_source.setdefault(chunk.source, []).append((chunk, vector))

        pending: dict[str, tuple[Document, list[Chunk], bool]] = {}
        for source in order:
            doc = by_source[source]
            fresh_chunks = chunk_documents([doc], chunk_size=self.chunk_size, overlap=self.chunk_overlap)
            if not fresh_chunks:
                raise RAGIndexError(f"文档（来源 {source}）切分后没有得到任何片段，无法加入索引")
            old_texts = [item[0].text for item in old_chunks_by_source.get(source, [])]
            unchanged = bool(old_texts) and old_texts == [chunk.text for chunk in fresh_chunks]
            pending[source] = (doc, fresh_chunks, unchanged)

        # 3) 组装"片段 + 向量"条目：None 表示需要新编码
        entries: list[tuple[Chunk, np.ndarray | None]] = []
        handled: set[str] = set()
        for index, chunk in enumerate(old_chunks):
            source = chunk.source
            if source not in pending:
                entries.append((chunk, old_embeddings[index]))
                continue
            if source in handled:
                continue
            handled.add(source)
            _, fresh_chunks, unchanged = pending[source]
            if unchanged:
                for old_chunk, old_vector in old_chunks_by_source.get(source, []):
                    entries.append((old_chunk, old_vector))
            else:
                for fresh_chunk in fresh_chunks:
                    entries.append((fresh_chunk, None))
        for source in order:
            if source in handled:
                continue
            handled.add(source)
            _, fresh_chunks, _ = pending[source]
            for fresh_chunk in fresh_chunks:
                entries.append((fresh_chunk, None))

        # 4) 只对新片段编码（未变化的来源完全不触碰 embedder）
        to_encode = [chunk for chunk, vector in entries if vector is None]
        encoded_matrix: np.ndarray = np.zeros((0, int(self.embedder.dim)), dtype=np.float32)
        if to_encode:
            raw = self.embedder.encode([chunk.text for chunk in to_encode])
            encoded_matrix = np.asarray(raw, dtype=np.float32)
            if encoded_matrix.ndim == 1:
                encoded_matrix = encoded_matrix.reshape(1, -1)
            if encoded_matrix.shape[0] != len(to_encode):
                raise RAGIndexError(
                    f"向量器返回的向量数量 ({encoded_matrix.shape[0]}) 与新增片段数量 ({len(to_encode)}) 不一致"
                )

        merged_chunks: list[Chunk] = []
        merged_vectors: list[np.ndarray] = []
        cursor = 0
        for chunk, vector in entries:
            merged_chunks.append(chunk)
            if vector is None:
                merged_vectors.append(encoded_matrix[cursor])
                cursor += 1
            else:
                merged_vectors.append(vector)

        if not merged_chunks:
            raise RAGIndexError("增量更新后索引中没有任何片段，请改用全量重建索引")

        # 5) 合并文档元信息（同 source 替换）
        merged_documents: list[Document] = []
        handled_docs: set[str] = set()
        for doc in self._documents:
            source = str(doc.source or "")
            if source not in pending:
                merged_documents.append(doc)
                continue
            if source in handled_docs:
                continue
            handled_docs.add(source)
            merged_documents.append(pending[source][0])
        for source in order:
            if source in handled_docs:
                continue
            handled_docs.add(source)
            merged_documents.append(pending[source][0])

        # 6) 重建检索器与统计
        self._documents = merged_documents
        self._chunks = merged_chunks
        self._rebuild_retrievers(merged_chunks, np.asarray(merged_vectors, dtype=np.float32))
        self._stats = self._build_stats()
        return self._stats

    def remove_source(self, source: str) -> IndexStats | None:
        """按来源删除该来源的全部片段、向量与文档元信息。

        Args:
            source: 来源路径或文件名（先精确匹配，再按 basename 归一化匹配）。

        Returns:
            删除后的统计信息；若删除后索引为空则重置管线并返回 None。

        Raises:
            RAGIndexError: 索引未构建，或未找到该来源。
        """
        if not self.is_ready:
            raise RAGIndexError("知识库尚未构建，无法删除来源")

        target = str(source or "").strip()
        known_sources = sorted({chunk.source for chunk in self._chunks})
        matched = ""
        if target and target in known_sources:
            matched = target
        elif target:
            target_name = _source_basename(target).lower()
            for candidate in known_sources:
                if _source_basename(candidate).lower() == target_name:
                    matched = candidate
                    break
        if not matched:
            raise RAGIndexError(f"未找到来源: {source}")

        keep_pairs: list[tuple[Chunk, np.ndarray]] = []
        old_embeddings = np.asarray(self._dense.embeddings if self._dense is not None else np.zeros((0, 0)), dtype=np.float32)
        for index, chunk in enumerate(self._chunks):
            if chunk.source == matched:
                continue
            keep_pairs.append((chunk, old_embeddings[index]))

        if not keep_pairs:
            self._reset_empty()
            return None

        kept_chunks = [chunk for chunk, _ in keep_pairs]
        kept_vectors = np.asarray([vector for _, vector in keep_pairs], dtype=np.float32)
        kept_documents = [doc for doc in self._documents if str(doc.source or "") != matched]

        self._documents = kept_documents
        self._chunks = kept_chunks
        self._rebuild_retrievers(kept_chunks, kept_vectors)
        self._stats = self._build_stats()
        return self._stats

    def list_sources(self) -> list[dict]:
        """列出当前索引的来源（来源、标题、片段数、字符数），按来源排序。"""
        if not self.is_ready:
            return []
        grouped: dict[str, dict] = {}
        for chunk in self._chunks:
            entry = grouped.get(chunk.source)
            if entry is None:
                entry = {
                    "source": chunk.source,
                    "title": chunk.title,
                    "num_chunks": 0,
                    "num_chars": 0,
                }
                grouped[chunk.source] = entry
            entry["num_chunks"] = int(entry["num_chunks"]) + 1
            entry["num_chars"] = int(entry["num_chars"]) + len(chunk.text)
        return [grouped[source] for source in sorted(grouped.keys())]

    # ------------------------------------------------------------------ 检索
    @staticmethod
    def _parse_rerank(rerank: str, use_mmr: bool) -> list[str]:
        """把重排参数解析成有序 token 列表（去重、校验）。

        Args:
            rerank: 形如 "none" / "lexical" / "mmr" / "lexical+mmr" 的字符串（也支持逗号分隔）。
            use_mmr: 旧参数；为 True 且链中没有 mmr 时自动追加 mmr。

        Returns:
            token 列表，元素取值只有 "lexical" / "mmr"。

        Raises:
            ValueError: 出现未知的重排 token。
        """
        raw = str(rerank if rerank is not None else "none").strip().lower()
        tokens: list[str] = []
        if raw and raw != "none":
            for piece in _RERANK_SPLIT_RE.split(raw):
                token = piece.strip().lower()
                if not token or token == "none":
                    continue
                if token not in VALID_RERANK_TOKENS:
                    raise ValueError(
                        f"不支持的重排策略: {token}，可选值为 none / lexical / mmr，可用 + 组合（如 lexical+mmr）"
                    )
                if token not in tokens:
                    tokens.append(token)
        if use_mmr and "mmr" not in tokens:
            tokens.append("mmr")
        return tokens

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        candidate_k: int | None = None,
        use_mmr: bool = False,
        mmr_lambda: float = 0.7,
        rerank: str = "none",
        rewrite_query: bool = False,
        history: Sequence[object] | None = None,
    ) -> list[RetrievedChunk]:
        """执行检索（可选查询改写、多查询融合与重排链）。

        Args:
            query: 查询语句；空串直接返回 []。
            top_k: 返回条数；<= 0 返回 []。
            mode: vector / bm25 / hybrid。
            candidate_k: 各路召回候选数，默认 max(top_k * 4, 20)。
            use_mmr: 是否做 MMR 多样性重排（等价于在重排链末尾追加 "mmr"）。
            mmr_lambda: MMR 相关性权重。
            rerank: 重排链，取值 "none" / "lexical" / "mmr" / "lexical+mmr"。
            rewrite_query: 是否启用查询改写（追问补全 + 别名扩展 + 多查询融合）。
            history: 历史问答记录（供追问补全使用）。

        Raises:
            RAGIndexError: 索引尚未构建。
            ValueError: mode 或 rerank 非法。
        """
        results, _, _ = self._search_internal(
            query,
            top_k=top_k,
            mode=mode,
            candidate_k=candidate_k,
            use_mmr=use_mmr,
            mmr_lambda=mmr_lambda,
            rerank=rerank,
            rewrite_query=rewrite_query,
            history=history,
        )
        return results

    def _search_internal(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        candidate_k: int | None = None,
        use_mmr: bool = False,
        mmr_lambda: float = 0.7,
        rerank: str = "none",
        rewrite_query: bool = False,
        history: Sequence[object] | None = None,
    ) -> tuple[list[RetrievedChunk], QueryPlan | None, list[str]]:
        """检索主流程，返回 (召回结果, 查询改写计划, 重排链)。"""
        if not self.is_ready:
            raise RAGIndexError("知识库尚未构建，请先构建知识库索引")
        if mode not in VALID_MODES:
            raise ValueError(f"不支持的检索模式: {mode}，可选值为 {VALID_MODES}")

        chain = self._parse_rerank(rerank, use_mmr)

        top_k = int(top_k)
        if top_k <= 0:
            return [], None, chain
        query_text = (query or "").strip()
        if not query_text:
            return [], None, chain

        plan: QueryPlan | None = None
        effective_query = query_text
        if rewrite_query:
            plan = QueryRewriter().rewrite(query_text, history)
            if plan.rewritten:
                effective_query = plan.rewritten

        k_candidate = int(candidate_k) if candidate_k is not None else max(top_k * 4, 20)
        k_candidate = max(k_candidate, top_k)

        expanded = list(plan.expanded_queries) if plan is not None else []
        if len(expanded) > 1:
            results = self._search_multiquery(expanded, plan, mode, k_candidate, top_k)
        elif mode == "vector":
            results = self._search_vector(effective_query, top_k)
        elif mode == "bm25":
            results = self._search_bm25(effective_query, top_k)
        else:
            results = self._search_hybrid(effective_query, top_k, k_candidate)

        for token in chain:
            if not results:
                break
            if token == "lexical":
                results = LexicalReranker().rerank(effective_query, results, top_k)
            elif token == "mmr":
                results = self._rerank_mmr(effective_query, results, top_k, mmr_lambda)
        return results, plan, chain

    def _search_vector(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """纯向量检索。"""
        assert self._dense is not None
        results: list[RetrievedChunk] = []
        for rank, (index, score) in enumerate(self._dense.search(query, top_k), start=1):
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[index],
                    score=float(score),
                    rank=rank,
                    vector_score=float(score),
                    bm25_score=None,
                    retriever="vector",
                )
            )
        return results

    def _search_bm25(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """纯 BM25 检索。"""
        assert self._bm25 is not None
        results: list[RetrievedChunk] = []
        for rank, (index, score) in enumerate(self._bm25.search(query, top_k), start=1):
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[index],
                    score=float(score),
                    rank=rank,
                    vector_score=None,
                    bm25_score=float(score),
                    retriever="bm25",
                )
            )
        return results

    def _search_hybrid(self, query: str, top_k: int, candidate_k: int) -> list[RetrievedChunk]:
        """混合检索：向量 + BM25 各自召回，再用 RRF 融合排名。"""
        assert self._dense is not None and self._bm25 is not None
        dense_hits = self._dense.search(query, candidate_k)
        bm25_hits = self._bm25.search(query, candidate_k)
        fused = reciprocal_rank_fusion([dense_hits, bm25_hits], k=RRF_K, top_k=top_k)

        # 为了回填两路原始分数（便于白盒展示），这里取全量分数数组做映射
        dense_scores = self._dense.score_all(query)
        bm25_scores = self._bm25.get_scores(query)

        results: list[RetrievedChunk] = []
        for rank, (index, score) in enumerate(fused, start=1):
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[index],
                    score=float(score),
                    rank=rank,
                    vector_score=float(dense_scores[index]) if index < dense_scores.shape[0] else None,
                    bm25_score=float(bm25_scores[index]) if index < bm25_scores.shape[0] else None,
                    retriever="hybrid",
                )
            )
        return results

    def _search_multiquery(
        self,
        queries: Sequence[str],
        plan: QueryPlan | None,
        mode: str,
        candidate_k: int,
        top_k: int,
    ) -> list[RetrievedChunk]:
        """多查询检索：每条变体查询各召回一次，再用 RRF 融合成一个排名。

        RRF 只看排名不看原始分数，因此向量分与 BM25 分无需归一化即可融合。
        """
        assert self._dense is not None and self._bm25 is not None
        per_query_lists: list[list[tuple[int, float]]] = []
        for variant in queries:
            text = str(variant or "").strip()
            if not text:
                continue
            if mode == "vector":
                hits = self._dense.search(text, candidate_k)
            elif mode == "bm25":
                hits = self._bm25.search(text, candidate_k)
            else:
                dense_hits = self._dense.search(text, candidate_k)
                bm25_hits = self._bm25.search(text, candidate_k)
                hits = reciprocal_rank_fusion([dense_hits, bm25_hits], k=RRF_K, top_k=candidate_k)
            if hits:
                per_query_lists.append(hits)
        if not per_query_lists:
            return []

        fused = reciprocal_rank_fusion(per_query_lists, k=RRF_K, top_k=top_k)
        anchor_query = plan.rewritten if plan is not None and plan.rewritten else str(queries[0] if queries else "")
        dense_scores = self._dense.score_all(anchor_query)
        bm25_scores = self._bm25.get_scores(anchor_query)

        results: list[RetrievedChunk] = []
        for rank, (index, score) in enumerate(fused, start=1):
            vector_score: float | None = None
            bm25_score: float | None = None
            if mode in ("vector", "hybrid") and index < dense_scores.shape[0]:
                vector_score = float(dense_scores[index])
            if mode in ("bm25", "hybrid") and index < bm25_scores.shape[0]:
                bm25_score = float(bm25_scores[index])
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[index],
                    score=float(score),
                    rank=rank,
                    vector_score=vector_score,
                    bm25_score=bm25_score,
                    retriever=f"{mode}+multiquery",
                )
            )
        return results

    def _rerank_mmr(
        self,
        query: str,
        results: Sequence[RetrievedChunk],
        top_k: int,
        mmr_lambda: float,
    ) -> list[RetrievedChunk]:
        """在候选集上用 MMR 重排，分数沿用原检索分数，仅重排名次。"""
        assert self._dense is not None
        indices: list[int] = []
        aligned_items: list[RetrievedChunk] = []
        for item in results:
            index = self._chunk_index.get(item.chunk.chunk_id)
            if index is not None:
                indices.append(index)
                aligned_items.append(item)
        if not indices:
            return list(results)

        candidate_vecs = self._dense.embeddings[indices]
        # 与 indices 严格对齐（旧版直接切片 results 会在个别片段缺失下标时错位）
        candidate_scores = [float(item.score) for item in aligned_items]
        query_vec = self._dense.encode_query(query)
        selected = mmr_select(
            query_vec,
            candidate_vecs,
            indices,
            candidate_scores,
            top_k=top_k,
            lambda_param=mmr_lambda,
        )

        by_index = {index: item for index, item in zip(indices, aligned_items)}
        reranked: list[RetrievedChunk] = []
        for rank, index in enumerate(selected, start=1):
            original = by_index.get(index)
            if original is None:
                continue
            reranked.append(
                RetrievedChunk(
                    chunk=original.chunk,
                    score=original.score,
                    rank=rank,
                    vector_score=original.vector_score,
                    bm25_score=original.bm25_score,
                    retriever=original.retriever,
                    rerank_score=original.rerank_score,
                    rerank_detail=dict(original.rerank_detail),
                )
            )
        return reranked

    # ------------------------------------------------------------------ 生成
    def answer(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        generator: object | None = None,
        use_mmr: bool = False,
        mmr_lambda: float = 0.7,
        rerank: str = "none",
        rewrite_query: bool = False,
        history: Sequence[object] | None = None,
    ) -> AnswerResult:
        """检索 + 组装 Prompt + 生成回答 + 引用校验，返回完整结果（含 Prompt 与证据）。"""
        start = time.perf_counter()
        contexts, plan, chain = self._search_internal(
            query,
            top_k=top_k,
            mode=mode,
            use_mmr=use_mmr,
            mmr_lambda=mmr_lambda,
            rerank=rerank,
            rewrite_query=rewrite_query,
            history=history,
        )
        # 追问补全后的问题更适合做抽取与回答（AnswerResult.question 仍保留用户原始输入）
        effective_question = plan.rewritten if plan is not None and plan.rewritten else str(query or "")
        system_prompt, user_prompt = build_prompt(effective_question, contexts)

        active_generator = generator if generator is not None else ExtractiveGenerator()
        used_fallback = False
        warning = ""
        try:
            generated = active_generator.generate(effective_question, contexts)  # type: ignore[attr-defined]
            answer_text = str(generated.text)
            generator_name = str(generated.generator_name)
        except GeneratorError as exc:
            warning = f"大模型生成失败，已自动回退为离线抽取式回答：{exc}"
            fallback = ExtractiveGenerator()
            generated = fallback.generate(effective_question, contexts)
            answer_text = str(generated.text)
            generator_name = str(generated.generator_name)
            used_fallback = True
        except Exception as exc:  # noqa: BLE001 - 兜底保护，任何生成器异常都不应让界面崩溃
            warning = f"生成器内部异常（{type(exc).__name__}），已自动回退为离线抽取式回答：{exc}"
            fallback = ExtractiveGenerator()
            generated = fallback.generate(effective_question, contexts)
            answer_text = str(generated.text)
            generator_name = str(generated.generator_name)
            used_fallback = True

        citation_report = check_citations(answer_text, len(contexts))
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return AnswerResult(
            question=query,
            answer=answer_text,
            generator_name=generator_name,
            used_fallback=used_fallback,
            warning=warning,
            contexts=contexts,
            mode=mode,
            use_mmr=("mmr" in chain),
            elapsed_ms=elapsed_ms,
            prompt_system=system_prompt,
            prompt_user=user_prompt,
            query_plan=plan,
            citation_report=citation_report,
            rerank="+".join(chain) if chain else "none",
        )

    # ------------------------------------------------------------------ 持久化
    def save(self, index_dir: str | Path = DEFAULT_INDEX_DIR) -> str:
        """把索引落盘为 chunks.json / embeddings.npy / meta.json，返回目录路径。"""
        if not self.is_ready or self._dense is None:
            raise RAGIndexError("知识库尚未构建，无法保存索引")

        target = Path(index_dir)
        target.mkdir(parents=True, exist_ok=True)

        chunks_payload = [chunk.to_dict() for chunk in self._chunks]
        (target / "chunks.json").write_text(
            json.dumps(chunks_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        np.save(target / "embeddings.npy", np.asarray(self._dense.embeddings, dtype=np.float32))

        stats = self._stats
        meta = {
            "embedder_name": str(self.embedder.name),
            "embed_dim": int(self.embedder.dim),
            "chunk_size": int(self.chunk_size),
            "chunk_overlap": int(self.chunk_overlap),
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "num_docs": int(stats.num_docs) if stats else len(self._documents),
            "num_chunks": len(self._chunks),
            "sources": list(stats.sources) if stats else sorted({c.source for c in self._chunks}),
            "docs": [
                {"doc_id": doc.doc_id, "title": doc.title, "source": doc.source}
                for doc in self._documents
            ],
        }
        (target / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return str(target)

    @classmethod
    def load(
        cls,
        index_dir: str | Path = DEFAULT_INDEX_DIR,
        embedder: BaseEmbedder | None = None,
    ) -> "RAGPipeline":
        """从磁盘加载索引，不重新编码（直接复用 embeddings.npy）。

        Args:
            index_dir: 索引目录。
            embedder: 向量器；None 时仅支持 `hashing:` 索引（按 meta 的维度重建）。

        Raises:
            RAGIndexError: 文件缺失/损坏、片段与向量不匹配、向量器不一致。
        """
        base = Path(index_dir)
        chunks_path = base / "chunks.json"
        embeddings_path = base / "embeddings.npy"
        meta_path = base / "meta.json"
        for path in (chunks_path, embeddings_path, meta_path):
            if not path.exists():
                raise RAGIndexError(f"索引文件缺失: {path.as_posix()}，请重新构建知识库索引")

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            chunks_raw = json.loads(chunks_path.read_text(encoding="utf-8"))
            embeddings = np.load(embeddings_path).astype(np.float32)
        except Exception as exc:  # noqa: BLE001 - JSON / npy 解析异常类型不统一
            raise RAGIndexError(f"索引文件损坏，无法加载: {exc}") from exc

        if not isinstance(meta, dict) or not isinstance(chunks_raw, list):
            raise RAGIndexError("索引文件格式不正确：meta.json 应为对象，chunks.json 应为数组")

        try:
            chunks = [Chunk.from_dict(item) for item in chunks_raw]
        except (ValueError, TypeError, KeyError) as exc:
            raise RAGIndexError(f"索引片段格式不正确: {exc}") from exc
        if not chunks:
            raise RAGIndexError("索引中没有片段，请重新构建知识库索引")

        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            raise RAGIndexError("向量矩阵与片段数量不匹配，请重新构建知识库索引")

        embedder_name = str(meta.get("embedder_name", ""))
        embed_dim = int(meta.get("embed_dim", embeddings.shape[1]))
        if embed_dim != int(embeddings.shape[1]):
            raise RAGIndexError("meta 中的向量维度与 embeddings.npy 不一致，请重新构建知识库索引")

        if embedder is None:
            if embedder_name.startswith("hashing:"):
                embedder = HashingEmbedder(dim=embed_dim)
            else:
                raise RAGIndexError(
                    "该索引由双塔模型向量器构建，加载时需要传入当前模型对应的 embedder"
                )

        if embedder.name != embedder_name or int(embedder.dim) != embed_dim:
            raise RAGIndexError(
                f"向量器与索引不一致：索引使用 {embedder_name}(dim={embed_dim})，"
                f"当前向量器为 {embedder.name}(dim={int(embedder.dim)})，请重建索引"
            )

        pipeline = cls(
            embedder=embedder,
            chunk_size=int(meta.get("chunk_size", 400)),
            chunk_overlap=int(meta.get("chunk_overlap", 80)),
        )

        dense = DenseRetriever(embedder)
        dense.fit(chunks, embeddings=embeddings)
        bm25 = BM25Retriever()
        bm25.fit(chunks)

        documents: list[Document] = []
        for item in meta.get("docs", []) or []:
            if not isinstance(item, dict):
                continue
            documents.append(
                Document(
                    doc_id=str(item.get("doc_id", "")),
                    title=str(item.get("title", "")),
                    source=str(item.get("source", "")),
                    text="",
                )
            )

        pipeline._documents = documents
        pipeline._chunks = chunks
        pipeline._dense = dense
        pipeline._bm25 = bm25
        pipeline._chunk_index = {chunk.chunk_id: index for index, chunk in enumerate(chunks)}
        pipeline._stats = IndexStats(
            num_docs=int(meta.get("num_docs", len(documents))),
            num_chunks=len(chunks),
            embedder_name=embedder_name,
            embed_dim=embed_dim,
            chunk_size=pipeline.chunk_size,
            chunk_overlap=pipeline.chunk_overlap,
            sources=list(meta.get("sources", []) or []),
        )
        return pipeline
