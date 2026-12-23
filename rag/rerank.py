"""词面相关性重排（Lexical Reranker）：可解释的规则式重排。

为什么需要它：向量检索与 BM25 都可能把"语义相近但没回答到点上"的片段排到前面，
而问答场景里"问题关键词是否真的落在片段里、是否落在标题/章节里、是否成短语出现"
是极强的相关性信号。这里用 4 个可解释分量做线性加权，既能提指标，又能白盒打印。

打分公式（默认权重下和为 1）：

    final = w_coverage * coverage + w_title * title_hit + w_phrase * phrase_hit + w_base * base_norm

- `coverage`   ：问题关键词被片段（正文 + 标题 + 章节）覆盖的比例，衡量"有没有说到"；
- `title_hit`  ：问题关键词出现在片段标题/章节里的比例，衡量"是不是这段的主题"；
- `phrase_hit` ：相邻两个关键词拼接后作为子串出现在正文里（0/1），衡量"是不是原话/短语"；
- `base_norm`  ：原始检索分（向量分 / BM25 分 / RRF 分）在当前候选集内 min-max 归一化后的值，
                 保留底层检索器的排序信号（权重最低，只做"微调"）。

本模块不 import streamlit / torch。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .chunker import Chunk
from .query import STOPWORDS, extract_keywords
from .retrievers import RetrievedChunk, tokenize


@dataclass
class LexicalRerankWeights:
    """词面重排的线性权重（默认和为 1，可在调参/测试时覆盖）。"""

    coverage: float = 0.55
    title: float = 0.15
    phrase: float = 0.15
    base: float = 0.15


class LexicalReranker:
    """词面相关性重排器：对候选片段重新打分并重排名次。"""

    def __init__(self, weights: LexicalRerankWeights | None = None) -> None:
        self.weights: LexicalRerankWeights = weights if weights is not None else LexicalRerankWeights()

    def _query_keywords(self, query: str) -> list[str]:
        """抽取问题关键词；抽不到时退回"分词去停用词"的保底方案。"""
        keywords = extract_keywords(query, top_n=10)
        if keywords:
            return keywords
        fallback: list[str] = []
        seen: set[str] = set()
        for token in tokenize(query):
            if token in STOPWORDS or token in seen:
                continue
            seen.add(token)
            fallback.append(token)
        return fallback[:10]

    def score(self, query: str, chunk: Chunk, base_norm: float) -> tuple[float, dict[str, float]]:
        """对单个片段打分。

        Args:
            query: 生效的查询（可能已经过追问补全）。
            chunk: 候选片段。
            base_norm: 原始检索分在候选集内 min-max 归一化后的值（0~1）。

        Returns:
            (最终分数, 各分量明细)。
        """
        weights = self.weights
        base_value = float(base_norm)
        keywords = self._query_keywords(query)
        keyword_set = set(keywords)

        chunk_tokens = set(tokenize(f"{chunk.text} {chunk.title} {chunk.section}"))
        if keyword_set:
            coverage = len(keyword_set & chunk_tokens) / len(keyword_set)
        else:
            coverage = 0.0

        heading_text = f"{chunk.title} {chunk.section}".strip()
        heading_tokens = set(tokenize(heading_text)) if heading_text else set()
        if keyword_set and heading_tokens:
            title_hit = len(keyword_set & heading_tokens) / len(keyword_set)
        else:
            title_hit = 0.0

        phrase_hit = 0.0
        if len(keywords) >= 2:
            body = (chunk.text or "").lower()
            for index in range(len(keywords) - 1):
                phrase = f"{keywords[index]}{keywords[index + 1]}"
                if phrase and phrase in body:
                    phrase_hit = 1.0
                    break

        final = (
            float(weights.coverage) * coverage
            + float(weights.title) * title_hit
            + float(weights.phrase) * phrase_hit
            + float(weights.base) * base_value
        )
        detail: dict[str, float] = {
            "coverage": float(coverage),
            "title_hit": float(title_hit),
            "phrase_hit": float(phrase_hit),
            "base_norm": base_value,
            "final": float(final),
        }
        return float(final), detail

    def rerank(
        self,
        query: str,
        results: Sequence[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """重排候选集并返回新的 `RetrievedChunk` 列表（不修改入参对象）。

        Args:
            query: 生效的查询。
            results: 候选召回结果（按原始排名给出）。
            top_k: 最多返回多少条；<= 0 返回空列表。

        Returns:
            重新编号（rank 从 1 开始）的候选列表，`rerank_score` / `rerank_detail` 已填充，
            原始 `score` / `vector_score` / `bm25_score` / `retriever` 原样保留。
        """
        items = list(results or [])
        limit = int(top_k)
        if not items or limit <= 0:
            return []

        raw_scores = [float(item.score) for item in items]
        lowest = min(raw_scores)
        highest = max(raw_scores)
        if highest == lowest:
            base_norms = [1.0 if highest > 0 else 0.0 for _ in raw_scores]
        else:
            base_norms = [(value - lowest) / (highest - lowest) for value in raw_scores]

        scored: list[tuple[float, int, dict[str, float], RetrievedChunk]] = []
        for position, (item, base_norm) in enumerate(zip(items, base_norms)):
            final, detail = self.score(query, item.chunk, base_norm)
            scored.append((final, position, detail, item))
        scored.sort(key=lambda entry: (-entry[0], entry[1]))

        reranked: list[RetrievedChunk] = []
        for rank, (final, _, detail, item) in enumerate(scored[:limit], start=1):
            reranked.append(
                RetrievedChunk(
                    chunk=item.chunk,
                    score=float(item.score),
                    rank=rank,
                    vector_score=item.vector_score,
                    bm25_score=item.bm25_score,
                    retriever=item.retriever,
                    rerank_score=float(final),
                    rerank_detail=dict(detail),
                )
            )
        return reranked
