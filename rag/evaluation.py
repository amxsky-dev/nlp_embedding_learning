"""检索质量评测模块：Hit@K / MRR / nDCG@K。

指标定义（本模块采用二值相关性：片段是否相关由 `is_relevant` 判定）：

- **Hit@K**：Top-K 中是否至少有一个相关片段，是记 1，否则 0。数据集平均即命中率。
- **MRR (Mean Reciprocal Rank)**：首个相关片段排名的倒数，未命中记 0。
      RR = 1 / rank_first_relevant
- **nDCG@K**：
      DCG@K  = sum_{i=1..K} rel_i / log2(i + 1)
      IDCG@K = sum_{i=1..R} 1 / log2(i + 1)，R 为 Top-K 内实际召回的相关片段数
      nDCG@K = DCG@K / IDCG@K（无相关片段时记 0）
  说明：IDCG 以"本次 Top-K 内已经召回的相关片段数 R"为理想排序上限，
  因此 nDCG 反映的是"已召回的相关片段有没有被排到前面"，是检索评测中常见的近似做法；
  若完全未命中，则 nDCG = 0。

本模块不 import streamlit / torch。
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from .chunker import Chunk
from .retrievers import RetrievedChunk


@dataclass
class EvalItem:
    """一道评测题。"""

    question: str
    expected_sources: list[str]
    expected_keywords: list[str] = field(default_factory=list)
    note: str = ""


@dataclass
class EvalReport:
    """一次评测的报告。"""

    mode: str
    top_k: int
    num_questions: int
    hit_rate: float
    mrr: float
    ndcg: float
    avg_latency_ms: float
    per_question: list[dict] = field(default_factory=list)

    def to_rows(self) -> list[dict]:
        """转换为适合表格展示的行（中文表头）。"""
        rows: list[dict] = []
        for item in self.per_question:
            first_hit_rank = item.get("first_hit_rank")
            rows.append(
                {
                    "问题": item.get("question", ""),
                    "是否命中": "命中" if item.get("hit") else "未命中",
                    "首个命中排名": str(first_hit_rank) if first_hit_rank else "-",
                    "倒数排名": round(float(item.get("reciprocal_rank", 0.0)), 4),
                    "nDCG": round(float(item.get("ndcg", 0.0)), 4),
                    "召回来源": "、".join(item.get("retrieved_sources", [])) or "-",
                }
            )
        return rows


def load_eval_set(path: str | Path) -> list[EvalItem]:
    """读取 JSON 评测集。

    Args:
        path: JSON 文件路径，内容为评测题对象数组。

    Returns:
        EvalItem 列表。

    Raises:
        FileNotFoundError: 文件不存在。
        ValueError: 文件内容不是数组，或某题缺少 question / expected_sources。
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"评测集文件不存在: {file_path.as_posix()}")

    raw = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("评测集必须是 JSON 数组，每一项为一道评测题对象")

    items: list[EvalItem] = []
    for position, entry in enumerate(raw, start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"第 {position} 条评测题格式不正确，应为 JSON 对象")
        question = str(entry.get("question", "")).strip()
        if not question:
            raise ValueError(f"第 {position} 条评测题缺少 question 字段（或为空）")

        sources_raw = entry.get("expected_sources", [])
        if isinstance(sources_raw, str):
            sources_raw = [sources_raw]
        sources = [str(item).strip() for item in (sources_raw or []) if str(item).strip()]
        if not sources:
            raise ValueError(f"第 {position} 条评测题缺少 expected_sources 字段（或为空）")

        keywords_raw = entry.get("expected_keywords", [])
        if isinstance(keywords_raw, str):
            keywords_raw = [keywords_raw]
        keywords = [str(item).strip() for item in (keywords_raw or []) if str(item).strip()]

        items.append(
            EvalItem(
                question=question,
                expected_sources=sources,
                expected_keywords=keywords,
                note=str(entry.get("note", "")),
            )
        )
    return items


def _basename(source: str) -> str:
    """归一化来源路径的文件名部分（同时兼容 / 与 \\ 分隔符）。"""
    normalized = str(source or "").replace("\\", "/")
    return Path(normalized).name


def is_relevant(chunk: Chunk, item: EvalItem) -> bool:
    """判定片段是否与评测题相关。

    规则：
    1. 片段来源的文件名必须命中 `expected_sources`（按 basename 比较，忽略目录差异）；
    2. 若 `expected_keywords` 非空，片段正文需至少包含其中一个关键词（不区分大小写）。
    """
    if chunk is None or item is None:
        return False
    if _basename(chunk.source) not in {_basename(source) for source in item.expected_sources}:
        return False
    if not item.expected_keywords:
        return True
    text = (chunk.text or "").lower()
    return any(keyword.lower() in text for keyword in item.expected_keywords)


def evaluate_retrieval(
    pipeline: object,
    items: Sequence[EvalItem],
    top_k: int = 5,
    mode: str = "hybrid",
    use_mmr: bool = False,
    rerank: str = "none",
    rewrite_query: bool = False,
) -> EvalReport:
    """对一组评测题执行检索评测。

    Args:
        pipeline: 具备 `search(query, top_k, mode, use_mmr, rerank, rewrite_query)` 方法的 RAGPipeline。
        items: 评测题列表；为空时返回全 0 指标（不做除法）。
        top_k: 评测截断位置。
        mode: 检索模式。
        use_mmr: 是否启用 MMR 重排。
        rerank: 重排链（"none" / "lexical" / "mmr" / "lexical+mmr"）。
        rewrite_query: 是否启用查询改写（追问补全 + 别名扩展 + 多查询融合）。

    Returns:
        EvalReport。
    """
    eval_items = list(items or [])
    k = int(top_k)
    per_question: list[dict] = []
    hit_sum = 0.0
    rr_sum = 0.0
    ndcg_sum = 0.0
    latencies: list[float] = []

    # 仅在显式启用新能力时才透传新参数，保持对只实现旧签名的管线对象兼容
    extra_kwargs: dict[str, object] = {}
    if str(rerank if rerank is not None else "none").strip().lower() not in ("", "none"):
        extra_kwargs["rerank"] = rerank
    if rewrite_query:
        extra_kwargs["rewrite_query"] = True

    for item in eval_items:
        start = time.perf_counter()
        results: list[RetrievedChunk] = pipeline.search(  # type: ignore[attr-defined]
            item.question,
            top_k=k,
            mode=mode,
            use_mmr=use_mmr,
            **extra_kwargs,
        )
        latencies.append((time.perf_counter() - start) * 1000.0)

        relevances = [1 if is_relevant(result.chunk, item) else 0 for result in results]
        first_hit_rank: int | None = None
        for rank, flag in enumerate(relevances, start=1):
            if flag:
                first_hit_rank = rank
                break

        hit = 1.0 if first_hit_rank is not None else 0.0
        reciprocal_rank = (1.0 / first_hit_rank) if first_hit_rank else 0.0

        dcg = 0.0
        for rank, flag in enumerate(relevances, start=1):
            if flag:
                dcg += 1.0 / math.log2(rank + 1)
        num_relevant = sum(relevances)
        idcg = sum(1.0 / math.log2(rank + 2) for rank in range(min(num_relevant, k)))
        ndcg = (dcg / idcg) if idcg > 0 else 0.0

        hit_sum += hit
        rr_sum += reciprocal_rank
        ndcg_sum += ndcg

        per_question.append(
            {
                "question": item.question,
                "hit": bool(hit),
                "first_hit_rank": first_hit_rank,
                "reciprocal_rank": reciprocal_rank,
                "ndcg": ndcg,
                "retrieved_sources": [_basename(result.chunk.source) for result in results],
            }
        )

    count = len(eval_items)
    return EvalReport(
        mode=mode,
        top_k=k,
        num_questions=count,
        hit_rate=(hit_sum / count) if count else 0.0,
        mrr=(rr_sum / count) if count else 0.0,
        ndcg=(ndcg_sum / count) if count else 0.0,
        avg_latency_ms=(sum(latencies) / count) if count else 0.0,
        per_question=per_question,
    )


def evaluate_modes(
    pipeline: object,
    items: Sequence[EvalItem],
    top_k: int = 5,
    modes: Sequence[str] = ("vector", "bm25", "hybrid"),
    use_mmr: bool = False,
    rerank: str = "none",
    rewrite_query: bool = False,
) -> dict[str, EvalReport]:
    """对多种检索模式分别评测，返回 {mode: EvalReport}。"""
    reports: dict[str, EvalReport] = {}
    for mode in modes:
        reports[str(mode)] = evaluate_retrieval(
            pipeline,
            items,
            top_k=top_k,
            mode=str(mode),
            use_mmr=use_mmr,
            rerank=rerank,
            rewrite_query=rewrite_query,
        )
    return reports


def evaluate_strategies(
    pipeline: object,
    items: Sequence[EvalItem],
    top_k: int = 5,
) -> dict[str, EvalReport]:
    """对比 4 种"增强策略"的检索质量，返回按顺序排列的 {策略名: EvalReport}。

    策略（都用 hybrid 作为底座，变量只有一个，便于归因）：
    1. `hybrid`：基线；
    2. `hybrid+rewrite`：加查询改写（追问补全 + 别名扩展 + 多查询 RRF 融合）；
    3. `hybrid+lexical`：加词面相关性重排（Lexical Reranker）；
    4. `hybrid+rewrite+lexical`：两者叠加。
    """
    strategies: tuple[tuple[str, str, bool], ...] = (
        ("hybrid", "none", False),
        ("hybrid+rewrite", "none", True),
        ("hybrid+lexical", "lexical", False),
        ("hybrid+rewrite+lexical", "lexical", True),
    )
    reports: dict[str, EvalReport] = {}
    for name, rerank, rewrite_query in strategies:
        reports[name] = evaluate_retrieval(
            pipeline,
            items,
            top_k=top_k,
            mode="hybrid",
            rerank=rerank,
            rewrite_query=rewrite_query,
        )
    return reports


@dataclass
class AnswerEvalReport:
    """回答级评测报告：不只看检索，还看回答本身"有没有答到点、能不能溯源"。"""

    mode: str
    top_k: int
    num_questions: int
    keyword_hit_rate: float
    citation_valid_rate: float
    retrieval_hit_rate: float
    avg_latency_ms: float
    per_question: list[dict] = field(default_factory=list)

    def to_rows(self) -> list[dict]:
        """转换为适合表格展示的行（中文表头）。"""
        rows: list[dict] = []
        for item in self.per_question:
            cited = item.get("cited_indices", []) or []
            invalid = item.get("invalid_indices", []) or []
            answer_text = str(item.get("answer", "")).replace("\n", " ").strip()
            rows.append(
                {
                    "问题": item.get("question", ""),
                    "关键词命中": "命中" if item.get("keyword_hit") else "未命中",
                    "引用有效": "有效" if item.get("citation_valid") else "无效",
                    "检索命中": "命中" if item.get("retrieval_hit") else "未命中",
                    "引用编号": "".join(f"[{index}]" for index in cited) if cited else "-",
                    "无效引用": "".join(f"[{index}]" for index in invalid) if invalid else "-",
                    "回答预览": answer_text[:120],
                }
            )
        return rows


def evaluate_answers(
    pipeline: object,
    items: Sequence[EvalItem],
    top_k: int = 5,
    mode: str = "hybrid",
    rerank: str = "none",
    rewrite_query: bool = False,
    generator: object | None = None,
) -> AnswerEvalReport:
    """回答级评测：逐题调用 `pipeline.answer(...)`，统计三个"端到端"指标。

    指标定义：
    - **关键词命中率**：`expected_keywords` 为空视为命中；否则任一关键词（不区分大小写）
      出现在回答文本中即命中，衡量"回答有没有答到点"；
    - **引用有效率**：回答带引用且引用编号全部落在 `1..len(contexts)` 区间内，
      衡量"回答能不能逐条溯源"；
    - **检索命中率**：召回的 Top-K 里至少有一条片段满足 `is_relevant`（来源 + 关键词），
      用来区分"检索没找到"与"生成没写好"。
    """
    eval_items = list(items or [])
    k = int(top_k)
    per_question: list[dict] = []
    keyword_hits = 0.0
    citation_valids = 0.0
    retrieval_hits = 0.0
    latencies: list[float] = []

    for item in eval_items:
        result = pipeline.answer(  # type: ignore[attr-defined]
            item.question,
            top_k=k,
            mode=mode,
            generator=generator,
            rerank=rerank,
            rewrite_query=rewrite_query,
        )
        answer_text = str(getattr(result, "answer", "") or "")
        contexts = list(getattr(result, "contexts", []) or [])
        report = getattr(result, "citation_report", None)

        keywords = [str(keyword) for keyword in (item.expected_keywords or []) if str(keyword).strip()]
        if not keywords:
            keyword_hit = True
        else:
            lowered_answer = answer_text.lower()
            keyword_hit = any(keyword.lower() in lowered_answer for keyword in keywords)

        citation_valid = bool(report is not None and report.valid and report.has_citations)
        retrieval_hit = any(is_relevant(context.chunk, item) for context in contexts)

        keyword_hits += 1.0 if keyword_hit else 0.0
        citation_valids += 1.0 if citation_valid else 0.0
        retrieval_hits += 1.0 if retrieval_hit else 0.0
        latencies.append(float(getattr(result, "elapsed_ms", 0.0) or 0.0))

        per_question.append(
            {
                "question": item.question,
                "answer": answer_text,
                "keyword_hit": bool(keyword_hit),
                "citation_valid": bool(citation_valid),
                "retrieval_hit": bool(retrieval_hit),
                "cited_indices": list(getattr(report, "cited_indices", []) or []) if report is not None else [],
                "invalid_indices": list(getattr(report, "invalid_indices", []) or []) if report is not None else [],
                "elapsed_ms": float(getattr(result, "elapsed_ms", 0.0) or 0.0),
            }
        )

    count = len(eval_items)
    return AnswerEvalReport(
        mode=mode,
        top_k=k,
        num_questions=count,
        keyword_hit_rate=(keyword_hits / count) if count else 0.0,
        citation_valid_rate=(citation_valids / count) if count else 0.0,
        retrieval_hit_rate=(retrieval_hits / count) if count else 0.0,
        avg_latency_ms=(sum(latencies) / count) if count else 0.0,
        per_question=per_question,
    )
