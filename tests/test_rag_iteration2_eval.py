"""evaluation 迭代二测试：增强策略对比、回答级评测与参数透传。

覆盖范围：
1. `evaluate_retrieval` / `evaluate_modes` 对 `rerank` / `rewrite_query` 的透传（含对旧 stub 的兼容）；
2. `evaluate_strategies`：4 个策略键与顺序、调用参数、与单独调用 `evaluate_retrieval` 指标一致；
3. `evaluate_answers`：空评测集不除零、三个指标的口径（可控 stub）、`to_rows` 中文列；
4. 真实内置知识库（6 篇文档 / 16 道题）上的端到端指标验收。
"""

from __future__ import annotations

import pytest

from rag.chunker import Chunk, load_documents_from_dir
from rag.citation import check_citations
from rag.embedders import HashingEmbedder
from rag.evaluation import (
    AnswerEvalReport,
    EvalItem,
    evaluate_answers,
    evaluate_modes,
    evaluate_retrieval,
    evaluate_strategies,
    load_eval_set,
)
from rag.pipeline import AnswerResult, RAGPipeline
from rag.retrievers import RetrievedChunk

STRATEGY_KEYS = ["hybrid", "hybrid+rewrite", "hybrid+lexical", "hybrid+rewrite+lexical"]


def _chunk(index: int, source: str = "kb/rag.md", text: str = "RAG 可以减少大模型幻觉") -> Chunk:
    """构造一个片段。"""
    return Chunk(
        chunk_id=f"doc::chunk-{index:03d}",
        doc_id="doc",
        title="知识库",
        source=source,
        section="",
        position=index,
        text=text,
    )


def _hit(index: int, rank: int = 1, source: str = "kb/rag.md", text: str = "RAG 可以减少大模型幻觉") -> RetrievedChunk:
    """构造一条召回结果。"""
    return RetrievedChunk(chunk=_chunk(index, source, text), score=1.0 / rank, rank=rank, retriever="hybrid")


def _item(question: str, keywords: list[str] | None = None) -> EvalItem:
    """构造一道考察 rag.md 的评测题。"""
    return EvalItem(
        question=question,
        expected_sources=["rag.md"],
        expected_keywords=["幻觉"] if keywords is None else keywords,
    )


class _LegacyStubPipeline:
    """只实现迭代一签名的假管线（用于验证 evaluate_* 的向后兼容）。"""

    def __init__(self, results_by_question: dict[str, list[RetrievedChunk]]) -> None:
        self._results = results_by_question

    def search(self, query, top_k=5, mode="hybrid", use_mmr=False):
        """按问题返回预置结果。"""
        return list(self._results.get(query, []))[:top_k]


class _RecordingPipeline:
    """记录每次 search 调用参数的假管线。"""

    def __init__(self, results_by_question: dict[str, list[RetrievedChunk]] | None = None) -> None:
        self._results = results_by_question or {}
        self.calls: list[dict] = []

    def search(self, query, top_k=5, mode="hybrid", use_mmr=False, **kwargs):
        """记录调用参数并返回预置结果。"""
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
                "mode": mode,
                "use_mmr": use_mmr,
                "kwargs": dict(kwargs),
            }
        )
        return list(self._results.get(query, []))[:top_k]


class _AnswerStubPipeline:
    """按问题返回预置 AnswerResult 的假管线，用于精确校验回答级指标口径。"""

    def __init__(self, results_by_question: dict[str, AnswerResult]) -> None:
        self._results = results_by_question

    def answer(self, query, top_k=5, mode="hybrid", generator=None, rerank="none", rewrite_query=False):
        """按问题返回预置结果。"""
        return self._results[query]


def _answer_result(
    question: str,
    answer: str,
    contexts: list[RetrievedChunk],
    elapsed_ms: float = 1.0,
) -> AnswerResult:
    """构造一个 AnswerResult（引用校验按回答文本与证据条数自动计算）。"""
    return AnswerResult(
        question=question,
        answer=answer,
        generator_name="stub",
        used_fallback=False,
        warning="",
        contexts=contexts,
        mode="hybrid",
        use_mmr=False,
        elapsed_ms=elapsed_ms,
        prompt_system="system",
        prompt_user="user",
        citation_report=check_citations(answer, len(contexts)),
    )


# --------------------------------------------------------- 参数透传与向后兼容
def test_evaluate_retrieval_does_not_pass_new_kwargs_by_default():
    """默认参数下不向 pipeline.search 传 rerank / rewrite_query（保持旧 stub 兼容）。"""
    pipeline = _RecordingPipeline()
    evaluate_retrieval(pipeline, [_item("q1")], top_k=3, mode="hybrid")

    assert pipeline.calls[0]["kwargs"] == {}
    assert pipeline.calls[0]["mode"] == "hybrid"
    assert pipeline.calls[0]["use_mmr"] is False


def test_evaluate_retrieval_passes_rerank_and_rewrite_when_enabled():
    """显式启用新能力时把 rerank / rewrite_query 透传给 pipeline.search。"""
    pipeline = _RecordingPipeline()
    evaluate_retrieval(pipeline, [_item("q1")], top_k=3, mode="hybrid", rerank="lexical", rewrite_query=True)

    assert pipeline.calls[0]["kwargs"] == {"rerank": "lexical", "rewrite_query": True}


def test_evaluate_modes_passes_new_kwargs_to_each_mode():
    """evaluate_modes 对每种模式都透传 rerank / rewrite_query。"""
    pipeline = _RecordingPipeline()
    evaluate_modes(pipeline, [_item("q1")], top_k=3, rerank="lexical+mmr", rewrite_query=True)

    assert [call["mode"] for call in pipeline.calls] == ["vector", "bm25", "hybrid"]
    for call in pipeline.calls:
        assert call["kwargs"] == {"rerank": "lexical+mmr", "rewrite_query": True}


def test_evaluate_retrieval_works_with_legacy_stub():
    """只实现 use_mmr 参数的旧 stub 仍可正常工作（迭代二兼容处理生效）。"""
    pipeline = _LegacyStubPipeline({"q1": [_hit(0, 1)]})
    report = evaluate_retrieval(pipeline, [_item("q1")], top_k=5, mode="hybrid")

    assert report.hit_rate == 1.0
    reports = evaluate_modes(pipeline, [_item("q1")], top_k=5)
    assert set(reports) == {"vector", "bm25", "hybrid"}


def test_evaluate_retrieval_propagates_invalid_rerank_error():
    """非法 rerank 会在 pipeline.search 处抛 ValueError（评测不做静默吞错）。"""

    class _StrictPipeline:
        def search(self, query, top_k=5, mode="hybrid", use_mmr=False, rerank="none", rewrite_query=False):
            if rerank not in ("none", "lexical", "mmr", "lexical+mmr"):
                raise ValueError("不支持的重排策略")
            return []

    with pytest.raises(ValueError, match="不支持的重排策略"):
        evaluate_retrieval(_StrictPipeline(), [_item("q1")], rerank="bogus")


# ------------------------------------------------------------------ evaluate_strategies
def test_evaluate_strategies_returns_four_ordered_keys():
    """4 个策略键按固定顺序返回，且题目数正确。"""
    pipeline = _RecordingPipeline({"q1": [_hit(0, 1)], "q2": [_hit(0, 1)]})
    items = [_item("q1"), _item("q2")]

    reports = evaluate_strategies(pipeline, items, top_k=5)

    assert list(reports) == STRATEGY_KEYS
    for report in reports.values():
        assert report.num_questions == 2
        assert report.mode == "hybrid"
        assert report.top_k == 5
        assert report.hit_rate == 1.0


def test_evaluate_strategies_passes_expected_flags_per_strategy():
    """每个策略对应的 (rerank, rewrite_query) 组合与设计一致。"""
    pipeline = _RecordingPipeline()
    evaluate_strategies(pipeline, [_item("q1")], top_k=3)

    combos = [
        (call["kwargs"].get("rerank", "none"), bool(call["kwargs"].get("rewrite_query")))
        for call in pipeline.calls
    ]
    assert combos == [
        ("none", False),
        ("none", True),
        ("lexical", False),
        ("lexical", True),
    ]


def test_evaluate_strategies_empty_items_returns_zeros():
    """空评测集时 4 个策略都返回全 0 报告，不除零。"""
    reports = evaluate_strategies(_RecordingPipeline(), [], top_k=5)

    assert list(reports) == STRATEGY_KEYS
    for report in reports.values():
        assert report.num_questions == 0
        assert report.hit_rate == 0.0
        assert report.mrr == 0.0
        assert report.ndcg == 0.0


# --------------------------------------------------------------------- evaluate_answers
def test_evaluate_answers_empty_items_returns_zeros():
    """空评测集返回全 0 报告，不产生除零异常。"""
    report = evaluate_answers(_AnswerStubPipeline({}), [], top_k=5)

    assert isinstance(report, AnswerEvalReport)
    assert report.num_questions == 0
    assert report.keyword_hit_rate == 0.0
    assert report.citation_valid_rate == 0.0
    assert report.retrieval_hit_rate == 0.0
    assert report.avg_latency_ms == 0.0
    assert report.per_question == []
    assert report.to_rows() == []
    assert report.mode == "hybrid"
    assert report.top_k == 5


def test_evaluate_answers_keyword_hit_is_case_insensitive_and_any_of_keywords():
    """关键词命中：不区分大小写，多个关键词任一命中即算命中。"""
    pipeline = _AnswerStubPipeline(
        {
            "q1": _answer_result("q1", "bm25 是稀疏检索算法 [1]。", [_hit(0)]),
            "q2": _answer_result("q2", "这段回答没有提到任何术语 [1]。", [_hit(0)]),
        }
    )
    items = [_item("q1", keywords=["BM25", "幻觉"]), _item("q2", keywords=["BM25", "幻觉"])]

    report = evaluate_answers(pipeline, items, top_k=3)

    assert report.per_question[0]["keyword_hit"] is True
    assert report.per_question[1]["keyword_hit"] is False
    assert report.keyword_hit_rate == pytest.approx(0.5)


def test_evaluate_answers_empty_keywords_count_as_hit():
    """没有配置关键词的题目视为关键词命中（不因缺关键词而扣分）。"""
    pipeline = _AnswerStubPipeline({"q1": _answer_result("q1", "任意回答 [1]。", [_hit(0)])})

    report = evaluate_answers(pipeline, [_item("q1", keywords=[])], top_k=3)

    assert report.per_question[0]["keyword_hit"] is True
    assert report.keyword_hit_rate == 1.0


def test_evaluate_answers_citation_valid_requires_valid_and_present():
    """引用有效 = 有引用且全部合法：有效 / 无引用 / 无效引用三种情形分别判定。"""
    pipeline = _AnswerStubPipeline(
        {
            "q-valid": _answer_result("q-valid", "结论见 [1]。", [_hit(0), _hit(1, 2)]),
            "q-none": _answer_result("q-none", "没有任何引用的回答。", [_hit(0)]),
            "q-invalid": _answer_result("q-invalid", "结论见 [9]。", [_hit(0)]),
        }
    )
    items = [_item("q-valid"), _item("q-none"), _item("q-invalid")]

    report = evaluate_answers(pipeline, items, top_k=3)

    assert report.per_question[0]["citation_valid"] is True
    assert report.per_question[0]["cited_indices"] == [1]
    assert report.per_question[1]["citation_valid"] is False
    assert report.per_question[2]["citation_valid"] is False
    assert report.per_question[2]["invalid_indices"] == [9]
    assert report.citation_valid_rate == pytest.approx(1 / 3)


def test_evaluate_answers_retrieval_hit_requires_relevant_context():
    """检索命中：Top-K 中至少一条片段满足来源 + 关键词。"""
    pipeline = _AnswerStubPipeline(
        {
            "q-hit": _answer_result("q-hit", "回答 [1]", [_hit(0)]),
            "q-miss": _answer_result("q-miss", "回答 [1]", [_hit(0, source="kb/other.md", text="无关内容")]),
        }
    )
    items = [_item("q-hit"), _item("q-miss")]

    report = evaluate_answers(pipeline, items, top_k=3)

    assert report.per_question[0]["retrieval_hit"] is True
    assert report.per_question[1]["retrieval_hit"] is False
    assert report.retrieval_hit_rate == pytest.approx(0.5)


def test_evaluate_answers_aggregates_and_records_latency():
    """聚合率与逐题字段完整，平均耗时来自 elapsed_ms。"""
    pipeline = _AnswerStubPipeline(
        {
            "q1": _answer_result("q1", "提到幻觉 [1]。", [_hit(0)], elapsed_ms=10.0),
            "q2": _answer_result("q2", "没有关键词也没有引用。", [_hit(0, source="kb/other.md", text="无关")], elapsed_ms=30.0),
        }
    )
    items = [_item("q1"), _item("q2")]

    report = evaluate_answers(pipeline, items, top_k=3)

    assert report.num_questions == 2
    assert report.keyword_hit_rate == pytest.approx(0.5)
    assert report.citation_valid_rate == pytest.approx(0.5)
    assert report.retrieval_hit_rate == pytest.approx(0.5)
    assert report.avg_latency_ms == pytest.approx(20.0)
    assert len(report.per_question) == 2
    assert set(report.per_question[0]) == {
        "question",
        "answer",
        "keyword_hit",
        "citation_valid",
        "retrieval_hit",
        "cited_indices",
        "invalid_indices",
        "elapsed_ms",
    }


def test_answer_eval_report_to_rows_uses_chinese_headers():
    """to_rows 输出中文表头，未命中/无效项有可读占位。"""
    report = AnswerEvalReport(
        mode="hybrid",
        top_k=5,
        num_questions=2,
        keyword_hit_rate=0.5,
        citation_valid_rate=0.5,
        retrieval_hit_rate=1.0,
        avg_latency_ms=12.5,
        per_question=[
            {
                "question": "问题一",
                "answer": "回答一 [1][2]",
                "keyword_hit": True,
                "citation_valid": True,
                "retrieval_hit": True,
                "cited_indices": [1, 2],
                "invalid_indices": [],
                "elapsed_ms": 10.0,
            },
            {
                "question": "问题二",
                "answer": "回答二",
                "keyword_hit": False,
                "citation_valid": False,
                "retrieval_hit": False,
                "cited_indices": [],
                "invalid_indices": [7],
                "elapsed_ms": 15.0,
            },
        ],
    )

    rows = report.to_rows()

    assert [row["问题"] for row in rows] == ["问题一", "问题二"]
    assert set(rows[0]) == {"问题", "关键词命中", "引用有效", "检索命中", "引用编号", "无效引用", "回答预览"}
    assert rows[0]["关键词命中"] == "命中"
    assert rows[0]["引用有效"] == "有效"
    assert rows[0]["检索命中"] == "命中"
    assert rows[0]["引用编号"] == "[1][2]"
    assert rows[0]["无效引用"] == "-"
    assert rows[0]["回答预览"] == "回答一 [1][2]"
    assert rows[1]["关键词命中"] == "未命中"
    assert rows[1]["引用有效"] == "无效"
    assert rows[1]["引用编号"] == "-"
    assert rows[1]["无效引用"] == "[7]"


# ------------------------------------------------------- 真实内置知识库端到端评测
@pytest.fixture(scope="module")
def builtin_pipeline(repo_root) -> RAGPipeline:
    """用项目内置文档（docs/ 6 篇含 v5）在内存里建库，不落盘。"""
    documents = load_documents_from_dir([repo_root / "docs", repo_root / "data" / "rag_docs"])
    pipeline = RAGPipeline(HashingEmbedder(dim=256), chunk_size=400, chunk_overlap=80)
    pipeline.build_index(documents, chunk_size=400, chunk_overlap=80)
    return pipeline


@pytest.fixture(scope="module")
def builtin_items(repo_root) -> list[EvalItem]:
    """内置 16 题评测集。"""
    return load_eval_set(repo_root / "data" / "rag_eval.json")


def test_builtin_kb_modes_metrics_on_16_questions(builtin_pipeline, builtin_items):
    """内置知识库 16 题：hybrid Hit@5 >= 0.9，vector / bm25 指标在合法区间。"""
    reports = evaluate_modes(builtin_pipeline, builtin_items, top_k=5)

    assert set(reports) == {"vector", "bm25", "hybrid"}
    for mode, report in reports.items():
        assert report.num_questions == 16
        assert 0.0 <= report.hit_rate <= 1.0, f"{mode} 的 Hit@5 越界"
        assert 0.0 <= report.mrr <= 1.0, f"{mode} 的 MRR 越界"
        assert 0.0 <= report.ndcg <= 1.0, f"{mode} 的 nDCG 越界"
        assert report.avg_latency_ms >= 0.0

    assert reports["hybrid"].hit_rate >= 0.9
    assert reports["vector"].hit_rate > 0.0
    assert reports["bm25"].hit_rate >= 0.9


def test_builtin_kb_strategies_all_hit_above_threshold(builtin_pipeline, builtin_items):
    """4 种增强策略的 Hit@5 都应 >= 0.9，且键顺序固定。"""
    reports = evaluate_strategies(builtin_pipeline, builtin_items, top_k=5)

    assert list(reports) == STRATEGY_KEYS
    for name, report in reports.items():
        assert report.num_questions == 16
        assert report.hit_rate >= 0.9, f"策略 {name} 的 Hit@5={report.hit_rate:.3f} 低于 0.9"


def test_builtin_kb_strategies_match_individual_evaluation(builtin_pipeline, builtin_items):
    """evaluate_strategies 的指标与逐策略单独调用 evaluate_retrieval 一致。"""
    strategies = evaluate_strategies(builtin_pipeline, builtin_items, top_k=5)

    combos = {
        "hybrid": ("none", False),
        "hybrid+rewrite": ("none", True),
        "hybrid+lexical": ("lexical", False),
        "hybrid+rewrite+lexical": ("lexical", True),
    }
    for name, (rerank, rewrite_query) in combos.items():
        single = evaluate_retrieval(
            builtin_pipeline,
            builtin_items,
            top_k=5,
            mode="hybrid",
            rerank=rerank,
            rewrite_query=rewrite_query,
        )
        assert strategies[name].hit_rate == pytest.approx(single.hit_rate, abs=1e-9)
        assert strategies[name].mrr == pytest.approx(single.mrr, abs=1e-9)
        assert strategies[name].ndcg == pytest.approx(single.ndcg, abs=1e-9)


def test_builtin_kb_answer_level_evaluation(builtin_pipeline, builtin_items):
    """16 题回答级评测：引用全部有效、检索基本命中、关键词命中率达标。"""
    report = evaluate_answers(builtin_pipeline, builtin_items, top_k=5)

    assert report.num_questions == 16
    assert report.mode == "hybrid"
    assert report.top_k == 5
    assert report.citation_valid_rate == pytest.approx(1.0)
    assert report.retrieval_hit_rate >= 0.8
    assert report.keyword_hit_rate >= 0.7
    assert report.avg_latency_ms >= 0.0
    assert len(report.per_question) == 16
    assert len(report.to_rows()) == 16
    assert all(item["cited_indices"] for item in report.per_question), "离线抽取式回答应带引用"
