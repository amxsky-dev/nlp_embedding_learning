"""evaluation 模块单元测试：评测集加载、相关性判定与 Hit@K / MRR / nDCG@K 计算。"""

from __future__ import annotations

import json
import math

import pytest

from rag.chunker import Chunk, Document, load_documents_from_dir
from rag.embedders import HashingEmbedder
from rag.evaluation import (
    EvalItem,
    EvalReport,
    evaluate_modes,
    evaluate_retrieval,
    is_relevant,
    load_eval_set,
)
from rag.pipeline import RAGPipeline
from rag.retrievers import RetrievedChunk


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


def _hit(index: int, rank: int, source: str = "kb/rag.md", text: str = "RAG 可以减少大模型幻觉") -> RetrievedChunk:
    """构造一条召回结果。"""
    return RetrievedChunk(chunk=_chunk(index, source, text), score=1.0 / rank, rank=rank, retriever="hybrid")


class _StubPipeline:
    """返回预置检索结果的假管线，用于精确校验指标数值。"""

    def __init__(self, results_by_question: dict[str, list[RetrievedChunk]]) -> None:
        self._results = results_by_question

    def search(self, query, top_k=5, mode="hybrid", use_mmr=False):
        """按问题返回预置结果，并尊重 top_k 截断。"""
        return list(self._results.get(query, []))[:top_k]


# ------------------------------------------------------------------ load_eval_set
def test_load_eval_set_reads_builtin_dataset(repo_root):
    """内置评测集应包含 16 道题（迭代二新增 4 题指向 v5），且每题都有来源与关键词。"""
    items = load_eval_set(repo_root / "data" / "rag_eval.json")

    assert len(items) == 16
    assert all(item.question for item in items)
    assert all(item.expected_sources for item in items)
    assert all(item.expected_keywords for item in items)
    assert any(item.note for item in items)


def test_load_eval_set_accepts_tmp_json_and_string_fields(tmp_path):
    """expected_sources / expected_keywords 允许写成字符串，会自动包装成列表。"""
    path = tmp_path / "eval.json"
    path.write_text(
        json.dumps(
            [
                {
                    "question": "问题一",
                    "expected_sources": "rag_basics.md",
                    "expected_keywords": "幻觉",
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    items = load_eval_set(path)
    assert len(items) == 1
    assert items[0].expected_sources == ["rag_basics.md"]
    assert items[0].expected_keywords == ["幻觉"]
    assert items[0].note == ""


def test_load_eval_set_missing_file_raises_file_not_found(tmp_path):
    """评测集文件不存在时抛 FileNotFoundError。"""
    with pytest.raises(FileNotFoundError, match="评测集文件不存在"):
        load_eval_set(tmp_path / "missing.json")


def test_load_eval_set_rejects_non_array_json(tmp_path):
    """顶层不是数组时抛 ValueError。"""
    path = tmp_path / "eval.json"
    path.write_text(json.dumps({"question": "q"}, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON 数组"):
        load_eval_set(path)


@pytest.mark.parametrize(
    "entry,message",
    [
        ({"expected_sources": ["a.md"]}, "question"),
        ({"question": "   ", "expected_sources": ["a.md"]}, "question"),
        ({"question": "问题"}, "expected_sources"),
        ({"question": "问题", "expected_sources": []}, "expected_sources"),
        ("not-a-dict", "格式不正确"),
    ],
)
def test_load_eval_set_rejects_invalid_entry(tmp_path, entry, message):
    """缺少 question / expected_sources 或条目不是对象时抛 ValueError。"""
    path = tmp_path / "eval.json"
    path.write_text(json.dumps([entry], ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_eval_set(path)


# --------------------------------------------------------------------- is_relevant
def test_is_relevant_compares_basenames_and_handles_backslash():
    """来源按 basename 比较，同时兼容 Windows 反斜杠路径。"""
    item = EvalItem(question="问题", expected_sources=["rag_basics.md"], expected_keywords=["幻觉"])

    windows_chunk = _chunk(0, source="data\\rag_docs\\rag_basics.md")
    assert is_relevant(windows_chunk, item) is True

    nested_chunk = _chunk(1, source="docs/rag_basics.md")
    assert is_relevant(nested_chunk, item) is True

    other_chunk = _chunk(2, source="docs/v1_nlp_embedding_tutorial.md")
    assert is_relevant(other_chunk, item) is False


def test_is_relevant_keyword_match_is_case_insensitive():
    """关键词匹配不区分大小写。"""
    item = EvalItem(question="问题", expected_sources=["rag.md"], expected_keywords=["BM25"])
    chunk = _chunk(0, source="kb/rag.md", text="bm25 是一种稀疏检索算法。")
    assert is_relevant(chunk, item) is True


def test_is_relevant_without_keywords_only_checks_source():
    """没有关键词时只校验来源。"""
    item = EvalItem(question="问题", expected_sources=["rag.md"])
    assert is_relevant(_chunk(0, source="kb/rag.md", text="任意内容"), item) is True
    assert is_relevant(_chunk(0, source="kb/other.md", text="任意内容"), item) is False


def test_is_relevant_requires_keyword_when_configured():
    """配置了关键词但片段正文不含关键词时不算命中。"""
    item = EvalItem(question="问题", expected_sources=["rag.md"], expected_keywords=["幻觉"])
    chunk = _chunk(0, source="kb/rag.md", text="这段文字与评测关键词无关。")
    assert is_relevant(chunk, item) is False


def test_is_relevant_returns_false_for_none_inputs():
    """None 输入安全返回 False。"""
    item = EvalItem(question="问题", expected_sources=["rag.md"])
    assert is_relevant(None, item) is False
    assert is_relevant(_chunk(0), None) is False


# ----------------------------------------------------------- evaluate_retrieval 指标
def _item(question: str) -> EvalItem:
    """构造一道只考察 rag.md + "幻觉" 关键词的评测题。"""
    return EvalItem(question=question, expected_sources=["rag.md"], expected_keywords=["幻觉"])


def test_evaluate_retrieval_with_empty_items_returns_zeros():
    """空评测集返回全 0 指标，不做除法（不产生 ZeroDivisionError / NaN）。"""
    report = evaluate_retrieval(_StubPipeline({}), [], top_k=5, mode="hybrid")

    assert report.num_questions == 0
    assert report.hit_rate == 0.0
    assert report.mrr == 0.0
    assert report.ndcg == 0.0
    assert report.avg_latency_ms == 0.0
    assert report.per_question == []
    assert report.mode == "hybrid"
    assert report.top_k == 5


def test_evaluate_retrieval_first_rank_hit_scores_one():
    """首条命中：Hit=1、RR=1、nDCG=1。"""
    pipeline = _StubPipeline({"q1": [_hit(0, 1), _hit(1, 2, source="kb/bm25.md", text="其他内容")]})
    report = evaluate_retrieval(pipeline, [_item("q1")], top_k=5, mode="hybrid")

    assert report.hit_rate == 1.0
    assert report.mrr == pytest.approx(1.0)
    assert report.ndcg == pytest.approx(1.0)
    assert report.per_question[0]["first_hit_rank"] == 1
    assert report.per_question[0]["hit"] is True


def test_evaluate_retrieval_second_rank_hit_scores_half():
    """第二条命中：RR=0.5，nDCG=1/log2(3)。"""
    pipeline = _StubPipeline(
        {
            "q1": [
                _hit(0, 1, source="kb/bm25.md", text="无关内容"),
                _hit(1, 2),
            ]
        }
    )
    report = evaluate_retrieval(pipeline, [_item("q1")], top_k=5, mode="bm25")

    assert report.hit_rate == 1.0
    assert report.mrr == pytest.approx(0.5)
    assert report.ndcg == pytest.approx(1.0 / math.log2(3))
    assert report.per_question[0]["first_hit_rank"] == 2


def test_evaluate_retrieval_two_relevant_in_top_k():
    """第 2、3 条命中：DCG=1/log2(3)+1/log2(4)，IDCG=1/log2(2)+1/log2(3)。"""
    pipeline = _StubPipeline(
        {
            "q1": [
                _hit(0, 1, source="kb/bm25.md", text="无关内容"),
                _hit(1, 2),
                _hit(2, 3),
            ]
        }
    )
    report = evaluate_retrieval(pipeline, [_item("q1")], top_k=5, mode="vector")

    expected_dcg = 1.0 / math.log2(3) + 1.0 / math.log2(4)
    expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    assert report.mrr == pytest.approx(0.5)
    assert report.ndcg == pytest.approx(expected_dcg / expected_idcg)


def test_evaluate_retrieval_miss_scores_zero():
    """完全未命中：Hit=0、RR=0、nDCG=0。"""
    pipeline = _StubPipeline({"q1": [_hit(0, 1, source="kb/bm25.md", text="无关内容")]})
    report = evaluate_retrieval(pipeline, [_item("q1")], top_k=5, mode="hybrid")

    assert report.hit_rate == 0.0
    assert report.mrr == 0.0
    assert report.ndcg == 0.0
    assert report.per_question[0]["hit"] is False
    assert report.per_question[0]["first_hit_rank"] is None


def test_evaluate_retrieval_aggregates_multiple_questions():
    """多题平均：Hit@K 为命中比例，MRR / nDCG 为均值，并记录耗时。"""
    pipeline = _StubPipeline(
        {
            "q1": [_hit(0, 1)],
            "q2": [_hit(0, 1, source="kb/bm25.md", text="无关内容"), _hit(1, 2)],
            "q3": [_hit(0, 1, source="kb/bm25.md", text="无关内容")],
        }
    )
    items = [_item("q1"), _item("q2"), _item("q3")]
    report = evaluate_retrieval(pipeline, items, top_k=5, mode="hybrid")

    assert report.num_questions == 3
    assert report.hit_rate == pytest.approx(2 / 3)
    assert report.mrr == pytest.approx((1.0 + 0.5 + 0.0) / 3)
    assert report.avg_latency_ms >= 0.0
    assert len(report.per_question) == 3
    # 逐题明细记录召回来源的文件名，便于人工核查
    assert report.per_question[0]["retrieved_sources"] == ["rag.md"]


def test_evaluate_retrieval_respects_top_k():
    """top_k 会透传给 pipeline.search，命中位置超出 Top-K 时不算命中。"""
    pipeline = _StubPipeline({"q1": [_hit(0, 1, source="kb/bm25.md", text="无关内容"), _hit(1, 2)]})

    top1 = evaluate_retrieval(pipeline, [_item("q1")], top_k=1, mode="hybrid")
    top2 = evaluate_retrieval(pipeline, [_item("q1")], top_k=2, mode="hybrid")

    assert top1.hit_rate == 0.0
    assert top2.hit_rate == 1.0


# ------------------------------------------------------------------- evaluate_modes
def test_evaluate_modes_returns_report_per_mode():
    """evaluate_modes 为每种模式各返回一份报告。"""
    pipeline = _StubPipeline({"q1": [_hit(0, 1)], "q2": [_hit(0, 1, source="kb/bm25.md", text="无关内容")]})
    items = [_item("q1"), _item("q2")]

    reports = evaluate_modes(pipeline, items, top_k=5)

    assert set(reports) == {"vector", "bm25", "hybrid"}
    for mode, report in reports.items():
        assert isinstance(report, EvalReport)
        assert report.mode == mode
        assert report.top_k == 5
        assert report.num_questions == 2
        assert report.hit_rate == pytest.approx(0.5)


def test_evaluate_modes_accepts_custom_mode_list():
    """可以只评测指定的模式子集。"""
    pipeline = _StubPipeline({"q1": [_hit(0, 1)]})
    reports = evaluate_modes(pipeline, [_item("q1")], top_k=3, modes=("hybrid",))
    assert list(reports) == ["hybrid"]


def test_eval_report_to_rows_uses_chinese_headers():
    """to_rows 输出中文表头，未命中时首条排名展示为 "-"。"""
    report = EvalReport(
        mode="hybrid",
        top_k=5,
        num_questions=2,
        hit_rate=0.5,
        mrr=0.5,
        ndcg=0.5,
        avg_latency_ms=1.0,
        per_question=[
            {
                "question": "问题一",
                "hit": True,
                "first_hit_rank": 2,
                "reciprocal_rank": 0.5,
                "ndcg": 0.6309,
                "retrieved_sources": ["rag_basics.md", "v1.md"],
            },
            {
                "question": "问题二",
                "hit": False,
                "first_hit_rank": None,
                "reciprocal_rank": 0.0,
                "ndcg": 0.0,
                "retrieved_sources": [],
            },
        ],
    )

    rows = report.to_rows()
    assert [row["问题"] for row in rows] == ["问题一", "问题二"]
    assert rows[0]["是否命中"] == "命中"
    assert rows[0]["首个命中排名"] == "2"
    assert rows[0]["召回来源"] == "rag_basics.md、v1.md"
    assert rows[1]["是否命中"] == "未命中"
    assert rows[1]["首个命中排名"] == "-"
    assert rows[1]["召回来源"] == "-"
    assert rows[1]["倒数排名"] == 0.0


# ------------------------------------------------------- 内置知识库端到端检索评测
@pytest.fixture(scope="module")
def builtin_pipeline(repo_root) -> RAGPipeline:
    """用项目内置文档（docs/ + data/rag_docs/）在内存里建库，不落盘。"""
    documents = load_documents_from_dir([repo_root / "docs", repo_root / "data" / "rag_docs"])
    pipeline = RAGPipeline(HashingEmbedder(dim=256), chunk_size=400, chunk_overlap=80)
    pipeline.build_index(documents, chunk_size=400, chunk_overlap=80)
    return pipeline


def test_builtin_documents_are_loaded(builtin_pipeline):
    """内置文档应包含 6 篇（5 篇教学文档 + 1 篇 RAG 手册）。"""
    assert builtin_pipeline.stats.num_docs == 6
    assert builtin_pipeline.stats.num_chunks >= 50


def test_evaluate_modes_on_builtin_kb(builtin_pipeline, repo_root):
    """在真实内置知识库上运行 16 题评测：混合检索命中率应不低于 0.8。"""
    items = load_eval_set(repo_root / "data" / "rag_eval.json")
    reports = evaluate_modes(builtin_pipeline, items, top_k=5)

    assert set(reports) == {"vector", "bm25", "hybrid"}
    for mode, report in reports.items():
        assert report.num_questions == 16
        assert 0.0 <= report.hit_rate <= 1.0, f"{mode} 的 Hit@5 越界"
        assert 0.0 <= report.mrr <= 1.0, f"{mode} 的 MRR 越界"
        assert 0.0 <= report.ndcg <= 1.0, f"{mode} 的 nDCG 越界"
        assert report.avg_latency_ms >= 0.0
        assert len(report.per_question) == 16
        assert len(report.to_rows()) == 16

    assert reports["hybrid"].hit_rate >= 0.8, (
        f"混合检索 Hit@5={reports['hybrid'].hit_rate:.3f}，低于 0.8 的验收线"
    )
