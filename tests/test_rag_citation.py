"""citation 模块单元测试：引用解析与引用校验（可溯源性）。

覆盖迭代二新增的引用校验能力：
- `parse_citations`：识别 `[n]` 与 `【n】`、多位数、重复、空文本；
- `check_citations`：合法 / 无效引用、覆盖率、markers、`is_grounded` 判定与边界输入。
"""

from __future__ import annotations

import pytest

from rag.citation import CitationReport, check_citations, parse_citations


# ------------------------------------------------------------------ parse_citations
def test_parse_citations_reads_half_width_and_full_width_markers():
    """同时支持 [n] 与【n】两种写法，按出现顺序返回（允许重复）。"""
    assert parse_citations("见 [1] 与【2】以及 [1]") == [1, 2, 1]


def test_parse_citations_supports_multi_digit_and_zero():
    """多位数与 [0] 都会被解析出来（合法性由 check_citations 判断）。"""
    assert parse_citations("[10] [0] 混合【12】") == [10, 0, 12]


def test_parse_citations_ignores_plain_brackets():
    """普通方括号文本（非数字）不会被误判为引用。"""
    assert parse_citations("普通方括号 [abc] 与 [ ] 与 【说明】") == []


def test_parse_citations_allows_inner_spaces():
    """编号两侧允许有空格。"""
    assert parse_citations("   [ 3 ]  ") == [3]


def test_parse_citations_returns_empty_for_blank_text():
    """空文本 / None 返回空列表。"""
    assert parse_citations("") == []
    assert parse_citations(None) == []


# ------------------------------------------------------------------ check_citations
def test_check_citations_all_valid():
    """全部合法：去重按首次出现顺序、coverage 正确、is_grounded 为真。"""
    report = check_citations("见 [1] 和 [2] 以及 [1]", 3)

    assert isinstance(report, CitationReport)
    assert report.cited_indices == [1, 2]
    assert report.invalid_indices == []
    assert report.citation_count == 3, "citation_count 统计所有出现次数（含重复）"
    assert report.coverage == pytest.approx(2 / 3)
    assert report.has_citations is True
    assert report.valid is True
    assert report.markers == ["[1]", "[2]"]
    assert report.is_grounded is True


def test_check_citations_detects_out_of_range_index():
    """越界编号记为无效引用，valid 为 False，合法引用仍被记录。"""
    report = check_citations("见 [1] 和 [9]", 3)

    assert report.cited_indices == [1]
    assert report.invalid_indices == [9]
    assert report.valid is False
    assert report.has_citations is True
    assert report.coverage == pytest.approx(1 / 3)
    assert report.is_grounded is False


def test_check_citations_treats_zero_as_invalid():
    """[0] 不是合法引用编号（编号从 1 开始）。"""
    report = check_citations("见 [0]", 5)

    assert report.cited_indices == []
    assert report.invalid_indices == [0]
    assert report.valid is False
    assert report.is_grounded is False


def test_check_citations_deduplicates_invalid_indices():
    """重复的无效编号只记录一次，但 citation_count 仍统计全部出现次数。"""
    report = check_citations("[9] [9] [9]", 3)

    assert report.invalid_indices == [9]
    assert report.citation_count == 3
    assert report.valid is False


def test_check_citations_without_citations_is_valid_but_not_grounded():
    """没有引用时 valid 仍为 True（没有写错），但不可溯源。"""
    report = check_citations("这段回答没有标注任何引用。", 3)

    assert report.cited_indices == []
    assert report.invalid_indices == []
    assert report.citation_count == 0
    assert report.coverage == 0.0
    assert report.has_citations is False
    assert report.valid is True
    assert report.markers == []
    assert report.is_grounded is False


def test_check_citations_empty_text():
    """空文本返回"无引用"报告，不抛异常。"""
    report = check_citations("", 5)

    assert report.has_citations is False
    assert report.valid is True
    assert report.coverage == 0.0
    assert report.is_grounded is False


def test_check_citations_with_zero_contexts_marks_all_citations_invalid():
    """召回 0 条证据时任何引用都越界，且 coverage 不做除零。"""
    report = check_citations("见 [1]", 0)

    assert report.cited_indices == []
    assert report.invalid_indices == [1]
    assert report.coverage == 0.0
    assert report.valid is False


def test_check_citations_with_negative_contexts_is_treated_as_zero():
    """num_contexts 为负数时按 0 处理（不产生负覆盖率）。"""
    report = check_citations("见 [1]", -2)

    assert report.invalid_indices == [1]
    assert report.coverage == 0.0
    assert report.valid is False


def test_check_citations_full_coverage_when_all_contexts_cited():
    """所有证据都被引用时 coverage 为 1。"""
    report = check_citations("结论见 [1][2][3]。", 3)

    assert report.cited_indices == [1, 2, 3]
    assert report.coverage == pytest.approx(1.0)
    assert report.is_grounded is True


def test_check_citations_supports_full_width_markers():
    """全角【n】写法同样被校验。"""
    report = check_citations("结论见【2】。", 3)

    assert report.cited_indices == [2]
    assert report.markers == ["[2]"]
    assert report.valid is True


def test_citation_report_defaults():
    """CitationReport 可直接构造，默认值安全。"""
    report = CitationReport()

    assert report.cited_indices == []
    assert report.invalid_indices == []
    assert report.citation_count == 0
    assert report.coverage == 0.0
    assert report.has_citations is False
    assert report.valid is True
    assert report.is_grounded is False
