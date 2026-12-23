"""引用校验（可溯源性）：检查回答里标注的 [编号] 是否真的落在召回证据区间内。

为什么要做：RAG 的卖点是"可溯源"，但大模型完全可能写出 `[7]` 而本次只召回了 5 条证据，
甚至一条引用都不标。这里用正则把回答里的引用编号解析出来，做三件事：

1. **合法引用**（`1 <= n <= num_contexts`）：去重后按首次出现顺序记录，并生成 `[n]` 标记；
2. **无效引用**（越界编号，含 `[0]`）：说明回答引用了不存在的证据，属于"幻觉引用"；
3. **覆盖率**：被引用的合法片段数 / 召回片段总数，衡量"证据被用到了多少"。

解析规则（宽松但有界）：识别 `[数字]` 与 `【数字】` 两种写法，允许编号两侧有空格。

本模块不 import streamlit / torch。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# 同时支持半角 [1] 与全角【1】
_CITATION_RE = re.compile(r"\[\s*(\d+)\s*\]|【\s*(\d+)\s*】")


def parse_citations(text: str) -> list[int]:
    """解析文本中出现的全部引用编号（按出现顺序，允许重复，不做合法性判断）。

    Args:
        text: 回答文本。

    Returns:
        编号整数列表，例如 "见 [1] 与【2】" -> [1, 2]；空文本返回 []。
    """
    if not text:
        return []
    numbers: list[int] = []
    for match in _CITATION_RE.finditer(str(text)):
        raw = match.group(1) if match.group(1) is not None else match.group(2)
        if raw is None:
            continue
        numbers.append(int(raw))
    return numbers


@dataclass
class CitationReport:
    """一次引用校验的报告。"""

    cited_indices: list[int] = field(default_factory=list)
    invalid_indices: list[int] = field(default_factory=list)
    citation_count: int = 0
    coverage: float = 0.0
    has_citations: bool = False
    valid: bool = True
    markers: list[str] = field(default_factory=list)

    @property
    def is_grounded(self) -> bool:
        """是否"有引用且引用全部合法"（可用于界面上一句话判定可溯源性）。"""
        return bool(self.valid and self.has_citations and len(self.cited_indices) > 0)


def check_citations(text: str, num_contexts: int) -> CitationReport:
    """校验回答文本中的引用编号是否落在 `1..num_contexts` 区间内。

    Args:
        text: 回答文本。
        num_contexts: 本次召回的证据条数；负数按 0 处理。

    Returns:
        CitationReport；空文本返回"无引用"报告（valid=True, has_citations=False）。
    """
    total = int(num_contexts)
    if total < 0:
        total = 0

    numbers = parse_citations(text)
    cited: list[int] = []
    invalid: list[int] = []
    for number in numbers:
        if 1 <= number <= total:
            if number not in cited:
                cited.append(number)
        else:
            if number not in invalid:
                invalid.append(number)

    coverage = (len(cited) / total) if total > 0 else 0.0
    return CitationReport(
        cited_indices=cited,
        invalid_indices=invalid,
        citation_count=len(numbers),
        coverage=float(coverage),
        has_citations=bool(numbers),
        valid=not invalid,
        markers=[f"[{number}]" for number in cited],
    )
