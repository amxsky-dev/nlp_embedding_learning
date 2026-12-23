"""query 模块单元测试：关键词抽取、追问判定与查询改写计划。

覆盖迭代二新增的查询改写能力：
- `extract_keywords`：jieba 词级切分 + 停用词过滤 + 去重保序 + top_n 截断；
- `is_follow_up`：短问句 / 指代词判定，以及"应该/其中/因此"等误伤修正；
- `QueryRewriter.rewrite`：追问补全（三种历史输入形态）、别名扩展、多查询上限；
- `QueryPlan.to_dict`：可序列化的白盒输出。
"""

from __future__ import annotations

import pytest

from rag.query import (
    DEFAULT_ALIAS_MAP,
    STOPWORDS,
    QueryPlan,
    QueryRewriter,
    extract_keywords,
    is_follow_up,
)

# 一条典型的"上一轮问题"，用于构造历史记录
PREVIOUS_QUESTION = "BM25 的 k1 参数是什么"


# ------------------------------------------------------------------ extract_keywords
def test_extract_keywords_returns_empty_for_blank_text():
    """空串 / None / 纯空白都返回空列表。"""
    assert extract_keywords("") == []
    assert extract_keywords(None) == []
    assert extract_keywords("   ") == []


def test_extract_keywords_drops_stopwords():
    """纯停用词组成的文本抽不出任何关键词。"""
    assert extract_keywords("这是的了吗呢") == []
    assert extract_keywords("the of and is") == []


def test_extract_keywords_filters_single_chinese_char():
    """中文单字（多为虚词碎片）被过滤，英文/参数词保留。"""
    keywords = extract_keywords("那 k 值呢")
    assert keywords == ["k"]
    assert "值" not in keywords


def test_extract_keywords_keeps_ascii_terms():
    """ASCII 词（含参数名 k1 / b / bm25）即使很短也保留。"""
    keywords = extract_keywords("BM25 公式里的 k1 和 b 参数分别控制什么？")
    assert keywords == ["bm25", "公式", "k1", "b", "参数", "控制"]


def test_extract_keywords_is_case_insensitive_and_deduplicated():
    """大小写归一为小写，重复词只保留首次出现的位置。"""
    assert extract_keywords("RAG RAG 检索 检索") == ["rag", "检索"]
    assert extract_keywords("RAG 检索 RAG") == ["rag", "检索"]


def test_extract_keywords_preserves_first_seen_order():
    """关键词按首次出现顺序输出，而不是按词频或字典序。"""
    keywords = extract_keywords("引用校验 与 增量索引 以及 多查询融合")
    assert keywords[0] == "引用"
    assert keywords.index("引用") < keywords.index("增量")


def test_extract_keywords_respects_top_n():
    """top_n 截断生效；top_n <= 0 返回空列表。"""
    text = "RAG 检索 分块 重排 评测 生成 引用 索引 学习率 分词 幻觉"
    assert extract_keywords(text, top_n=4) == ["rag", "检索", "分块", "重排"]
    assert extract_keywords(text, top_n=0) == []
    assert extract_keywords(text, top_n=-3) == []


def test_extract_keywords_drops_punctuation_only_text():
    """纯标点符号文本不产生关键词。"""
    assert extract_keywords("！@#￥%……&*（）") == []


def test_stopwords_contains_chinese_and_english():
    """停用词表应同时覆盖中文虚词与英文虚词。"""
    assert "的" in STOPWORDS
    assert "如何" in STOPWORDS
    assert "the" in STOPWORDS
    assert "how" in STOPWORDS


# -------------------------------------------------------------------- is_follow_up
def test_is_follow_up_returns_false_without_history():
    """没有历史记录时一定不是追问。"""
    assert is_follow_up("那 k 值呢", None) is False
    assert is_follow_up("那 k 值呢", []) is False


def test_is_follow_up_detects_short_question():
    """短问句（清洗后长度 <= 8）视为追问。"""
    history = [{"question": PREVIOUS_QUESTION}]
    assert is_follow_up("那 k 值呢", history) is True
    assert is_follow_up("继续", history) is True


@pytest.mark.parametrize(
    "question",
    [
        "它和向量检索有什么区别",
        "这个参数一般取多少比较合适",
        "上述方法的具体实现步骤是什么",
        "请继续说明后面的实现细节",
        "那个公式的推导过程是怎样的",
    ],
)
def test_is_follow_up_detects_reference_markers(question):
    """含指代词 / 追问词的长问句也视为追问。"""
    history = [{"question": PREVIOUS_QUESTION}]
    assert is_follow_up(question, history) is True


@pytest.mark.parametrize(
    "question",
    [
        "RAG 为什么能减少大模型的幻觉问题？",
        "预训练模型微调时 Warmup 线性预热和余弦退火学习率是怎么配合的？",
        "我们应该如何设置该值",
        "其中哪些参数最重要",
        "因此应该选择哪种方案",
    ],
)
def test_is_follow_up_does_not_misjudge_independent_question(question):
    """长句且无指代（或含"应该/其中/因此"等易误伤词）不应判为追问。"""
    history = [{"question": PREVIOUS_QUESTION}]
    assert is_follow_up(question, history) is False


def test_is_follow_up_returns_false_for_blank_question():
    """空问题不视为追问。"""
    history = [{"question": PREVIOUS_QUESTION}]
    assert is_follow_up("", history) is False
    assert is_follow_up("   ？！", history) is False


# --------------------------------------------------------------- QueryRewriter 基础
def test_rewrite_empty_question_returns_empty_plan():
    """空问题返回全空计划，不抛异常。"""
    plan = QueryRewriter().rewrite("")

    assert isinstance(plan, QueryPlan)
    assert plan.original == ""
    assert plan.rewritten == ""
    assert plan.expanded_queries == []
    assert plan.keywords == []
    assert plan.used_history is False


def test_rewrite_plain_question_without_alias_keeps_single_query():
    """普通问题没有命中任何别名时只返回原始查询一条。"""
    plan = QueryRewriter().rewrite("今天天气不错")

    assert plan.original == "今天天气不错"
    assert plan.rewritten == "今天天气不错"
    assert plan.expanded_queries == ["今天天气不错"]
    assert plan.expansions == []
    assert plan.used_history is False
    assert plan.history_question == ""
    assert plan.keywords


def test_rewrite_expands_queries_when_alias_matched():
    """命中别名键时生成变体查询，并记录命中的别名。"""
    plan = QueryRewriter().rewrite("重排怎么做")

    assert plan.expanded_queries[0] == "重排怎么做"
    assert len(plan.expanded_queries) == 2
    assert plan.expansions == ["重排"]
    aliases = DEFAULT_ALIAS_MAP["重排"][:2]
    assert all(alias in plan.expanded_queries[1] for alias in aliases)


def test_rewrite_caps_expanded_queries_by_max_queries():
    """扩展后的查询总数不超过 max_queries，且没有重复项。"""
    plan = QueryRewriter(max_queries=3).rewrite("重排 和 分块 有什么关系")

    assert len(plan.expanded_queries) == 3
    assert len(set(plan.expanded_queries)) == len(plan.expanded_queries)
    assert plan.expansions == ["重排", "分块"]


def test_rewrite_with_max_queries_one_only_keeps_original():
    """max_queries=1 时不产生任何变体查询。"""
    plan = QueryRewriter(max_queries=1).rewrite("重排 和 分块 有什么关系")

    assert plan.expanded_queries == ["重排 和 分块 有什么关系"]
    assert plan.expansions == []


def test_rewrite_with_custom_alias_map():
    """自定义 alias_map 生效，不依赖内置别名表。"""
    rewriter = QueryRewriter(alias_map={"foo": ["bar", "baz"]}, max_queries=3)
    plan = rewriter.rewrite("foo 是什么")

    assert plan.expanded_queries == ["foo 是什么", "foo 是什么 bar baz"]
    assert plan.expansions == ["foo"]


def test_rewrite_expand_false_skips_alias_expansion():
    """expand=False 时只保留 rewritten 一条查询。"""
    plan = QueryRewriter().rewrite("重排怎么做", expand=False)

    assert plan.expanded_queries == ["重排怎么做"]
    assert plan.expansions == []


# ------------------------------------------------------------- QueryRewriter 追问补全
@pytest.mark.parametrize(
    "history_entry",
    [
        {"question": PREVIOUS_QUESTION, "answer": "k1 控制词频饱和"},
        {"content": PREVIOUS_QUESTION},
        PREVIOUS_QUESTION,
    ],
    ids=["dict-question", "dict-content", "plain-string"],
)
def test_rewrite_uses_history_for_follow_up(history_entry):
    """追问补全兼容 dict(question) / dict(content) / 纯字符串三种历史输入。"""
    plan = QueryRewriter().rewrite("那 k 值呢", history=[history_entry])

    assert plan.used_history is True
    assert plan.history_question == PREVIOUS_QUESTION
    assert PREVIOUS_QUESTION in plan.rewritten
    assert plan.rewritten.endswith("那 k 值呢")
    assert plan.expanded_queries[0] == plan.rewritten


def test_rewrite_takes_the_latest_history_question():
    """多条历史时取最近一条非空问题做补全。"""
    history = [
        {"question": "最早的问题"},
        {"question": "上一轮的问题"},
        {"question": "", "content": ""},
    ]
    plan = QueryRewriter().rewrite("它怎么用", history=history)

    assert plan.history_question == "上一轮的问题"
    assert plan.rewritten.startswith("上一轮的问题")


def test_rewrite_does_not_use_history_for_independent_question():
    """独立问题（非追问）不会拼接历史。"""
    plan = QueryRewriter().rewrite("RAG 为什么能减少大模型的幻觉问题？", history=[{"question": PREVIOUS_QUESTION}])

    assert plan.used_history is False
    assert plan.history_question == ""
    assert plan.rewritten == "RAG 为什么能减少大模型的幻觉问题？"


def test_rewrite_without_history_is_not_marked_as_used():
    """传入 history=None 时 used_history 必须为 False。"""
    plan = QueryRewriter().rewrite("那 k 值呢", history=None)

    assert plan.used_history is False
    assert plan.rewritten == "那 k 值呢"


# ---------------------------------------------------------------------- QueryPlan
def test_query_plan_to_dict_is_json_serializable():
    """to_dict 输出可 JSON 序列化的字段，且复制列表避免外部改动。"""
    import json

    plan = QueryRewriter().rewrite("重排怎么做")
    payload = plan.to_dict()

    assert set(payload) == {
        "original",
        "rewritten",
        "expanded_queries",
        "keywords",
        "used_history",
        "expansions",
        "history_question",
    }
    assert payload["expanded_queries"] == plan.expanded_queries
    assert json.loads(json.dumps(payload, ensure_ascii=False)) == payload

    payload["expanded_queries"].append("外部改动")
    assert len(plan.expanded_queries) == 2


def test_query_plan_defaults_are_optional():
    """QueryPlan 的 expansions / history_question 有默认值，可直接构造。"""
    plan = QueryPlan(
        original="问题",
        rewritten="问题",
        expanded_queries=["问题"],
        keywords=["问题"],
        used_history=False,
    )

    assert plan.expansions == []
    assert plan.history_question == ""
    assert plan.to_dict()["expansions"] == []
