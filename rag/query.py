"""查询改写模块：停用词 / 关键词抽取 / 追问判定 / 别名扩展 / 多查询计划。

设计动机（白盒化、零配置、可单测）：
- 真实对话里的追问（"那 k 值一般取多少？"）脱离上下文无法检索，
  因此需要一个**规则式**的追问判定 + 历史补全，而不是依赖大模型改写；
- 用户口语与文档术语常不一致（"重排" vs "MMR"），因此需要一张**领域别名表**做查询扩展；
- 一次改写可以产出多条"变体查询"，交给上层用 RRF 做多查询融合（无需调权重）。

本模块只依赖 `rag.retrievers.segment_words`，不 import streamlit / torch。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

from .retrievers import segment_words

# --------------------------------------------------------------------------- 停用词
# 中文：结构助词、疑问词、代词、常见虚词（这些词几乎不带检索信号，留在查询里只会稀释权重）
_CN_STOPWORDS: tuple[str, ...] = (
    "的", "了", "是", "在", "和", "与", "及", "或", "等", "中", "对", "为", "把", "被", "将",
    "从", "到", "有", "没有", "吗", "呢", "吧", "啊", "么", "怎么", "如何", "什么", "为什么",
    "哪些", "哪个", "多少", "是否", "可以", "能否", "请", "请问", "一下", "这个", "那个",
    "这些", "那些", "它", "它们", "他", "她", "我们", "你们", "他们", "其", "该", "此",
    "以及", "还是", "就是", "一个", "一种", "关于", "那么", "还有", "什么", "分别", "应该",
    "一般", "怎样", "怎么样", "需要", "会", "要", "能", "就", "都", "也", "而", "并", "但",
    "如果", "因为", "所以", "因此", "进行", "使用", "通过", "用于", "用来", "这里面", "里",
)

# 英文：冠词、介词、连词、be 动词、常见疑问词
_EN_STOPWORDS: tuple[str, ...] = (
    "a", "an", "the", "of", "to", "and", "or", "is", "are", "was", "were", "be", "been",
    "how", "what", "why", "when", "where", "which", "who", "whom", "in", "on", "for",
    "with", "vs", "versus", "by", "at", "as", "it", "its", "this", "that", "these", "those",
    "do", "does", "did", "can", "could", "should", "would", "will", "if", "then", "than",
    "from", "into", "about", "not", "no", "yes", "you", "we", "they", "i", "me", "my",
)

STOPWORDS: frozenset[str] = frozenset(_CN_STOPWORDS) | frozenset(_EN_STOPWORDS)

# --------------------------------------------------------------------------- 别名表
# 键为小写词，值为 2~4 个同义/相关扩展词；扩展词均真实出现在 docs/ 与 data/rag_docs/ 中，
# 目的是把用户口语"翻译"成文档里真正出现过的术语，提高稀疏检索与哈希向量的召回率。
DEFAULT_ALIAS_MAP: dict[str, list[str]] = {
    "向量检索": ["稠密检索", "FAISS", "余弦相似度", "DenseRetriever"],
    "混合检索": ["RRF", "倒数排名融合", "hybrid"],
    "稀疏检索": ["BM25", "词频", "关键词"],
    "重排": ["MMR", "Lexical", "最大边际相关性"],
    "分块": ["chunk_size", "overlap", "切分"],
    "双塔": ["DualEncoder", "余弦相似度", "池化"],
    "预训练": ["RoBERTa", "冻结", "底座"],
    "微调": ["LoRA", "fine-tune", "学习率"],
    "评测": ["Hit@K", "MRR", "nDCG"],
    "生成": ["提示词", "Prompt", "抽取式"],
    "幻觉": ["编造", "知识截止", "无法确定"],
    "引用": ["引用校验", "citation", "溯源"],
    "增量索引": ["add_documents", "增量", "不会重复编码"],
    "学习率": ["Warmup", "余弦退火", "Adam"],
    "早停": ["early stopping", "patience", "过拟合"],
    "分词": ["jieba", "SimpleCharTokenizer", "词表"],
    "注意力": ["attention", "自注意力", "Transformer"],
    "梯度爆炸": ["梯度裁剪", "梯度范数", "LSTM"],
    "表示坍塌": ["tanh", "向量坍塌", "退化为"],
    "rag": ["检索增强生成", "检索增强", "Retrieval-Augmented"],
    "多查询": ["多查询融合", "RRF", "查询改写"],
    "引用校验": ["无效引用", "覆盖率", "citation"],
}

# --------------------------------------------------------------------------- 追问判定
# 指代词 / 追问词：出现这些词通常意味着"接着上一轮说"
FOLLOW_UP_MARKERS: tuple[str, ...] = (
    "它", "它们", "这个", "那个", "这些", "那些", "上述", "上面", "前面", "该", "此", "其",
    "这种", "那种", "还有", "那么", "那", "呢", "继续", "再详细", "展开说说",
)

# 误伤修正：这些常见词里恰好包含"该/其/此/那"等单字，但不是指代用法，匹配前先剔除
_FALSE_POSITIVE_COMPOUNDS: tuple[str, ...] = (
    "应该", "应当", "该值", "其中", "其他", "其实", "尤其", "极其", "因此", "此外", "此时",
    "彼此", "彼此之间",
)

# 追问判定的"短问句"阈值：去掉空白与标点后不超过该长度就认为是追问
_SHORT_QUESTION_LEN = 8

_ASCII_ALNUM_RE = re.compile(r"^[0-9a-zA-Z]+$")
_VALID_CHAR_RE = re.compile(r"[0-9a-zA-Z\u4e00-\u9fff]")
_PUNCT_AND_SPACE_RE = re.compile(r"[\s，。？！、；：,.?!;:~…\-—\"'“”‘’()（）\[\]【】]+")


def extract_keywords(text: str, top_n: int = 8) -> list[str]:
    """从文本中抽取关键词（jieba 词级切分 + 停用词过滤 + 按出现顺序去重）。

    保留规则：
    - 纯 ASCII 字母数字 token 长度 >= 1 即保留（如 `rag`、`rrf`、`k1`、`b`）；
    - 含中文的 token 长度 >= 2 才保留（单字中文多为虚词碎片，噪声大）；
    - 纯标点/符号 token 直接丢弃；
    - 命中 `STOPWORDS` 的 token 丢弃。

    Args:
        text: 任意文本（问题、查询、片段）。
        top_n: 最多返回多少个关键词；<= 0 返回空列表。

    Returns:
        关键词列表（小写、按首次出现顺序去重）。
    """
    limit = int(top_n)
    if limit <= 0 or not text:
        return []

    keywords: list[str] = []
    seen: set[str] = set()
    for raw in segment_words(text):
        token = str(raw).strip().lower()
        if not token:
            continue
        if not _VALID_CHAR_RE.search(token):
            continue
        if token in STOPWORDS:
            continue
        if _ASCII_ALNUM_RE.match(token):
            if len(token) < 1:
                continue
        elif len(token) < 2:
            continue
        if token in seen:
            continue
        seen.add(token)
        keywords.append(token)
        if len(keywords) >= limit:
            break
    return keywords


def is_follow_up(question: str, history: Sequence[object] | None) -> bool:
    """判断当前问题是否为"追问"（依赖上一轮上下文）。

    判定规则（先清洗再判断）：
    1. 没有历史记录 -> 一定不是追问；
    2. 清洗（去空白与标点）后长度 <= 8 -> 视为追问（如"那 k 值呢"）；
    3. 清洗后包含指代词/追问词（它、这个、上述、该、继续 等）-> 视为追问；
    4. 其余情况 -> 独立问题。
    """
    if not history:
        return False
    cleaned = _PUNCT_AND_SPACE_RE.sub("", str(question or ""))
    if not cleaned:
        return False
    if len(cleaned) <= _SHORT_QUESTION_LEN:
        return True
    for compound in _FALSE_POSITIVE_COMPOUNDS:
        cleaned = cleaned.replace(compound, "")
    return any(marker in cleaned for marker in FOLLOW_UP_MARKERS)


def _history_question(entry: object) -> str:
    """从一条历史记录里取出"上一个问题"的文本（兼容 dict / str / 任意对象）。"""
    if entry is None:
        return ""
    if isinstance(entry, str):
        return entry.strip()
    if isinstance(entry, dict):
        for key in ("question", "content"):
            value = entry.get(key)
            if value is not None and str(value).strip():
                return str(value).strip()
        return ""
    for attr in ("question", "content"):
        value = getattr(entry, attr, None)
        if value is not None and str(value).strip():
            return str(value).strip()
    return str(entry).strip()


@dataclass
class QueryPlan:
    """一次查询改写的完整计划（可白盒展示给用户）。"""

    original: str
    rewritten: str
    expanded_queries: list[str]
    keywords: list[str]
    used_history: bool
    expansions: list[str] = field(default_factory=list)
    history_question: str = ""

    def to_dict(self) -> dict:
        """导出为可 JSON 序列化的字典（用于历史记录与日志）。"""
        return {
            "original": self.original,
            "rewritten": self.rewritten,
            "expanded_queries": list(self.expanded_queries),
            "keywords": list(self.keywords),
            "used_history": bool(self.used_history),
            "expansions": list(self.expansions),
            "history_question": self.history_question,
        }


class QueryRewriter:
    """规则式查询改写器：追问补全 + 别名扩展 + 多查询生成。

    改写流程（三步，全部可解释）：
    1. **追问补全**：`is_follow_up` 为真时，把历史里的上一个问题与当前问题拼接，
       得到 `rewritten`，让脱离上下文无法检索的短问句重新带上主题；
    2. **关键词抽取**：对 `rewritten` 抽关键词，供词面重排与白盒展示使用；
    3. **别名扩展**：扫描 `alias_map` 的键在 `rewritten` 中出现的顺序，
       每个命中键生成一条变体查询 `rewritten + 扩展词`，最多 `max_queries` 条，
       由上层做多查询 RRF 融合（只看排名，不需要调权重）。
    """

    def __init__(
        self,
        alias_map: dict[str, list[str]] | None = None,
        max_queries: int = 3,
    ) -> None:
        self.alias_map: dict[str, list[str]] = dict(alias_map) if alias_map is not None else dict(DEFAULT_ALIAS_MAP)
        self.max_queries: int = max(1, int(max_queries))

    def _match_aliases(self, text: str) -> list[tuple[int, str, list[str]]]:
        """按"键在文本中出现的先后顺序"返回命中的 (位置, 键, 扩展词列表)。"""
        lowered = str(text or "").lower()
        hits: list[tuple[int, str, list[str]]] = []
        for key, aliases in self.alias_map.items():
            if not key or not aliases:
                continue
            position = lowered.find(str(key).lower())
            if position >= 0:
                hits.append((position, str(key), [str(item) for item in aliases if str(item).strip()]))
        hits.sort(key=lambda item: (item[0], -len(item[1])))
        return hits

    def rewrite(
        self,
        question: str,
        history: Sequence[object] | None = None,
        expand: bool = True,
    ) -> QueryPlan:
        """生成查询改写计划。

        Args:
            question: 用户原始问题。
            history: 历史问答记录（dict 取 question/content 字段，str 直接使用）。
            expand: 是否做别名扩展（False 时只保留 `rewritten` 一条查询）。

        Returns:
            QueryPlan；问题为空时返回全空计划（`expanded_queries` 为空列表）。
        """
        original = str(question or "").strip()
        if not original:
            return QueryPlan(
                original="",
                rewritten="",
                expanded_queries=[],
                keywords=[],
                used_history=False,
            )

        used_history = False
        history_question = ""
        rewritten = original
        if history and is_follow_up(original, history):
            last_question = ""
            for entry in reversed(list(history)):
                last_question = _history_question(entry)
                if last_question:
                    break
            if last_question:
                rewritten = f"{last_question} {original}"
                used_history = True
                history_question = last_question

        keywords = extract_keywords(rewritten)

        expanded_queries: list[str] = [rewritten]
        expansions: list[str] = []
        if expand:
            for _, key, aliases in self._match_aliases(rewritten):
                if len(expanded_queries) >= self.max_queries:
                    break
                variant = f"{rewritten} {' '.join(aliases[:2])}".strip()
                if variant and variant not in expanded_queries:
                    expanded_queries.append(variant)
                    expansions.append(key)

        return QueryPlan(
            original=original,
            rewritten=rewritten,
            expanded_queries=expanded_queries,
            keywords=keywords,
            used_history=used_history,
            expansions=expansions,
            history_question=history_question,
        )
