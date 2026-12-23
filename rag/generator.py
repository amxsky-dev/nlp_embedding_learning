"""生成器模块：Prompt 组装 + 离线抽取式生成 + OpenAI 兼容大模型生成。

设计原则：
1. 默认使用 `ExtractiveGenerator`（离线抽取式），保证"零配置、零 API Key"即可跑通 RAG 全链路；
2. `OpenAICompatibleGenerator` 仅用标准库 `urllib.request` 实现，不引入新依赖（KISS）；
3. 大模型调用失败时由 `RAGPipeline` 捕获 `GeneratorError` 并自动回退到离线抽取，界面不崩溃。

本模块不 import streamlit / torch。
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Sequence

from .retrievers import RetrievedChunk, tokenize

# 系统提示词：约束大模型"只依据资料回答 + 用编号引用 + 不知道就说不知道"
SYSTEM_PROMPT = (
    "你是一个严谨的知识库问答助手。请严格遵守以下规则：\n"
    "1. 只依据用户提供的资料回答问题，不要使用资料之外的知识，也不要编造事实；\n"
    "2. 引用资料时在句末标注编号，例如 [1]、[2]；\n"
    "3. 如果资料不足以回答该问题，请明确说明“无法从知识库确定”，不要猜测；\n"
    "4. 使用简体中文回答，条理清晰、简洁。"
)

_OFFLINE_HEADER = "根据知识库检索结果整理（离线抽取模式，未调用大模型）："
_EMPTY_CONTEXT_ANSWER = "知识库中没有检索到与该问题相关的内容，请尝试调整问题或先构建知识库。"


class GeneratorError(Exception):
    """生成阶段异常（网络、鉴权、响应格式等），由上层决定是否回退。"""


@dataclass
class GeneratedAnswer:
    """生成结果。"""

    text: str
    generator_name: str
    used_fallback: bool = False
    warning: str = ""


def build_prompt(question: str, contexts: Sequence[RetrievedChunk]) -> tuple[str, str]:
    """组装 (system_prompt, user_prompt)。

    资料按 `[编号] 标题（来源）` + 正文 的格式拼接，编号与界面上的"召回证据"一一对应，
    这样回答里的 [1]、[2] 就能直接回溯到具体片段（可溯源）。
    """
    question_text = (question or "").strip()
    items = list(contexts or [])
    if not items:
        user_prompt = (
            "知识库中没有检索到任何资料。\n\n"
            f"问题：{question_text}\n\n"
            "请直接说明无法从知识库确定答案，不要编造内容。"
        )
        return SYSTEM_PROMPT, user_prompt

    lines: list[str] = []
    for number, item in enumerate(items, start=1):
        chunk = item.chunk
        lines.append(f"[{number}] {chunk.title}（{chunk.source}）")
        lines.append(chunk.text.strip())
        lines.append("")
    context_block = "\n".join(lines).strip()

    user_prompt = (
        "以下是检索到的资料：\n\n"
        f"{context_block}\n\n"
        f"问题：{question_text}\n\n"
        "请依据上述资料作答，并用 [编号] 标注引用。"
    )
    return SYSTEM_PROMPT, user_prompt


def _split_sentences(text: str) -> list[str]:
    """把片段文本切成候选句子（去掉 Markdown 标题井号，保留可读内容）。"""
    sentences: list[str] = []
    for raw_line in (text or "").split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        line = line.lstrip("#").strip()
        if not line:
            continue
        buffer = ""
        for index, char in enumerate(line):
            buffer += char
            if char in "。！？!?；;":
                candidate = buffer.strip()
                if candidate:
                    sentences.append(candidate)
                buffer = ""
            elif char == "." and (index + 1 == len(line) or line[index + 1].isspace()):
                candidate = buffer.strip()
                if candidate:
                    sentences.append(candidate)
                buffer = ""
        candidate = buffer.strip()
        if candidate:
            sentences.append(candidate)
    return sentences


class ExtractiveGenerator:
    """离线抽取式"生成器"：不调用大模型，直接从召回片段里挑最相关的句子。

    打分方式（白盒化）：句子 token 与问题 token 的交集数量，交集越多越靠前；
    每个片段最多贡献 1 句，最终按片段排名顺序输出，并标注 [编号] 便于溯源。
    """

    def __init__(self, max_sentences: int = 4) -> None:
        self.max_sentences = max(1, int(max_sentences))
        self.generator_name = "extractive"

    def _pick_sentence(self, question_tokens: set[str], chunk_text: str) -> str:
        """从单个片段里挑出与问题重叠度最高的句子。"""
        candidates = [sentence for sentence in _split_sentences(chunk_text) if len(sentence) >= 4]
        if not candidates:
            return ""
        best_sentence = ""
        best_key = (-1.0, 0)
        for sentence in candidates:
            tokens = tokenize(sentence)
            if not tokens:
                continue
            overlap = len(set(tokens) & question_tokens)
            key = (float(overlap), -len(sentence))
            if key > best_key:
                best_key = key
                best_sentence = sentence
        return best_sentence

    def generate(self, question: str, contexts: Sequence[RetrievedChunk]) -> GeneratedAnswer:
        """从召回片段中抽取句子拼出答案。"""
        items = list(contexts or [])
        if not items:
            return GeneratedAnswer(text=_EMPTY_CONTEXT_ANSWER, generator_name=self.generator_name)

        question_tokens = set(tokenize(question))
        lines: list[str] = [_OFFLINE_HEADER]
        count = 0
        for number, item in enumerate(items, start=1):
            if count >= self.max_sentences:
                break
            sentence = self._pick_sentence(question_tokens, item.chunk.text)
            if not sentence:
                # 片段里没有合格句子时，退化为截取片段前 120 字
                sentence = item.chunk.text.strip().replace("\n", " ")[:120]
            if not sentence:
                continue
            count += 1
            lines.append(f"{count}. {sentence} [{number}]")

        if count == 0:
            return GeneratedAnswer(text=_EMPTY_CONTEXT_ANSWER, generator_name=self.generator_name)
        return GeneratedAnswer(text="\n".join(lines), generator_name=self.generator_name)


class OpenAICompatibleGenerator:
    """OpenAI 兼容 `/chat/completions` 接口的大模型生成器（仅用标准库实现）。

    默认从环境变量读取配置：
    - `RAG_LLM_BASE_URL`（默认 https://api.openai.com/v1）
    - `RAG_LLM_API_KEY`（无默认值，为空时调用会抛 GeneratorError）
    - `RAG_LLM_MODEL`（默认 gpt-4o-mini）

    也允许把 base_url 指向本地 mock 服务，方便离线测试。
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        timeout: int = 60,
    ) -> None:
        self.base_url = (base_url or os.environ.get("RAG_LLM_BASE_URL") or "https://api.openai.com/v1").strip()
        if api_key is None:
            api_key = os.environ.get("RAG_LLM_API_KEY", "")
        self.api_key = (api_key or "").strip()
        self.model = (model or os.environ.get("RAG_LLM_MODEL") or "gpt-4o-mini").strip()
        self.temperature = float(temperature)
        self.timeout = int(timeout)
        self.generator_name = f"openai_compatible:{self.model}"

    @property
    def endpoint(self) -> str:
        """拼接最终的 chat/completions 地址。"""
        return f"{self.base_url.rstrip('/')}/chat/completions"

    def generate(self, question: str, contexts: Sequence[RetrievedChunk]) -> GeneratedAnswer:
        """调用大模型生成带引用的回答。

        Raises:
            GeneratorError: 未配置 API Key、网络异常、HTTP 错误、响应无法解析等。
        """
        if not self.api_key:
            raise GeneratorError("未配置 API Key，请在侧边栏填写，或设置环境变量 RAG_LLM_API_KEY")

        system_prompt, user_prompt = build_prompt(question, contexts)
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "stream": False,
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=data,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:  # noqa: BLE001 - 读取错误响应体失败不影响主错误信息
                detail = ""
            raise GeneratorError(f"大模型 API 请求失败: {exc.code} {detail}".strip()) from exc
        except urllib.error.URLError as exc:
            raise GeneratorError(f"无法连接大模型 API（{self.base_url}）: {exc.reason}") from exc
        except TimeoutError as exc:
            raise GeneratorError(f"大模型 API 请求超时（{self.timeout} 秒）") from exc
        except OSError as exc:
            raise GeneratorError(f"大模型 API 网络异常: {exc}") from exc

        try:
            parsed = json.loads(body)
            content = parsed["choices"][0]["message"]["content"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            snippet = body[:300].replace("\n", " ")
            raise GeneratorError(f"大模型返回内容无法解析（预期 choices[0].message.content）: {snippet}") from exc

        text = (content or "").strip()
        if not text:
            raise GeneratorError("大模型返回了空内容")
        return GeneratedAnswer(text=text, generator_name=self.generator_name)


def get_generator(provider: str = "extractive", **kwargs: object) -> object:
    """按 provider 构造生成器。

    Args:
        provider: `"extractive"` 或 `"openai"`。
        **kwargs: 透传给 `OpenAICompatibleGenerator` 的参数（base_url / api_key / model / temperature）。

    Raises:
        ValueError: 未知的 provider。
    """
    key = str(provider or "").strip().lower()
    if key == "extractive":
        return ExtractiveGenerator()
    if key == "openai":
        return OpenAICompatibleGenerator(**kwargs)  # type: ignore[arg-type]
    raise ValueError(f"未知的生成器类型: {provider}，可选值为 extractive / openai")
