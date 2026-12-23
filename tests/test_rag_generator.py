"""generator 模块单元测试：Prompt 组装、离线抽取式生成与 OpenAI 兼容生成器。"""

from __future__ import annotations

import socket

import pytest

from rag.chunker import Chunk
from rag.generator import (
    SYSTEM_PROMPT,
    ExtractiveGenerator,
    GeneratorError,
    OpenAICompatibleGenerator,
    build_prompt,
    get_generator,
)
from rag.retrievers import RetrievedChunk


def _context(index: int, text: str, title: str = "RAG 手册", source: str = "kb/rag.md") -> RetrievedChunk:
    """构造一条召回证据。"""
    chunk = Chunk(
        chunk_id=f"doc::chunk-{index:03d}",
        doc_id="doc",
        title=title,
        source=source,
        section="",
        position=index,
        text=text,
    )
    return RetrievedChunk(chunk=chunk, score=1.0 / (index + 1), rank=index + 1, retriever="hybrid")


def _free_port() -> int:
    """取一个当前空闲的本机端口（用于模拟连接失败）。"""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# -------------------------------------------------------------------- build_prompt
def test_build_prompt_numbers_contexts_and_appends_question():
    """资料按 [编号] 编号，问题与引用要求都出现在 user prompt 里。"""
    contexts = [_context(0, "RAG 通过检索外部知识减少幻觉。"), _context(1, "BM25 用 k1 控制词频饱和。")]
    system_prompt, user_prompt = build_prompt("RAG 如何减少幻觉？", contexts)

    assert system_prompt == SYSTEM_PROMPT
    assert "[1] RAG 手册（kb/rag.md）" in user_prompt
    assert "[2] RAG 手册（kb/rag.md）" in user_prompt
    assert "RAG 通过检索外部知识减少幻觉。" in user_prompt
    assert "问题：RAG 如何减少幻觉？" in user_prompt
    assert "编号" in user_prompt


def test_build_prompt_without_contexts_still_contains_question():
    """没有召回证据时仍返回可用的 prompt，并明确要求不要编造。"""
    system_prompt, user_prompt = build_prompt("RAG 如何减少幻觉？", [])

    assert system_prompt == SYSTEM_PROMPT
    assert "问题：RAG 如何减少幻觉？" in user_prompt
    assert "无法从知识库确定" in user_prompt
    assert "[1]" not in user_prompt


def test_build_prompt_handles_none_question():
    """问题为 None 时不抛异常，编号资料仍然完整。"""
    _, user_prompt = build_prompt(None, [_context(0, "正文内容。")])
    assert "[1]" in user_prompt
    assert "问题：" in user_prompt


# -------------------------------------------------------------- ExtractiveGenerator
def test_extractive_generator_answers_with_citations():
    """离线抽取式回答应包含引用编号与离线模式说明。"""
    generator = ExtractiveGenerator()
    contexts = [_context(0, "RAG 通过检索外部知识减少幻觉。\n它还让答案可以溯源。")]

    answer = generator.generate("RAG 为什么能减少幻觉？", contexts)

    assert answer.generator_name == "extractive"
    assert answer.used_fallback is False
    assert answer.warning == ""
    assert "[1]" in answer.text
    assert "离线抽取模式" in answer.text
    assert "RAG" in answer.text


def test_extractive_generator_without_contexts_returns_fixed_message():
    """没有召回证据时返回固定提示文案。"""
    answer = ExtractiveGenerator().generate("任意问题", [])
    assert "没有检索到" in answer.text
    assert answer.generator_name == "extractive"


def test_extractive_generator_respects_max_sentences():
    """max_sentences 控制答案里最多引用多少条片段。"""
    contexts = [_context(index, f"第{index}条资料说明了检索流程。") for index in range(6)]
    answer = ExtractiveGenerator(max_sentences=2).generate("检索流程是什么？", contexts)

    cited = [line for line in answer.text.split("\n") if line.strip()[:1].isdigit()]
    assert len(cited) == 2
    assert "[1]" in answer.text
    assert "[3]" not in answer.text


def test_extractive_generator_falls_back_to_chunk_prefix():
    """片段里没有合格句子时退化为截取片段前缀，仍然给出可读答案。"""
    answer = ExtractiveGenerator().generate("问题", [_context(0, "短。")])
    assert "短。" in answer.text


# ------------------------------------------------------- OpenAICompatibleGenerator
def test_openai_generator_returns_content_and_builds_request(mock_llm_server):
    """成功路径：解析 choices[0].message.content，并校验请求路径 / 鉴权头 / JSON body。"""
    generator = OpenAICompatibleGenerator(
        base_url=mock_llm_server.base_url,
        api_key="test-key",
        model="mock-model",
        temperature=0.3,
    )
    contexts = [_context(0, "RAG 通过检索外部知识减少幻觉。")]

    answer = generator.generate("RAG 如何减少幻觉？", contexts)

    assert answer.generator_name == "openai_compatible:mock-model"
    assert answer.text == "RAG 通过检索外部知识减少幻觉 [1]。"
    assert answer.used_fallback is False

    assert len(mock_llm_server.requests) == 1
    request = mock_llm_server.requests[0]
    assert request["path"] == "/v1/chat/completions"
    assert request["authorization"] == "Bearer test-key"
    assert "application/json" in request["content_type"]
    payload = request["payload"]
    assert payload["model"] == "mock-model"
    assert payload["temperature"] == pytest.approx(0.3)
    assert payload["stream"] is False
    assert [message["role"] for message in payload["messages"]] == ["system", "user"]
    assert "问题：RAG 如何减少幻觉？" in payload["messages"][1]["content"]


def test_openai_generator_endpoint_strips_trailing_slash():
    """base_url 末尾的斜杠不会产生双斜杠路径。"""
    generator = OpenAICompatibleGenerator(base_url="http://127.0.0.1:1/v1/", api_key="k")
    assert generator.endpoint == "http://127.0.0.1:1/v1/chat/completions"


def test_openai_generator_without_api_key_raises_before_request(mock_llm_server):
    """未配置 API Key 时直接抛 GeneratorError，不发出任何请求。"""
    generator = OpenAICompatibleGenerator(base_url=mock_llm_server.base_url, api_key="")
    with pytest.raises(GeneratorError, match="API Key"):
        generator.generate("问题", [_context(0, "正文。")])
    assert mock_llm_server.requests == []


def test_openai_generator_http_error_raises_generator_error(mock_llm_server):
    """HTTP 401 应转换为 GeneratorError，并带上状态码。"""
    mock_llm_server.set_mode("unauthorized")
    generator = OpenAICompatibleGenerator(
        base_url=mock_llm_server.base_url,
        api_key="bad-key",
        model="mock-model",
    )
    with pytest.raises(GeneratorError, match="401"):
        generator.generate("问题", [_context(0, "正文。")])


def test_openai_generator_bad_json_raises_generator_error(mock_llm_server):
    """响应不是合法 JSON 时抛 GeneratorError。"""
    mock_llm_server.set_mode("bad_json")
    generator = OpenAICompatibleGenerator(
        base_url=mock_llm_server.base_url,
        api_key="test-key",
        model="mock-model",
    )
    with pytest.raises(GeneratorError, match="无法解析"):
        generator.generate("问题", [_context(0, "正文。")])


def test_openai_generator_empty_content_raises_generator_error(mock_llm_server):
    """模型返回空内容时抛 GeneratorError。"""
    mock_llm_server.set_mode("empty_content")
    generator = OpenAICompatibleGenerator(
        base_url=mock_llm_server.base_url,
        api_key="test-key",
        model="mock-model",
    )
    with pytest.raises(GeneratorError, match="空内容"):
        generator.generate("问题", [_context(0, "正文。")])


def test_openai_generator_connection_error_raises_generator_error():
    """无法连接服务时抛 GeneratorError（不泄露原始异常类型）。"""
    port = _free_port()
    generator = OpenAICompatibleGenerator(
        base_url=f"http://127.0.0.1:{port}/v1",
        api_key="test-key",
        model="mock-model",
        timeout=5,
    )
    with pytest.raises(GeneratorError):
        generator.generate("问题", [_context(0, "正文。")])


def test_openai_generator_reads_environment_defaults(monkeypatch):
    """未显式传参时从 RAG_LLM_* 环境变量读取配置。"""
    monkeypatch.setenv("RAG_LLM_BASE_URL", "http://127.0.0.1:9999/v1")
    monkeypatch.setenv("RAG_LLM_API_KEY", "env-key")
    monkeypatch.setenv("RAG_LLM_MODEL", "env-model")

    generator = OpenAICompatibleGenerator()

    assert generator.base_url == "http://127.0.0.1:9999/v1"
    assert generator.api_key == "env-key"
    assert generator.model == "env-model"
    assert generator.generator_name == "openai_compatible:env-model"


# --------------------------------------------------------------------- get_generator
def test_get_generator_returns_extractive_by_default():
    """默认 provider 为 extractive。"""
    generator = get_generator()
    assert isinstance(generator, ExtractiveGenerator)
    assert generator.generator_name == "extractive"


def test_get_generator_returns_openai_compatible_with_kwargs():
    """openai provider 透传构造参数。"""
    generator = get_generator(
        "openai",
        base_url="http://127.0.0.1:9999/v1",
        api_key="test-key",
        model="mock-model",
        temperature=0.5,
    )
    assert isinstance(generator, OpenAICompatibleGenerator)
    assert generator.model == "mock-model"
    assert generator.api_key == "test-key"
    assert generator.temperature == pytest.approx(0.5)


@pytest.mark.parametrize("provider", ["unknown", "", "huggingface", None])
def test_get_generator_rejects_unknown_provider(provider):
    """未知 provider 必须抛 ValueError。"""
    with pytest.raises(ValueError, match="未知的生成器类型"):
        get_generator(provider)
