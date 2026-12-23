"""pytest 公共 fixtures。

约定：
- 所有临时文件都写在 pytest 的 `tmp_path` 中，绝不写入仓库的 output 目录；
- 大模型调用使用本地 mock HTTP 服务（127.0.0.1 随机端口），不访问外网；
- 不触发任何模型训练。
"""

from __future__ import annotations

import json
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from rag.chunker import Chunk, Document, chunk_documents
from rag.embedders import HashingEmbedder
from rag.pipeline import RAGPipeline

# 仓库根目录（tests/ 的上一级），用于定位内置文档与评测集
REPO_ROOT = Path(__file__).resolve().parents[1]

# 内置知识库文档目录（只读使用）
BUILTIN_DOC_DIRS = ["docs", "data/rag_docs"]
# 内置评测集
BUILTIN_EVAL_PATH = REPO_ROOT / "data" / "rag_eval.json"
# 仓库里预构建的索引目录（只读使用；不存在时相关用例会 skip）
BUILTIN_INDEX_DIR = REPO_ROOT / "output" / "rag_index"

# 测试用小型知识库：3 篇文档，主题互不重叠，便于断言"命中了正确的文档"
_SMALL_DOCS = (
    (
        "doc-rag",
        "RAG 简介",
        "kb/rag.md",
        "# RAG 简介\n\n"
        "RAG 把检索与大模型生成结合起来，先从知识库召回片段，再把片段作为证据交给大模型。\n"
        "这样可以减少大模型的幻觉问题，并让答案可以溯源到具体来源。\n\n"
        "## 混合检索\n\n"
        "混合检索同时使用向量检索与 BM25 关键词检索，再用 RRF 融合两路排名。\n"
        "RRF 的公式是对每一路取 1/(k+rank) 后求和，常用 k 取 60。\n",
    ),
    (
        "doc-bm25",
        "BM25 检索",
        "kb/bm25.md",
        "# BM25 检索\n\n"
        "BM25 是一种基于词频的稀疏检索算法，公式中的 k1 控制词频饱和，b 控制文档长度归一化。\n"
        "常用参数是 k1 取 1.2 到 2.0，b 取 0.75。\n",
    ),
    (
        "doc-mmr",
        "MMR 重排",
        "kb/mmr.md",
        "# MMR 重排\n\n"
        "MMR 在相关性与多样性之间做权衡，lambda 越大越偏向相关性，lambda 等于 1 时退化为按相关性排序。\n"
        "分块时 chunk size 与 overlap 需要权衡，overlap 过大会带来冗余。\n",
    ),
)


class FakeDualEncoderEngine:
    """假的双塔引擎：只实现 DualEncoderEmbedder 需要的 duck typing 接口。

    - `encode` 返回**未归一化**的向量（刻意放大 3 倍），用于验证向量器会做 L2 归一化；
    - 同一文本始终得到同一向量（基于 crc32 播种），因此检索结果可复现；
    - 不带 `batch_size` 之外的多余依赖，也不 import torch。
    """

    def __init__(self, embed_dim: int = 8, model_type: str = "fake") -> None:
        self.embed_dim = embed_dim
        self.model_type = model_type
        self.encode_calls = 0

    def encode(self, texts, batch_size: int = 64) -> np.ndarray:
        """把文本编码为未归一化的 float32 矩阵。"""
        self.encode_calls += 1
        rows = []
        for text in texts:
            seed = zlib.crc32(str(text).encode("utf-8"))
            rng = np.random.default_rng(seed)
            rows.append(rng.normal(size=self.embed_dim) * 3.0)
        if not rows:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        return np.asarray(rows, dtype=np.float32)


class _MockLLMServer:
    """本地 mock 的 OpenAI 兼容 `/chat/completions` 服务。"""

    def __init__(self) -> None:
        self.state: dict = {"mode": "ok", "requests": []}
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._build_handler())
        self._httpd.daemon_threads = True
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self._thread.start()

    @property
    def base_url(self) -> str:
        """形如 http://127.0.0.1:<port>/v1 的地址。"""
        return f"http://127.0.0.1:{self.port}/v1"

    @property
    def requests(self) -> list[dict]:
        """已收到的请求记录（path / headers / JSON body）。"""
        return self.state["requests"]

    def set_mode(self, mode: str) -> None:
        """切换响应模式：ok / unauthorized / bad_json / empty_content。"""
        self.state["mode"] = mode

    def close(self) -> None:
        """停止服务并释放端口。"""
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)

    def _build_handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # noqa: D102 - 关闭测试期间的请求日志
                return

            def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler 约定
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length).decode("utf-8", errors="replace")
                try:
                    payload = json.loads(raw) if raw else {}
                except json.JSONDecodeError:
                    payload = {}
                server.state["requests"].append(
                    {
                        "path": self.path,
                        "authorization": self.headers.get("Authorization", ""),
                        "content_type": self.headers.get("Content-Type", ""),
                        "payload": payload,
                    }
                )

                mode = server.state["mode"]
                if mode == "unauthorized":
                    body = json.dumps({"error": {"message": "invalid api key"}}).encode("utf-8")
                    self._respond(401, body)
                elif mode == "bad_json":
                    self._respond(200, b"<html>not a json</html>")
                elif mode == "empty_content":
                    body = json.dumps({"choices": [{"message": {"content": "   "}}]}).encode("utf-8")
                    self._respond(200, body)
                else:
                    body = json.dumps(
                        {
                            "choices": [
                                {"message": {"role": "assistant", "content": "RAG 通过检索外部知识减少幻觉 [1]。"}}
                            ]
                        },
                        ensure_ascii=False,
                    ).encode("utf-8")
                    self._respond(200, body)

            def _respond(self, code: int, body: bytes) -> None:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        return Handler


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """仓库根目录。"""
    return REPO_ROOT


@pytest.fixture
def small_documents() -> list[Document]:
    """3 篇主题互不重叠的小文档（每个用例拿到独立副本）。"""
    return [
        Document(doc_id=doc_id, title=title, source=source, text=text)
        for doc_id, title, source, text in _SMALL_DOCS
    ]


@pytest.fixture
def small_chunks(small_documents: list[Document]) -> list[Chunk]:
    """小文档按 chunk_size=200 / overlap=50 切出的片段列表。"""
    return chunk_documents(small_documents, chunk_size=200, overlap=50)


@pytest.fixture
def fake_engine() -> FakeDualEncoderEngine:
    """默认的假双塔引擎（8 维，model_type=fake）。"""
    return FakeDualEncoderEngine(embed_dim=8, model_type="fake")


@pytest.fixture
def built_pipeline(small_documents: list[Document]) -> RAGPipeline:
    """已建好索引（哈希向量器）的管线，索引只存在内存里。"""
    pipeline = RAGPipeline(HashingEmbedder(dim=256), chunk_size=200, chunk_overlap=50)
    pipeline.build_index(small_documents, chunk_size=200, chunk_overlap=50)
    return pipeline


@pytest.fixture
def mock_llm_server():
    """启动本地 mock 大模型服务，用例结束后自动关闭。"""
    server = _MockLLMServer()
    try:
        yield server
    finally:
        server.close()
