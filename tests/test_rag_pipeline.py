"""pipeline 模块单元测试：建库、检索、生成回退、持久化与加载校验。"""

from __future__ import annotations

import json
import zlib

import numpy as np
import pytest

from rag.chunker import Document
from rag.embedders import DualEncoderEmbedder, HashingEmbedder
from rag.generator import ExtractiveGenerator, GeneratorError, OpenAICompatibleGenerator
from rag.pipeline import RAGIndexError, RAGPipeline

MODES = ("vector", "bm25", "hybrid")


class _BrokenGenerator:
    """总是失败的假生成器，用于验证管线的自动回退逻辑。"""

    generator_name = "broken"

    def generate(self, question, contexts):
        raise GeneratorError("模拟大模型不可用")


class _RuntimeErrorGenerator:
    """抛非 GeneratorError 异常，验证兜底保护同样生效。"""

    generator_name = "broken-runtime"

    def generate(self, question, contexts):
        raise RuntimeError("模拟未知内部异常")


class _FakeEngine:
    """假双塔引擎：只提供 embed_dim / model_type / encode 三个 duck typing 属性。

    encode 返回未归一化向量，同一文本得到同一向量（按 crc32 播种），因此检索可复现。
    """

    def __init__(self, embed_dim: int = 8, model_type: str = "fake") -> None:
        self.embed_dim = embed_dim
        self.model_type = model_type

    def encode(self, texts, batch_size: int = 64) -> np.ndarray:
        rows = []
        for text in texts:
            rng = np.random.default_rng(zlib.crc32(str(text).encode("utf-8")))
            rows.append(rng.normal(size=self.embed_dim) * 3.0)
        if not rows:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        return np.asarray(rows, dtype=np.float32)


# ------------------------------------------------------------------ 未建库 / 参数校验
def test_search_before_build_raises_index_error():
    """未建库时 search 必须抛 RAGIndexError。"""
    pipeline = RAGPipeline(HashingEmbedder(dim=32))
    assert pipeline.is_ready is False
    assert pipeline.stats is None
    with pytest.raises(RAGIndexError, match="尚未构建"):
        pipeline.search("RAG 是什么")


def test_answer_before_build_raises_index_error():
    """未建库时 answer 必须抛 RAGIndexError。"""
    pipeline = RAGPipeline(HashingEmbedder(dim=32))
    with pytest.raises(RAGIndexError):
        pipeline.answer("RAG 是什么")


def test_save_before_build_raises_index_error(tmp_path):
    """未建库时 save 必须抛 RAGIndexError，且不产生索引文件。"""
    pipeline = RAGPipeline(HashingEmbedder(dim=32))
    with pytest.raises(RAGIndexError, match="尚未构建"):
        pipeline.save(tmp_path / "index")
    assert not (tmp_path / "index").exists()


def test_build_index_rejects_empty_documents():
    """没有任何可用文档时 build_index 抛 RAGIndexError。"""
    pipeline = RAGPipeline(HashingEmbedder(dim=32))
    with pytest.raises(RAGIndexError, match="没有可用的文档"):
        pipeline.build_index([])
    with pytest.raises(RAGIndexError, match="没有可用的文档"):
        pipeline.build_index([Document("d", "t", "kb/x.md", "   ")])


def test_build_index_rejects_invalid_chunk_params():
    """分块重叠不小于分块大小时抛 RAGIndexError。"""
    pipeline = RAGPipeline(HashingEmbedder(dim=32))
    documents = [Document("d", "t", "kb/x.md", "# 标题\n正文内容。")]
    with pytest.raises(RAGIndexError, match="重叠"):
        pipeline.build_index(documents, chunk_size=100, chunk_overlap=100)


# ---------------------------------------------------------------------- build_index
def test_build_index_returns_stats(small_documents):
    """build_index 返回的 IndexStats 字段应与文档 / 分块参数一致。"""
    pipeline = RAGPipeline(HashingEmbedder(dim=128), chunk_size=200, chunk_overlap=50)
    stats = pipeline.build_index(small_documents, chunk_size=200, chunk_overlap=50)

    assert stats.num_docs == 3
    assert stats.num_chunks == len(pipeline.chunks)
    assert stats.num_chunks > stats.num_docs, "每篇文档应被切成多个片段"
    assert stats.embedder_name == "hashing:128"
    assert stats.embed_dim == 128
    assert stats.chunk_size == 200
    assert stats.chunk_overlap == 50
    assert stats.sources == ["kb/bm25.md", "kb/mmr.md", "kb/rag.md"]
    assert pipeline.is_ready is True
    assert pipeline.stats is stats


def test_build_index_overrides_pipeline_chunk_params(small_documents):
    """build_index 传入的分块参数会覆盖构造时的默认值。"""
    pipeline = RAGPipeline(HashingEmbedder(dim=64), chunk_size=400, chunk_overlap=80)
    pipeline.build_index(small_documents, chunk_size=120, chunk_overlap=20)

    assert pipeline.chunk_size == 120
    assert pipeline.chunk_overlap == 20
    assert pipeline.stats.chunk_size == 120


def test_build_index_is_repeatable(small_documents):
    """重复建库不会累积旧片段。"""
    pipeline = RAGPipeline(HashingEmbedder(dim=64), chunk_size=200, chunk_overlap=50)
    first = pipeline.build_index(small_documents, chunk_size=200, chunk_overlap=50)
    second = pipeline.build_index(small_documents, chunk_size=200, chunk_overlap=50)
    assert first.num_chunks == second.num_chunks == len(pipeline.chunks)


# --------------------------------------------------------------------------- search
@pytest.mark.parametrize("mode", MODES)
def test_search_returns_ranked_results_within_top_k(built_pipeline, mode):
    """三种模式都返回不超过 top_k 条结果，且 rank 从 1 开始连续递增。"""
    results = built_pipeline.search("BM25 的 k1 参数控制什么", top_k=3, mode=mode)

    assert results, f"{mode} 模式应有召回结果"
    assert len(results) <= 3
    assert [item.rank for item in results] == list(range(1, len(results) + 1))
    assert all(item.chunk is not None for item in results)
    assert all(item.retriever == mode for item in results)


def test_search_vector_scores_are_descending(built_pipeline):
    """向量检索结果按余弦分数降序排列。"""
    results = built_pipeline.search("MMR 的 lambda 权衡多样性", top_k=4, mode="vector")
    scores = [item.score for item in results]
    assert scores == sorted(scores, reverse=True)
    assert all(item.vector_score is not None and item.bm25_score is None for item in results)


def test_search_bm25_scores_are_descending(built_pipeline):
    """BM25 检索结果按 BM25 分数降序排列。"""
    results = built_pipeline.search("RRF 融合排名", top_k=4, mode="bm25")
    scores = [item.score for item in results]
    assert scores == sorted(scores, reverse=True)
    assert all(item.bm25_score is not None and item.vector_score is None for item in results)


def test_search_hybrid_fills_both_scores(built_pipeline):
    """混合检索会同时回填向量分与 BM25 分，便于白盒展示。"""
    results = built_pipeline.search("BM25 的 k1 参数控制什么", top_k=3, mode="hybrid")
    assert results
    for item in results:
        assert item.vector_score is not None
        assert item.bm25_score is not None


@pytest.mark.parametrize("mode", MODES)
def test_search_hits_expected_document(built_pipeline, mode):
    """查询 BM25 相关问题时应召回 bm25.md 的片段。"""
    results = built_pipeline.search("BM25 公式中的 k1 控制词频饱和", top_k=3, mode=mode)
    assert results
    assert results[0].chunk.source.endswith("bm25.md")


def test_search_hybrid_hits_rag_document(built_pipeline):
    """查询"幻觉"相关问题时混合检索应召回 rag.md 的片段。"""
    results = built_pipeline.search("RAG 如何减少大模型的幻觉", top_k=3, mode="hybrid")
    assert results
    assert results[0].chunk.source.endswith("rag.md")


def test_search_invalid_mode_raises_value_error(built_pipeline):
    """非法检索模式必须抛 ValueError。"""
    with pytest.raises(ValueError, match="不支持的检索模式"):
        built_pipeline.search("任意查询", top_k=3, mode="dense")


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_search_blank_query_returns_empty(built_pipeline, query):
    """空查询返回空列表，不抛异常。"""
    assert built_pipeline.search(query, top_k=5) == []


@pytest.mark.parametrize("top_k", [0, -1])
def test_search_non_positive_top_k_returns_empty(built_pipeline, top_k):
    """top_k <= 0 返回空列表。"""
    assert built_pipeline.search("BM25 k1", top_k=top_k) == []


def test_search_with_mmr_returns_results(built_pipeline):
    """开启 MMR 重排后仍返回不超过 top_k 的结果，rank 连续。"""
    results = built_pipeline.search("检索 排名 融合", top_k=3, mode="hybrid", use_mmr=True, mmr_lambda=0.5)

    assert results
    assert len(results) <= 3
    assert [item.rank for item in results] == list(range(1, len(results) + 1))
    # 重排不改变片段集合，只改变顺序
    plain = built_pipeline.search("检索 排名 融合", top_k=3, mode="hybrid")
    assert {item.chunk.chunk_id for item in results} <= {item.chunk.chunk_id for item in plain}


def test_search_candidate_k_is_respected(built_pipeline):
    """candidate_k 控制混合检索的候选池大小，不影响返回条数上限。"""
    results = built_pipeline.search("检索 排名", top_k=2, mode="hybrid", candidate_k=4)
    assert len(results) <= 2


# --------------------------------------------------------------------------- answer
def test_answer_returns_complete_result(built_pipeline):
    """离线抽取式回答返回完整的 AnswerResult（含 Prompt 与证据）。"""
    result = built_pipeline.answer("RAG 如何减少幻觉？", top_k=3, mode="hybrid")

    assert result.question == "RAG 如何减少幻觉？"
    assert result.answer
    assert result.generator_name == "extractive"
    assert result.used_fallback is False
    assert result.warning == ""
    assert result.mode == "hybrid"
    assert result.use_mmr is False
    assert result.elapsed_ms >= 0.0
    assert result.prompt_system and result.prompt_user
    assert "问题：RAG 如何减少幻觉？" in result.prompt_user
    assert result.contexts
    assert all(context.rank == index for index, context in enumerate(result.contexts, start=1))


def test_answer_records_mmr_flag(built_pipeline):
    """use_mmr 会被如实记录在结果里。"""
    result = built_pipeline.answer("检索 排名", top_k=3, use_mmr=True, mmr_lambda=0.6)
    assert result.use_mmr is True


@pytest.mark.parametrize("generator", [_BrokenGenerator(), _RuntimeErrorGenerator()])
def test_answer_falls_back_when_generator_fails(built_pipeline, generator):
    """生成器抛异常时自动回退离线抽取式，并给出 warning。"""
    result = built_pipeline.answer("RAG 如何减少幻觉？", top_k=3, generator=generator)

    assert result.used_fallback is True
    assert result.generator_name == "extractive"
    assert "回退" in result.warning
    assert result.answer, "回退后仍然要给出可读答案"


def test_answer_falls_back_when_openai_key_missing(built_pipeline):
    """未配置 API Key 的 OpenAI 生成器会触发回退，而不是让界面崩溃。"""
    generator = OpenAICompatibleGenerator(api_key="", model="mock-model")
    result = built_pipeline.answer("RAG 如何减少幻觉？", top_k=3, generator=generator)

    assert result.used_fallback is True
    assert result.generator_name == "extractive"
    assert "API Key" in result.warning


def test_answer_uses_openai_generator_when_available(built_pipeline, mock_llm_server):
    """大模型可用时直接使用其回答，不触发回退。"""
    generator = OpenAICompatibleGenerator(
        base_url=mock_llm_server.base_url,
        api_key="test-key",
        model="mock-model",
    )
    result = built_pipeline.answer("RAG 如何减少幻觉？", top_k=3, generator=generator)

    assert result.used_fallback is False
    assert result.generator_name == "openai_compatible:mock-model"
    assert result.answer == "RAG 通过检索外部知识减少幻觉 [1]。"
    assert result.warning == ""
    assert len(mock_llm_server.requests) == 1


def test_answer_with_explicit_extractive_generator(built_pipeline):
    """显式传入 ExtractiveGenerator 与默认行为一致。"""
    result = built_pipeline.answer("BM25 的 k1 参数", top_k=2, generator=ExtractiveGenerator())
    assert result.generator_name == "extractive"
    assert result.used_fallback is False


# ------------------------------------------------------------------- save / load
def test_save_writes_three_files_with_expected_meta(built_pipeline, tmp_path):
    """save 落盘 chunks.json / embeddings.npy / meta.json，meta 字段完整。"""
    index_dir = tmp_path / "rag_index"
    saved = built_pipeline.save(index_dir)

    assert saved == str(index_dir)
    assert (index_dir / "chunks.json").exists()
    assert (index_dir / "embeddings.npy").exists()
    assert (index_dir / "meta.json").exists()

    meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["embedder_name"] == "hashing:256"
    assert meta["embed_dim"] == 256
    assert meta["chunk_size"] == 200
    assert meta["chunk_overlap"] == 50
    assert meta["num_docs"] == 3
    assert meta["num_chunks"] == len(built_pipeline.chunks)
    assert meta["sources"] == ["kb/bm25.md", "kb/mmr.md", "kb/rag.md"]
    assert meta["created_at"]
    assert [doc["source"] for doc in meta["docs"]] == ["kb/rag.md", "kb/bm25.md", "kb/mmr.md"]

    chunks_payload = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
    assert len(chunks_payload) == meta["num_chunks"]
    assert set(chunks_payload[0]) == {"chunk_id", "doc_id", "title", "source", "section", "position", "text"}

    embeddings = np.load(index_dir / "embeddings.npy")
    assert embeddings.shape == (meta["num_chunks"], 256)
    assert embeddings.dtype == np.float32


def test_save_and_load_roundtrip(built_pipeline, tmp_path):
    """save -> load 往返后片段、统计信息与检索结果完全一致。"""
    index_dir = tmp_path / "rag_index"
    built_pipeline.save(index_dir)
    loaded = RAGPipeline.load(index_dir)

    assert loaded.is_ready is True
    assert [chunk.chunk_id for chunk in loaded.chunks] == [chunk.chunk_id for chunk in built_pipeline.chunks]
    assert [chunk.text for chunk in loaded.chunks] == [chunk.text for chunk in built_pipeline.chunks]
    assert loaded.stats.num_chunks == built_pipeline.stats.num_chunks
    assert loaded.stats.num_docs == built_pipeline.stats.num_docs
    assert loaded.stats.embedder_name == "hashing:256"
    assert loaded.stats.embed_dim == 256
    assert loaded.stats.chunk_size == 200
    assert loaded.stats.chunk_overlap == 50
    assert loaded.stats.sources == built_pipeline.stats.sources
    assert loaded.embedder.name == "hashing:256"

    for mode in MODES:
        before = built_pipeline.search("BM25 的 k1 参数控制什么", top_k=3, mode=mode)
        after = loaded.search("BM25 的 k1 参数控制什么", top_k=3, mode=mode)
        assert [item.chunk.chunk_id for item in after] == [item.chunk.chunk_id for item in before]
        assert [round(item.score, 4) for item in after] == [round(item.score, 4) for item in before]


def test_load_does_not_reencode_chunks(built_pipeline, tmp_path, monkeypatch):
    """加载索引时直接复用 embeddings.npy，不会重新编码片段。"""
    index_dir = tmp_path / "rag_index"
    built_pipeline.save(index_dir)
    before = built_pipeline.search("BM25 的 k1 参数", top_k=3, mode="vector")

    def _fail_encode(self, texts):
        raise AssertionError("加载索引时不应重新编码片段")

    monkeypatch.setattr(HashingEmbedder, "encode", _fail_encode)
    # 若 load 内部调用了 encode，这里会直接抛 AssertionError
    loaded = RAGPipeline.load(index_dir)
    monkeypatch.undo()

    assert len(loaded.chunks) == len(built_pipeline.chunks)
    # 检索分数与原始索引完全一致，说明复用的是落盘向量而不是重新编码
    after = loaded.search("BM25 的 k1 参数", top_k=3, mode="vector")
    assert [round(item.score, 5) for item in after] == [round(item.score, 5) for item in before]


def test_load_missing_index_dir_raises_index_error(tmp_path):
    """索引目录不存在（文件缺失）时抛 RAGIndexError。"""
    with pytest.raises(RAGIndexError, match="索引文件缺失"):
        RAGPipeline.load(tmp_path / "no-such-index")


def test_load_corrupted_chunks_json_raises_index_error(built_pipeline, tmp_path):
    """chunks.json 不是合法 JSON 时抛 RAGIndexError。"""
    index_dir = tmp_path / "rag_index"
    built_pipeline.save(index_dir)
    (index_dir / "chunks.json").write_text("{broken json", encoding="utf-8")

    with pytest.raises(RAGIndexError, match="损坏"):
        RAGPipeline.load(index_dir)


def test_load_wrong_chunks_format_raises_index_error(built_pipeline, tmp_path):
    """chunks.json 不是数组时抛 RAGIndexError。"""
    index_dir = tmp_path / "rag_index"
    built_pipeline.save(index_dir)
    (index_dir / "chunks.json").write_text("{}", encoding="utf-8")

    with pytest.raises(RAGIndexError, match="格式不正确"):
        RAGPipeline.load(index_dir)


def test_load_invalid_chunk_entry_raises_index_error(built_pipeline, tmp_path):
    """chunks.json 中存在非对象条目时抛 RAGIndexError。"""
    index_dir = tmp_path / "rag_index"
    built_pipeline.save(index_dir)
    (index_dir / "chunks.json").write_text("[1, 2, 3]", encoding="utf-8")

    with pytest.raises(RAGIndexError, match="索引片段格式不正确"):
        RAGPipeline.load(index_dir)


def test_load_empty_chunks_raises_index_error(built_pipeline, tmp_path):
    """chunks.json 为空数组时抛 RAGIndexError。"""
    index_dir = tmp_path / "rag_index"
    built_pipeline.save(index_dir)
    (index_dir / "chunks.json").write_text("[]", encoding="utf-8")

    with pytest.raises(RAGIndexError, match="没有片段"):
        RAGPipeline.load(index_dir)


def test_load_embeddings_row_mismatch_raises_index_error(built_pipeline, tmp_path):
    """向量矩阵行数与片段数量不匹配时抛 RAGIndexError。"""
    index_dir = tmp_path / "rag_index"
    built_pipeline.save(index_dir)
    embeddings = np.load(index_dir / "embeddings.npy")
    np.save(index_dir / "embeddings.npy", embeddings[:-1])

    with pytest.raises(RAGIndexError, match="不匹配"):
        RAGPipeline.load(index_dir)


def test_load_meta_dim_mismatch_raises_index_error(built_pipeline, tmp_path):
    """meta 中的 embed_dim 与 embeddings.npy 不一致时抛 RAGIndexError。"""
    index_dir = tmp_path / "rag_index"
    built_pipeline.save(index_dir)
    meta_path = index_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["embed_dim"] = 999
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(RAGIndexError, match="向量维度"):
        RAGPipeline.load(index_dir)


def test_load_with_mismatched_embedder_raises_index_error(built_pipeline, tmp_path):
    """传入的向量器与索引记录不一致时抛 RAGIndexError。"""
    index_dir = tmp_path / "rag_index"
    built_pipeline.save(index_dir)

    with pytest.raises(RAGIndexError, match="向量器与索引不一致"):
        RAGPipeline.load(index_dir, embedder=HashingEmbedder(dim=128))
    with pytest.raises(RAGIndexError, match="向量器与索引不一致"):
        RAGPipeline.load(index_dir, embedder=DualEncoderEmbedder(_FakeEngine(8)))


# ---------------------------------------------------------- 双塔向量器索引的加载约束
@pytest.fixture
def dual_pipeline(small_documents):
    """用双塔向量器构建的管线（索引只在内存里）。"""
    pipeline = RAGPipeline(DualEncoderEmbedder(_FakeEngine(8)), chunk_size=200, chunk_overlap=50)
    pipeline.build_index(small_documents, chunk_size=200, chunk_overlap=50)
    return pipeline


def test_dual_encoder_index_save_and_load_roundtrip(dual_pipeline, tmp_path):
    """双塔索引落盘后，传入匹配的 embedder 可以正常加载并检索。"""
    index_dir = tmp_path / "dual_index"
    dual_pipeline.save(index_dir)

    meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["embedder_name"] == "dual_encoder:fake:8"
    assert meta["embed_dim"] == 8

    loaded = RAGPipeline.load(index_dir, embedder=DualEncoderEmbedder(_FakeEngine(8)))
    assert loaded.embedder.name == "dual_encoder:fake:8"
    assert loaded.search("BM25 的 k1 参数", top_k=3, mode="vector")


def test_load_dual_encoder_index_without_embedder_raises(dual_pipeline, tmp_path):
    """双塔索引不传 embedder 时抛中文 RAGIndexError（无法自动重建向量器）。"""
    index_dir = tmp_path / "dual_index"
    dual_pipeline.save(index_dir)

    with pytest.raises(RAGIndexError, match="双塔"):
        RAGPipeline.load(index_dir)


def test_load_dual_encoder_index_with_different_dim_raises(dual_pipeline, tmp_path):
    """传入的双塔向量器维度不同时抛 RAGIndexError。"""
    index_dir = tmp_path / "dual_index"
    dual_pipeline.save(index_dir)

    with pytest.raises(RAGIndexError, match="向量器与索引不一致"):
        RAGPipeline.load(index_dir, embedder=DualEncoderEmbedder(_FakeEngine(16)))


def test_default_embedder_is_hashing():
    """未传 embedder 时默认使用 256 维哈希向量器。"""
    pipeline = RAGPipeline()
    assert isinstance(pipeline.embedder, HashingEmbedder)
    assert pipeline.embedder.name == "hashing:256"
    assert pipeline.chunk_size == 400 and pipeline.chunk_overlap == 80


def test_load_rebuilds_hashing_embedder_with_meta_dim(small_documents, tmp_path):
    """哈希索引加载时按 meta 维度自动重建向量器（非默认维度同样可用）。"""
    pipeline = RAGPipeline(HashingEmbedder(dim=64), chunk_size=200, chunk_overlap=50)
    pipeline.build_index(small_documents, chunk_size=200, chunk_overlap=50)
    index_dir = tmp_path / "hash64_index"
    pipeline.save(index_dir)

    loaded = RAGPipeline.load(index_dir)

    assert loaded.embedder.name == "hashing:64"
    assert loaded.embedder.dim == 64
    assert loaded.search("BM25 的 k1 参数", top_k=3, mode="vector")


def test_prebuilt_repo_index_is_loadable(repo_root):
    """仓库自带的预构建索引应可被当前代码正常加载并检索（只读校验）。"""
    index_dir = repo_root / "output" / "rag_index"
    if not index_dir.exists():
        pytest.skip("仓库中没有预构建索引 output/rag_index")

    pipeline = RAGPipeline.load(index_dir)

    assert pipeline.is_ready is True
    assert pipeline.embedder.name == "hashing:256"
    assert pipeline.stats.embed_dim == 256
    assert pipeline.stats.num_chunks == len(pipeline.chunks)
    assert pipeline.stats.num_docs == len(pipeline.stats.sources) == 6
    results = pipeline.search("BM25 的 k1 参数控制什么", top_k=3, mode="hybrid")
    assert results and results[0].chunk.source.endswith("rag_basics.md")
