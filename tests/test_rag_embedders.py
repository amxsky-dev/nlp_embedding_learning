"""embedders 模块单元测试：哈希向量器、双塔向量器与 L2 归一化。"""

from __future__ import annotations

import numpy as np
import pytest

from rag.embedders import BaseEmbedder, DualEncoderEmbedder, HashingEmbedder, l2_normalize


def _cosine(matrix: np.ndarray, left: int, right: int) -> float:
    """计算归一化矩阵中两行的余弦相似度（等价于内积）。"""
    return float(matrix[left] @ matrix[right])


# ----------------------------------------------------------------- HashingEmbedder
@pytest.mark.parametrize("dim", [16, 64, 256])
def test_hashing_embedder_output_shape_and_dtype(dim):
    """输出形状为 (N, dim)，dtype 为 float32。"""
    embedder = HashingEmbedder(dim=dim)
    matrix = embedder.encode(["第一段文本", "第二段文本", "第三段文本"])
    assert matrix.shape == (3, dim)
    assert matrix.dtype == np.float32


def test_hashing_embedder_rows_are_l2_normalized():
    """每行 L2 范数应为 1（向量已归一化，内积即余弦）。"""
    embedder = HashingEmbedder(dim=128)
    matrix = embedder.encode(["RAG 混合检索", "BM25 关键词检索", "MMR 多样性重排"])
    norms = np.linalg.norm(matrix, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_hashing_embedder_empty_input_returns_zero_rows():
    """空输入返回 (0, dim) 的空矩阵，不抛异常。"""
    embedder = HashingEmbedder(dim=64)
    assert embedder.encode([]).shape == (0, 64)
    assert embedder.encode(None).shape == (0, 64)


def test_hashing_embedder_blank_text_gives_zero_vector_without_nan():
    """纯空白文本没有任何特征，应得到零向量且不含 NaN。"""
    embedder = HashingEmbedder(dim=32)
    matrix = embedder.encode(["", "   ", "\n\t"])
    assert matrix.shape == (3, 32)
    assert not np.isnan(matrix).any()
    assert np.allclose(matrix, 0.0)


def test_hashing_embedder_identical_text_similarity_is_one():
    """同一文本重复编码的余弦相似度应为 1。"""
    embedder = HashingEmbedder(dim=256)
    matrix = embedder.encode(["RAG 通过检索外部知识减少幻觉", "RAG 通过检索外部知识减少幻觉"])
    assert _cosine(matrix, 0, 1) == pytest.approx(1.0, abs=1e-5)


def test_hashing_embedder_related_text_scores_higher_than_unrelated():
    """字面相近的文本余弦相似度应明显高于不相关文本。"""
    embedder = HashingEmbedder(dim=512)
    matrix = embedder.encode(
        [
            "混合检索使用 RRF 融合向量检索与 BM25 的排名",
            "混合检索用 RRF 融合向量与 BM25 的排名结果",
            "今天中午食堂的红烧肉味道不错",
        ]
    )
    related = _cosine(matrix, 0, 1)
    unrelated = _cosine(matrix, 0, 2)
    assert related > 0.5
    assert unrelated < related


def test_hashing_embedder_is_deterministic_across_instances():
    """哈希函数基于 crc32，跨实例 / 跨进程结果一致（可复现索引）。"""
    texts = ["RAG 混合检索", "MMR 重排", "分块与重叠"]
    first = HashingEmbedder(dim=128).encode(texts)
    second = HashingEmbedder(dim=128).encode(texts)
    assert np.array_equal(first, second)


def test_hashing_embedder_name_and_dim():
    """name 形如 hashing:{dim}，用于写入索引 meta 并校验一致性。"""
    embedder = HashingEmbedder(dim=256)
    assert embedder.name == "hashing:256"
    assert embedder.dim == 256
    assert isinstance(embedder, BaseEmbedder)


@pytest.mark.parametrize("dim", [0, -8])
def test_hashing_embedder_rejects_non_positive_dim(dim):
    """dim 非正数必须抛 ValueError。"""
    with pytest.raises(ValueError, match="dim"):
        HashingEmbedder(dim=dim)


# ---------------------------------------------------------------- l2_normalize
def test_l2_normalize_handles_1d_and_zero_rows():
    """一维输入按行视作单样本；零向量归一化后仍为零向量。"""
    normalized = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
    assert normalized.shape == (2, 2)
    assert normalized.dtype == np.float32
    assert np.allclose(normalized[0], [0.6, 0.8], atol=1e-6)
    assert np.allclose(normalized[1], [0.0, 0.0])

    one_dim = l2_normalize(np.array([3.0, 4.0], dtype=np.float32))
    assert one_dim.shape == (1, 2)


def test_l2_normalize_empty_matrix():
    """空矩阵返回 (0, dim) 的空结果，不做除法。"""
    result = l2_normalize(np.zeros((0, 8), dtype=np.float32))
    assert result.shape == (0, 8)


# ------------------------------------------------------------ DualEncoderEmbedder
def test_dual_encoder_embedder_normalizes_engine_output(fake_engine):
    """引擎返回未归一化向量时，向量器必须做 L2 归一化。"""
    embedder = DualEncoderEmbedder(fake_engine)
    raw = fake_engine.encode(["查询文本"])
    assert not np.allclose(np.linalg.norm(raw, axis=1), 1.0, atol=1e-3)

    matrix = embedder.encode(["查询文本"])
    assert matrix.shape == (1, 8)
    assert matrix.dtype == np.float32
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-5)


def test_dual_encoder_embedder_name_format(fake_engine):
    """name 格式为 dual_encoder:{model_type}:{dim}，维度取自引擎 embed_dim。"""
    embedder = DualEncoderEmbedder(fake_engine)
    assert embedder.name == "dual_encoder:fake:8"
    assert embedder.dim == 8

    custom = DualEncoderEmbedder(fake_engine, name="my-encoder")
    assert custom.name == "my-encoder"


def test_dual_encoder_embedder_handles_empty_input(fake_engine):
    """空输入返回 (0, dim) 的空矩阵，不调用引擎。"""
    embedder = DualEncoderEmbedder(fake_engine)
    assert embedder.encode([]).shape == (0, 8)
    assert embedder.encode(None).shape == (0, 8)
    assert fake_engine.encode_calls == 0


def test_dual_encoder_embedder_requires_engine():
    """engine 为 None 必须抛 ValueError。"""
    with pytest.raises(ValueError, match="DualEncoderEngine"):
        DualEncoderEmbedder(None)


def test_dual_encoder_embedder_requires_valid_embed_dim():
    """引擎缺少合法 embed_dim 时抛 ValueError。"""

    class _NoDimEngine:
        model_type = "fake"

        def encode(self, texts, batch_size=64):  # pragma: no cover - 不应被调用
            return np.zeros((len(texts), 4), dtype=np.float32)

    with pytest.raises(ValueError, match="embed_dim"):
        DualEncoderEmbedder(_NoDimEngine())


def test_dual_encoder_embedder_dim_mismatch_raises(fake_engine):
    """引擎实际输出维度与 embed_dim 不一致时抛 ValueError。"""

    class _WrongDimEngine:
        model_type = "fake"
        embed_dim = 8

        def encode(self, texts, batch_size=64):
            return np.zeros((len(texts), 4), dtype=np.float32)

    embedder = DualEncoderEmbedder(_WrongDimEngine())
    with pytest.raises(ValueError, match="不一致"):
        embedder.encode(["文本"])


def test_dual_encoder_embedder_is_deterministic_for_same_text(fake_engine):
    """同一文本编码两次得到相同向量（假引擎按 crc32 播种，便于检索断言）。"""
    embedder = DualEncoderEmbedder(fake_engine)
    first = embedder.encode(["RAG 混合检索"])
    second = embedder.encode(["RAG 混合检索"])
    assert np.allclose(first, second)
