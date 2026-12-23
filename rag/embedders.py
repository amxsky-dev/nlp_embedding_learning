"""向量化器（Embedder）模块。

提供两种向量器，均输出 L2 归一化的 float32 矩阵，便于直接用内积衡量余弦相似度：

1. `HashingEmbedder`：免训练、确定性的特征哈希向量器。
   把 字符 unigram + 字符 bigram + jieba 分词 三类 token 通过 CRC32 稳定映射到固定维度，
   词频做 `1 + log(tf)` 亚线性缩放。它让项目"零配置、零训练"即可跑通整条 RAG 链路。
2. `DualEncoderEmbedder`：适配项目已有的 `DualEncoderEngine`（duck typing，不直接 import torch），
   把训练好的双塔模型当作真正的语义向量器使用。

本模块不 import streamlit / torch / engine，可直接单元测试。
"""

from __future__ import annotations

import math
import re
import zlib
from abc import ABC, abstractmethod
from typing import Sequence

import jieba
import numpy as np

# 只保留中英文与数字作为词特征，过滤纯标点
_WORD_FILTER_RE = re.compile(r"[0-9a-zA-Z\u4e00-\u9fff]")
_SPACE_RE = re.compile(r"\s+")


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """对矩阵按行做 L2 归一化，返回 float32 结果（零向量保持为零向量）。"""
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.size == 0:
        return np.zeros((0, array.shape[-1] if array.ndim == 2 else 0), dtype=np.float32)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-9, None)
    return (array / norms).astype(np.float32)


class BaseEmbedder(ABC):
    """向量化器抽象基类。

    子类必须提供：
    - `name`：可读且可持久化的标识（写入索引 meta，用于加载时校验一致性）；
    - `dim`：向量维度；
    - `encode(texts)`：返回 (N, dim) 的 L2 归一化 float32 矩阵。
    """

    name: str = "base"
    dim: int = 0

    @abstractmethod
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """把文本列表编码为归一化向量矩阵。"""
        raise NotImplementedError("子类必须实现 encode 方法")

    def __repr__(self) -> str:  # pragma: no cover - 调试辅助
        return f"{self.__class__.__name__}(name={self.name!r}, dim={self.dim})"


def _stable_hash(token: str, dim: int) -> int:
    """用 CRC32 做跨进程稳定的特征哈希（Python 内置 hash 会随进程随机化）。"""
    return zlib.crc32(token.encode("utf-8")) % dim


def _segment_words(text: str) -> list[str]:
    """用 jieba 做词级切分（统一走 jieba.cut，兼容各版本 jieba）。"""
    if not text:
        return []
    return [str(word) for word in jieba.cut(text)]


def _extract_features(text: str) -> dict[str, int]:
    """抽取特征 token 及其词频。

    三类特征使用不同前缀，避免在哈希空间里互相冲突：
    - `c:` 字符 unigram（去空白）；
    - `b:` 字符 bigram（去空白后的相邻两字）；
    - `w:` jieba 词（小写，长度 >= 2，过滤纯标点）。
    """
    counts: dict[str, int] = {}
    source = text or ""
    compact = _SPACE_RE.sub("", source)
    if not compact:
        return counts

    for char in compact:
        key = f"c:{char}"
        counts[key] = counts.get(key, 0) + 1

    for index in range(len(compact) - 1):
        key = f"b:{compact[index:index + 2]}"
        counts[key] = counts.get(key, 0) + 1

    for word in _segment_words(source):
        token = word.strip().lower()
        if len(token) < 2 or not _WORD_FILTER_RE.search(token):
            continue
        key = f"w:{token}"
        counts[key] = counts.get(key, 0) + 1

    return counts


class HashingEmbedder(BaseEmbedder):
    """免训练的确定性特征哈希向量器。

    - 维度固定为 `dim`，不依赖任何语料统计；
    - 字面/语义相近的文本会共享大量 token，因此余弦相似度更高；
    - 完全确定性（CRC32），索引可跨进程、跨机器复现。
    """

    def __init__(self, dim: int = 256) -> None:
        if int(dim) <= 0:
            raise ValueError("HashingEmbedder 的 dim 必须为正整数")
        self.dim = int(dim)
        self.name = f"hashing:{self.dim}"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """把文本列表编码为 (N, dim) 的归一化向量矩阵。"""
        if texts is None:
            return np.zeros((0, self.dim), dtype=np.float32)
        items = list(texts)
        if len(items) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)

        matrix = np.zeros((len(items), self.dim), dtype=np.float32)
        for row, text in enumerate(items):
            features = _extract_features(str(text or ""))
            for token, term_freq in features.items():
                # 亚线性词频缩放，抑制高频虚词的过度主导
                weight = 1.0 + math.log(float(term_freq))
                matrix[row, _stable_hash(token, self.dim)] += weight
        return l2_normalize(matrix)


class DualEncoderEmbedder(BaseEmbedder):
    """把项目训练好的双塔模型包装成 RAG 向量器。

    通过 duck typing 适配 `DualEncoderEngine`：只需要 `encode(texts)`、`embed_dim`、
    `model_type` 三个属性，因此本模块无需 import torch 或 engine。
    """

    def __init__(self, engine: object, name: str | None = None) -> None:
        if engine is None:
            raise ValueError("DualEncoderEmbedder 需要传入已训练好的 DualEncoderEngine 实例")
        embed_dim = int(getattr(engine, "embed_dim", 0) or 0)
        if embed_dim <= 0:
            raise ValueError("传入的引擎缺少合法的 embed_dim，无法作为 RAG 向量器")
        self.engine = engine
        self.dim = embed_dim
        model_type = str(getattr(engine, "model_type", "unknown"))
        self.name = name or f"dual_encoder:{model_type}:{self.dim}"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """调用双塔引擎编码并做 L2 归一化。"""
        if texts is None:
            return np.zeros((0, self.dim), dtype=np.float32)
        items = [str(item) for item in texts]
        if len(items) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)

        vectors = self.engine.encode(items)  # type: ignore[attr-defined]
        array = np.asarray(vectors, dtype=np.float32)
        if array.size == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.shape[1] != self.dim:
            raise ValueError(
                f"双塔引擎输出维度 {array.shape[1]} 与 embed_dim {self.dim} 不一致"
            )
        return l2_normalize(array)
