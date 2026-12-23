"""文档加载与分块模块。

职责：
1. 把 Markdown / 纯文本文件读成 `Document` 对象（支持目录、上传字节流、用户粘贴文本）。
2. 把 `Document` 切成带重叠的 `Chunk` 片段，供检索与生成使用。

分块策略（白盒化，可解释）：
- 以 Markdown 标题作为天然章节边界；
- 章节内部优先按中文/英文句子标点切句，再按字符预算（chunk_size）累加；
- 相邻片段之间保留约 overlap 个字符的尾部句子作为重叠，避免语义被硬生生切断；
- 单句长度超过 chunk_size 时按字符硬切。

本模块不依赖 streamlit / torch，可直接单元测试。
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

# 项目根目录（rag/ 的上一级），用于生成稳定的相对来源路径
_PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Markdown 标题：1~6 个 # 后接空白
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")

# 句子终止标点（英文句点单独处理，避免切碎小数与版本号）
_SENTENCE_END_CHARS = "。！？!?；;…"

# 支持读取的文档后缀
DEFAULT_EXTS: tuple[str, ...] = (".md", ".txt")


@dataclass
class Document:
    """一篇待入库的原始文档。"""

    doc_id: str
    title: str
    source: str
    text: str

    def to_dict(self) -> dict:
        """导出为可 JSON 序列化的字典。"""
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "source": self.source,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Document":
        """从字典还原文档对象。"""
        if not isinstance(data, dict):
            raise ValueError("Document.from_dict 需要传入字典")
        return cls(
            doc_id=str(data.get("doc_id", "")),
            title=str(data.get("title", "")),
            source=str(data.get("source", "")),
            text=str(data.get("text", "")),
        )


@dataclass
class Chunk:
    """文档切分后的检索单元。"""

    chunk_id: str
    doc_id: str
    title: str
    source: str
    section: str
    position: int
    text: str

    def to_dict(self) -> dict:
        """导出为可 JSON 序列化的字典。"""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "source": self.source,
            "section": self.section,
            "position": self.position,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Chunk":
        """从字典还原片段对象，字段缺失时使用安全默认值。"""
        if not isinstance(data, dict):
            raise ValueError("Chunk.from_dict 需要传入字典")
        return cls(
            chunk_id=str(data.get("chunk_id", "")),
            doc_id=str(data.get("doc_id", "")),
            title=str(data.get("title", "")),
            source=str(data.get("source", "")),
            section=str(data.get("section", "")),
            position=int(data.get("position", 0)),
            text=str(data.get("text", "")),
        )


def _normalize_newlines(text: str) -> str:
    """统一换行符并去除首尾空白。"""
    return (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def _split_into_units(text: str) -> list[str]:
    """把文本切成“句子级单元”：标题行单独成元，普通行按句末标点切句。"""
    units: list[str] = []
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if _HEADING_RE.match(line):
            units.append(line)
            continue
        buffer = ""
        for index, char in enumerate(line):
            buffer += char
            if char in _SENTENCE_END_CHARS:
                if buffer.strip():
                    units.append(buffer.strip())
                buffer = ""
            elif char == "." and (index + 1 == len(line) or line[index + 1].isspace()):
                if buffer.strip():
                    units.append(buffer.strip())
                buffer = ""
        if buffer.strip():
            units.append(buffer.strip())
    return [unit for unit in units if unit]


def _hard_split(piece: str, chunk_size: int) -> list[str]:
    """对超长句做字符级硬切（不引入重叠，重叠由外层组装逻辑负责）。"""
    parts: list[str] = []
    step = max(1, chunk_size)
    for start in range(0, len(piece), step):
        segment = piece[start:start + step].strip()
        if segment:
            parts.append(segment)
    return parts


def _overlap_tail(units: Sequence[str], overlap: int) -> list[str]:
    """从片段尾部按整句回取不超过 overlap 字符的内容作为重叠。"""
    if overlap <= 0 or not units:
        return []
    tail: list[str] = []
    total = 0
    for unit in reversed(units):
        if total + len(unit) <= overlap:
            tail.insert(0, unit)
            total += len(unit)
        elif not tail:
            # 最后一句本身就超过 overlap 预算，按字符截取末尾
            tail = [unit[-overlap:]]
            break
        else:
            break
    return tail


def split_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """把一段文本切分为带重叠的片段列表。

    Args:
        text: 原始文本（Markdown 或纯文本）。
        chunk_size: 单个片段的目标字符数上限，必须为正整数。
        overlap: 相邻片段之间保留的重叠字符数，必须满足 0 <= overlap < chunk_size。

    Returns:
        片段文本列表；空文本或纯空白文本返回空列表。

    Raises:
        ValueError: chunk_size 非正数，或 overlap 越界。
    """
    chunk_size = int(chunk_size)
    overlap = int(overlap)
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须为正整数")
    if overlap < 0:
        raise ValueError("overlap 不能为负数")
    if overlap >= chunk_size:
        raise ValueError(f"overlap ({overlap}) 必须小于 chunk_size ({chunk_size})")

    normalized = _normalize_newlines(text)
    if not normalized:
        return []

    # 1) 切句；2) 对超长句做硬切，保证后续组装不会出现巨型单元
    expanded_units: list[str] = []
    for unit in _split_into_units(normalized):
        if len(unit) > chunk_size:
            expanded_units.extend(_hard_split(unit, chunk_size))
        else:
            expanded_units.append(unit)

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for unit in expanded_units:
        if current and current_len + len(unit) > chunk_size:
            chunk_text = "\n".join(current).strip()
            if chunk_text:
                chunks.append(chunk_text)
            current = _overlap_tail(current, overlap)
            current_len = sum(len(item) for item in current)
            if current_len + len(unit) > chunk_size:
                # 重叠内容加上新单元仍超限：放弃重叠，保证块大小可控
                current = []
                current_len = 0
        current.append(unit)
        current_len += len(unit)

    if current:
        chunk_text = "\n".join(current).strip()
        if chunk_text:
            chunks.append(chunk_text)

    return chunks


def _iter_sections(text: str) -> list[tuple[str, str]]:
    """按 Markdown 标题把文档拆成 (section_title, section_body) 列表。

    标题行本身会保留在 section_body 的第一行，这样片段文本天然带有章节标题，
    既利于检索命中，也利于生成阶段引用时保持上下文。
    """
    normalized = _normalize_newlines(text)
    if not normalized:
        return []
    sections: list[tuple[str, list[str]]] = []
    current_title = ""
    current_lines: list[str] = []

    for line in normalized.split("\n"):
        match = _HEADING_RE.match(line.strip())
        if match:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_title, current_lines))
            current_title = match.group(2).strip()
            current_lines = [line]
            continue
        current_lines.append(line)

    body = "\n".join(current_lines).strip()
    if body:
        sections.append((current_title, current_lines))

    return [(title, "\n".join(lines)) for title, lines in sections]


def chunk_documents(
    documents: Sequence[Document],
    chunk_size: int = 400,
    overlap: int = 80,
) -> list[Chunk]:
    """把文档列表切分为片段列表。

    Args:
        documents: 文档序列，空文本（或纯空白）文档会被忽略。
        chunk_size: 单片段目标字符数。
        overlap: 片段间重叠字符数。

    Returns:
        Chunk 列表，`position` 在每个文档内部从 0 递增，
        `chunk_id` 形如 `{doc_id}::chunk-003`。
    """
    chunks: list[Chunk] = []
    for document in documents or []:
        if document is None:
            continue
        if not document.text or not document.text.strip():
            continue
        position = 0
        for section_title, section_body in _iter_sections(document.text):
            for piece in split_text(section_body, chunk_size=chunk_size, overlap=overlap):
                chunks.append(
                    Chunk(
                        chunk_id=f"{document.doc_id}::chunk-{position:03d}",
                        doc_id=document.doc_id,
                        title=document.title,
                        source=document.source,
                        section=section_title,
                        position=position,
                        text=piece,
                    )
                )
                position += 1
    return chunks


def _relative_source(path: Path) -> str:
    """生成 POSIX 风格的来源路径：位于项目内则取相对路径，否则取绝对路径。"""
    resolved = path.resolve()
    try:
        return resolved.relative_to(_PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def _extract_title(text: str) -> str:
    """提取第一个 Markdown 标题作为文档标题；没有标题则返回空串。

    优先取一级标题 (`#`)，若全文没有一级标题则退化为第一个任意级别标题。
    """
    first_any = ""
    for raw_line in (text or "").split("\n"):
        match = _HEADING_RE.match(raw_line.strip())
        if not match:
            continue
        title = match.group(2).strip()
        if not title:
            continue
        if len(match.group(1)) == 1:
            return title
        if not first_any:
            first_any = title
    return first_any


def _make_doc_id(source: str) -> str:
    """用来源路径的 md5 前 10 位作为稳定的文档 ID。"""
    return hashlib.md5(source.encode("utf-8")).hexdigest()[:10]


def _normalize_paths(dir_paths: str | Path | Iterable[str | Path]) -> list[Path]:
    """把单个路径或路径集合统一成 Path 列表。"""
    if isinstance(dir_paths, (str, Path)):
        return [Path(dir_paths)]
    return [Path(item) for item in dir_paths]


def load_documents_from_dir(
    dir_paths: str | Path | Iterable[str | Path],
    exts: Sequence[str] = DEFAULT_EXTS,
) -> list[Document]:
    """从目录（或单个文件）加载文档。

    Args:
        dir_paths: 单个路径或路径列表；路径可以是目录，也可以是具体文件。
        exts: 允许的后缀名集合（大小写不敏感）。

    Returns:
        按来源路径排序的 Document 列表。

    Raises:
        FileNotFoundError: 传入路径不存在。
    """
    allowed = tuple(ext.lower() for ext in exts)
    documents: list[Document] = []

    for base in _normalize_paths(dir_paths):
        if not base.exists():
            raise FileNotFoundError(f"文档路径不存在: {base}")

        if base.is_file():
            candidates = [base] if base.suffix.lower() in allowed else []
        else:
            candidates = sorted(
                (path for path in base.rglob("*") if path.is_file() and path.suffix.lower() in allowed),
                key=lambda path: path.as_posix(),
            )

        for path in candidates:
            text = path.read_text(encoding="utf-8")
            source = _relative_source(path)
            documents.append(
                Document(
                    doc_id=_make_doc_id(source),
                    title=_extract_title(text) or path.stem,
                    source=source,
                    text=text,
                )
            )

    documents.sort(key=lambda item: item.source)
    return documents


def load_documents_from_bytes(files: Sequence[tuple[str, bytes]]) -> list[Document]:
    """从上传的文件字节流加载文档（用于 Streamlit file_uploader）。

    Args:
        files: (文件名, 字节内容) 序列，仅支持 .md / .txt。

    Returns:
        Document 列表，来源标记为 `upload/{文件名}`。

    Raises:
        ValueError: 后缀不支持，或内容不是合法 UTF-8 文本。
    """
    documents: list[Document] = []
    for name, raw in files or []:
        file_name = str(name or "未命名文件")
        suffix = Path(file_name).suffix.lower()
        if suffix not in DEFAULT_EXTS:
            raise ValueError(f"仅支持 .md / .txt 文件，当前文件为: {file_name}")
        try:
            text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
        except UnicodeDecodeError as exc:
            raise ValueError(f"文件 {file_name} 不是合法的 UTF-8 文本，无法解析") from exc
        if not text.strip():
            continue
        source = f"upload/{file_name}"
        documents.append(
            Document(
                doc_id=_make_doc_id(source),
                title=_extract_title(text) or Path(file_name).stem,
                source=source,
                text=text,
            )
        )
    return documents


def make_document_from_text(title: str, text: str, source: str = "user_input") -> Document:
    """用用户粘贴的文本构造文档对象。"""
    safe_title = (title or "").strip() or "自定义文本"
    safe_source = (source or "user_input").strip() or "user_input"
    return Document(
        doc_id=_make_doc_id(f"{safe_source}::{safe_title}"),
        title=safe_title,
        source=safe_source,
        text=(text or "").strip(),
    )
