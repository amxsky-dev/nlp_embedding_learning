"""chunker 模块单元测试：文档加载与分块。"""

from __future__ import annotations

from pathlib import Path

import pytest

from rag.chunker import (
    Chunk,
    Document,
    chunk_documents,
    load_documents_from_bytes,
    load_documents_from_dir,
    make_document_from_text,
    split_text,
)


def _sentence_text(count: int) -> str:
    """生成 count 个 22 字左右的句子，便于精确控制分块边界。"""
    return "。".join(f"第{index}句内容比较长用来测试分块边界与重叠效果" for index in range(1, count + 1)) + "。"


# --------------------------------------------------------------------- split_text
@pytest.mark.parametrize("text", ["", "   ", "\n\n\t ", None])
def test_split_text_blank_input_returns_empty_list(text):
    """空文本 / 纯空白文本应返回空列表。"""
    assert split_text(text) == []


def test_split_text_short_text_returns_single_chunk():
    """短文本只产出一个片段，且内容保持一致。"""
    chunks = split_text("RAG 通过检索外部知识减少幻觉。", chunk_size=400, overlap=80)
    assert len(chunks) == 1
    assert "RAG" in chunks[0] and "幻觉" in chunks[0]


def test_split_text_long_text_splits_into_multiple_chunks_within_budget():
    """长文本会被切成多块，且每块的正文长度不超过 chunk_size。"""
    chunks = split_text(_sentence_text(12), chunk_size=120, overlap=40)
    assert len(chunks) > 1
    for chunk in chunks:
        # chunk_size 是"字符预算"：累加单元长度时不计入拼接用的换行符，
        # 因此这里按去掉换行后的正文长度断言。
        assert len(chunk.replace("\n", "")) <= 120


def test_split_text_overlap_reuses_tail_sentences():
    """相邻片段之间应存在重叠内容（上一块的尾句出现在下一块开头）。"""
    chunks = split_text(_sentence_text(8), chunk_size=120, overlap=40)
    assert len(chunks) >= 2
    previous_tail = chunks[0].split("\n")[-1]
    assert previous_tail in chunks[1]
    assert chunks[1].startswith(previous_tail)


def test_split_text_zero_overlap_keeps_chunks_disjoint():
    """overlap=0 时相邻片段不应重复同一句话。"""
    chunks = split_text(_sentence_text(8), chunk_size=120, overlap=0)
    assert len(chunks) >= 2
    first_sentences = {chunk.split("\n")[0] for chunk in chunks}
    assert len(first_sentences) == len(chunks)


@pytest.mark.parametrize("chunk_size,overlap", [(120, 120), (120, 200), (50, 80)])
def test_split_text_overlap_not_smaller_than_chunk_size_raises(chunk_size, overlap):
    """overlap >= chunk_size 必须抛 ValueError。"""
    with pytest.raises(ValueError, match="overlap"):
        split_text("任意文本。", chunk_size=chunk_size, overlap=overlap)


@pytest.mark.parametrize("chunk_size", [0, -1, -100])
def test_split_text_non_positive_chunk_size_raises(chunk_size):
    """chunk_size 非正数必须抛 ValueError。"""
    with pytest.raises(ValueError, match="chunk_size"):
        split_text("任意文本。", chunk_size=chunk_size, overlap=0)


def test_split_text_negative_overlap_raises():
    """overlap 为负数必须抛 ValueError。"""
    with pytest.raises(ValueError, match="overlap"):
        split_text("任意文本。", chunk_size=100, overlap=-5)


def test_split_text_hard_splits_overlong_sentence():
    """超长无标点句会被按字符硬切，每块长度受控。"""
    chunks = split_text("A" * 1000, chunk_size=100, overlap=20)
    assert len(chunks) == 10
    assert all(len(chunk) <= 100 for chunk in chunks)
    assert "".join(chunks) == "A" * 1000


def test_split_text_keeps_markdown_headings_as_separate_units():
    """Markdown 标题行会单独成句，不会被拼接到上一句里。"""
    chunks = split_text("# 标题\n正文第一句。\n## 小节\n正文第二句。", chunk_size=400, overlap=0)
    assert len(chunks) == 1
    assert chunks[0].split("\n")[0] == "# 标题"


# ---------------------------------------------------------------- chunk_documents
def test_chunk_documents_id_position_and_section():
    """chunk_id 格式、position 递增、section 记录最近的 Markdown 标题。"""
    text = (
        "# 总标题\n\n前言一句。\n\n"
        "## 第一节\n\n第一节的正文内容。\n\n"
        "## 第二节\n\n第二节的正文内容。\n"
    )
    document = Document(doc_id="d1", title="总标题", source="kb/a.md", text=text)
    chunks = chunk_documents([document], chunk_size=200, overlap=20)

    assert [chunk.chunk_id for chunk in chunks] == [
        "d1::chunk-000",
        "d1::chunk-001",
        "d1::chunk-002",
    ]
    assert [chunk.position for chunk in chunks] == [0, 1, 2]
    assert [chunk.section for chunk in chunks] == ["总标题", "第一节", "第二节"]
    assert all(chunk.doc_id == "d1" and chunk.source == "kb/a.md" for chunk in chunks)
    # 章节标题保留在片段正文里，方便检索与引用时带上下文
    assert chunks[1].text.startswith("## 第一节")


def test_chunk_documents_position_is_continuous_across_sections():
    """同一文档跨章节时 position 仍然连续递增。"""
    text = "# 一\n" + _sentence_text(6) + "\n# 二\n" + _sentence_text(6)
    document = Document(doc_id="d2", title="一", source="kb/b.md", text=text)
    chunks = chunk_documents([document], chunk_size=120, overlap=30)

    assert [chunk.position for chunk in chunks] == list(range(len(chunks)))
    assert [chunk.chunk_id for chunk in chunks] == [
        f"d2::chunk-{index:03d}" for index in range(len(chunks))
    ]
    assert {chunk.section for chunk in chunks} == {"一", "二"}


def test_chunk_documents_ignores_empty_documents():
    """空文本或纯空白文档应被忽略，且不影响其他文档的编号。"""
    documents = [
        Document(doc_id="empty-1", title="空", source="kb/empty1.md", text=""),
        Document(doc_id="blank", title="空白", source="kb/blank.md", text="  \n\t "),
        Document(doc_id="ok", title="正常", source="kb/ok.md", text="# 标题\n正文内容。"),
    ]
    chunks = chunk_documents(documents, chunk_size=200, overlap=20)
    assert [chunk.chunk_id for chunk in chunks] == ["ok::chunk-000"]


def test_chunk_documents_without_documents_returns_empty_list():
    """空文档列表 / None 输入返回空列表。"""
    assert chunk_documents([], chunk_size=200, overlap=20) == []
    assert chunk_documents(None, chunk_size=200, overlap=20) == []


def test_chunk_documents_overlap_invalid_raises_value_error():
    """分块参数非法时 split_text 的 ValueError 会向上冒泡。"""
    document = Document(doc_id="d3", title="t", source="kb/c.md", text="# 标题\n正文。")
    with pytest.raises(ValueError):
        chunk_documents([document], chunk_size=100, overlap=100)


# ----------------------------------------------------------- load_documents_from_dir
def test_load_documents_from_dir_reads_md_and_txt(tmp_path):
    """目录下的 .md / .txt 都会被读取，title 取一级标题。"""
    (tmp_path / "a.md").write_text("# RAG 手册\n\n正文 A。", encoding="utf-8")
    (tmp_path / "b.txt").write_text("没有标题的纯文本 B。", encoding="utf-8")
    (tmp_path / "ignored.json").write_text("{}", encoding="utf-8")

    documents = load_documents_from_dir(tmp_path)
    by_name = {Path(doc.source).name: doc for doc in documents}

    assert set(by_name) == {"a.md", "b.txt"}
    assert by_name["a.md"].title == "RAG 手册"
    # 没有 Markdown 标题时退化为文件名
    assert by_name["b.txt"].title == "b"
    assert "正文 A。" in by_name["a.md"].text
    assert all(doc.doc_id for doc in documents)
    # 来源路径统一使用 POSIX 风格
    assert all("\\" not in doc.source for doc in documents)


def test_load_documents_from_dir_accepts_path_list_and_single_file(tmp_path):
    """支持传入路径列表，也支持直接传单个文件路径。"""
    sub = tmp_path / "sub"
    sub.mkdir()
    (tmp_path / "a.md").write_text("# A\n\n内容 A。", encoding="utf-8")
    (sub / "b.md").write_text("# B\n\n内容 B。", encoding="utf-8")

    both = load_documents_from_dir([tmp_path, sub])
    assert {Path(doc.source).name for doc in both} == {"a.md", "b.md"}

    single = load_documents_from_dir(sub / "b.md")
    assert [Path(doc.source).name for doc in single] == ["b.md"]

    # 后缀不在白名单内的单个文件不会被读取
    other = tmp_path / "c.json"
    other.write_text("{}", encoding="utf-8")
    assert load_documents_from_dir(other) == []


def test_load_documents_from_dir_missing_path_raises_file_not_found(tmp_path):
    """路径不存在必须抛 FileNotFoundError。"""
    missing = tmp_path / "not-exist"
    with pytest.raises(FileNotFoundError, match="文档路径不存在"):
        load_documents_from_dir(missing)
    with pytest.raises(FileNotFoundError):
        load_documents_from_dir([tmp_path, missing])


def test_load_documents_from_dir_is_sorted_by_source(tmp_path):
    """返回结果按来源路径排序，保证索引构建顺序稳定。"""
    for name in ("c.md", "a.md", "b.md"):
        (tmp_path / name).write_text(f"# {name}\n\n内容。", encoding="utf-8")
    documents = load_documents_from_dir(tmp_path)
    sources = [doc.source for doc in documents]
    assert sources == sorted(sources)


# --------------------------------------------------------- load_documents_from_bytes
def test_load_documents_from_bytes_reads_markdown_and_text():
    """上传字节流：解析 UTF-8 文本，来源标记为 upload/<文件名>。"""
    documents = load_documents_from_bytes(
        [
            ("guide.md", "# 上传手册\n\n正文内容。".encode("utf-8")),
            ("notes.txt", "纯文本笔记内容。".encode("utf-8")),
        ]
    )
    assert [doc.source for doc in documents] == ["upload/guide.md", "upload/notes.txt"]
    assert documents[0].title == "上传手册"
    assert documents[1].title == "notes"


@pytest.mark.parametrize("file_name", ["data.json", "report.pdf", "noext", "archive.tar.gz"])
def test_load_documents_from_bytes_rejects_unsupported_suffix(file_name):
    """仅支持 .md / .txt，其余后缀抛 ValueError。"""
    with pytest.raises(ValueError, match="仅支持"):
        load_documents_from_bytes([(file_name, b"whatever")])


def test_load_documents_from_bytes_rejects_non_utf8_content():
    """非 UTF-8 内容抛 ValueError（中文提示，界面可直接展示）。"""
    with pytest.raises(ValueError, match="UTF-8"):
        load_documents_from_bytes([("broken.md", b"\xff\xfe\x00\x01")])


def test_load_documents_from_bytes_skips_blank_files():
    """空白文件被跳过，不产生文档。"""
    documents = load_documents_from_bytes([("blank.md", b"   \n\t "), ("empty.txt", b"")])
    assert documents == []


def test_load_documents_from_bytes_handles_empty_input():
    """空输入返回空列表。"""
    assert load_documents_from_bytes([]) == []
    assert load_documents_from_bytes(None) == []


# --------------------------------------------------------- make_document_from_text
def test_make_document_from_text_strips_and_defaults():
    """自定义文本：去空白、标题缺省为"自定义文本"、来源缺省为 user_input。"""
    document = make_document_from_text("  我的笔记  ", "  一些内容  ")
    assert document.title == "我的笔记"
    assert document.text == "一些内容"
    assert document.source == "user_input"
    assert document.doc_id

    fallback = make_document_from_text("", "内容")
    assert fallback.title == "自定义文本"
    assert fallback.source == "user_input"


def test_make_document_from_text_is_deterministic():
    """相同来源与标题生成稳定 doc_id，便于重建索引时保持片段 ID 不变。"""
    first = make_document_from_text("标题", "内容 A")
    second = make_document_from_text("标题", "内容 B")
    other = make_document_from_text("另一个标题", "内容 A")
    assert first.doc_id == second.doc_id
    assert first.doc_id != other.doc_id


# ------------------------------------------------------------ Document / Chunk 序列化
def test_document_and_chunk_dict_roundtrip():
    """to_dict / from_dict 往返保持字段一致。"""
    document = Document(doc_id="d1", title="标题", source="kb/a.md", text="正文")
    assert Document.from_dict(document.to_dict()) == document

    chunk = Chunk(
        chunk_id="d1::chunk-000",
        doc_id="d1",
        title="标题",
        source="kb/a.md",
        section="章节",
        position=3,
        text="片段正文",
    )
    assert Chunk.from_dict(chunk.to_dict()) == chunk


@pytest.mark.parametrize("factory", [Document.from_dict, Chunk.from_dict])
def test_from_dict_rejects_non_dict(factory):
    """传入非字典必须抛 ValueError。"""
    with pytest.raises(ValueError, match="字典"):
        factory(["not", "a", "dict"])
