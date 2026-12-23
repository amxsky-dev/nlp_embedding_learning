"""app.py 界面冒烟测试（Streamlit AppTest）。

说明：
- 依赖预构建索引 `output/rag_index` 的交互用例，在索引不存在时会自动 skip；
- 所有用例都只做**只读**交互（点击检索 / 对比 / 评测 / 相似度按钮），
  不会点击"构建知识库"类按钮，因此不会覆盖仓库里的 output 目录。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = REPO_ROOT / "output" / "rag_index"

MAIN_TAB_LABELS = [
    "1. RAG 智能问答",
    "2. 知识库管理",
    "3. 检索对比与评测",
    "4. Embedding 模型实验室",
    "5. 向量检索实验 (LCQMC)",
]

LAB_SUB_TAB_LABELS = ["训练与评估监控", "空间特征降维", "模型预测"]

KEY_BUTTON_LABELS = [
    "构建 / 重建知识库索引",
    "运行三路检索对比",
    "运行评测 (vector / bm25 / hybrid)",
    "计算相似度",
    "根据当前语料库构建全量向量索引",
    "开始训练",
]

# "开始检索并回答" 只在索引就绪后渲染，单独在依赖索引的用例里断言
ANSWER_BUTTON_LABEL = "开始检索并回答"


def _require_index() -> None:
    """依赖预构建索引的用例：索引不存在时跳过。"""
    if not INDEX_DIR.exists():
        pytest.skip("仓库中没有预构建索引 output/rag_index，跳过依赖索引的交互断言")


@pytest.fixture
def app_at(monkeypatch) -> AppTest:
    """在仓库根目录下启动一次 app.py（脚本使用相对路径，必须切换工作目录）。"""
    monkeypatch.chdir(REPO_ROOT)
    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=90)
    at.run()
    return at


def _dataframes_with_column(at: AppTest, column: str) -> list:
    """筛选出包含指定列的表格。"""
    matched = []
    for element in at.dataframe:
        value = element.value
        if value is not None and column in list(value.columns):
            matched.append(value)
    return matched


def _captions(at: AppTest) -> list[str]:
    """收集全部 caption 文本。"""
    return [str(item.value) for item in at.caption]


# ------------------------------------------------------------------ 初始渲染
def test_initial_render_has_no_exception(app_at):
    """初始加载不应抛异常，页面结构完整。"""
    assert len(app_at.exception) == 0, [str(exc.value) for exc in app_at.exception]
    assert app_at.title[0].value == "RAG 智能检索与 Embedding 实验室"


def test_main_tabs_and_lab_sub_tabs_are_rendered(app_at):
    """5 个主 Tab 与 Embedding 实验室的 3 个子 Tab 都应存在。"""
    labels = [tab.label for tab in app_at.tabs]
    for label in MAIN_TAB_LABELS:
        assert label in labels, f"缺少主 Tab: {label}"
    for label in LAB_SUB_TAB_LABELS:
        assert label in labels, f"缺少 Embedding 实验室子 Tab: {label}"


def test_key_buttons_are_rendered(app_at):
    """关键操作按钮都应渲染出来（按钮 key 与文案保持一致）。"""
    labels = [button.label for button in app_at.button]
    for label in KEY_BUTTON_LABELS:
        assert label in labels, f"缺少按钮: {label}"


def test_answer_button_rendered_when_index_ready(app_at):
    """索引就绪后才出现"开始检索并回答"按钮。"""
    _require_index()
    labels = [button.label for button in app_at.button]
    assert ANSWER_BUTTON_LABEL in labels, "索引就绪时应渲染提问按钮"


def test_sidebar_rag_settings_are_rendered(app_at):
    """侧边栏包含 RAG 检索设置与 RAG 生成设置两个分组。"""
    headers = [str(item.value) for item in app_at.sidebar.header]
    assert "[RAG 检索设置]" in headers
    assert "[RAG 生成设置]" in headers


def test_build_builtin_button_visible_when_index_missing(app_at):
    """索引缺失时，RAG 智能问答 Tab 应给出"一键构建内置知识库"入口（只断言存在，不点击）。"""
    if INDEX_DIR.exists():
        pytest.skip("仓库已有预构建索引，页面直接进入可检索状态")
    labels = [button.label for button in app_at.button]
    assert "一键构建内置知识库 (docs + data/rag_docs)" in labels
    assert any("还没有可用的知识库索引" in str(item.value) for item in app_at.info)


def test_loaded_index_stats_are_displayed(app_at):
    """自动加载预构建索引后，页面应展示索引统计指标。"""
    _require_index()
    metrics = {str(item.label): str(item.value) for item in app_at.metric}
    assert metrics.get("文档数") == "6"
    assert int(metrics.get("片段数", "0")) > 0
    assert metrics.get("向量器") == "hashing:256"


# ------------------------------------------------------------------ 交互：检索问答
def test_answer_button_returns_answer_with_evidence(app_at):
    """点击"开始检索并回答"后给出回答、Prompt 与召回证据，且无异常。"""
    _require_index()
    app_at.button(key="rag_answer_btn").click().run()

    assert len(app_at.exception) == 0, [str(exc.value) for exc in app_at.exception]
    assert any(str(item.value).startswith("### 回答") for item in app_at.markdown)
    captions = _captions(app_at)
    assert any(caption.startswith("生成器: extractive") for caption in captions), captions[:5]
    assert any("是否回退: 否" in caption for caption in captions)
    assert _dataframes_with_column(app_at, "排名"), "应展示召回证据表格"


def test_answer_respects_bm25_mode_and_mmr_toggle(app_at):
    """切换到 BM25 模式并选择 MMR 重排后，回答仍正常且界面如实反映设置。"""
    _require_index()
    app_at.selectbox(key="rag_rerank_select").select("MMR 多样性重排")
    app_at.selectbox(key="rag_mode_select").select("BM25 关键词检索")
    app_at.run()
    app_at.button(key="rag_answer_btn").click().run()

    assert len(app_at.exception) == 0, [str(exc.value) for exc in app_at.exception]
    captions = _captions(app_at)
    answer_caption = [caption for caption in captions if caption.startswith("生成器: extractive")]
    assert answer_caption, captions[:5]
    assert "检索模式: bm25" in answer_caption[0]
    assert "重排: mmr" in answer_caption[0]


def test_compare_button_renders_three_modes(app_at):
    """点击"运行三路检索对比"后三种模式各出一张结果表，且无异常。"""
    _require_index()
    app_at.button(key="compare_btn").click().run()

    assert len(app_at.exception) == 0, [str(exc.value) for exc in app_at.exception]
    tables = _dataframes_with_column(app_at, "排名")
    assert len(tables) >= 3, f"应有三种模式的召回表，实际 {len(tables)} 张"
    assert any("耗时" in caption and "召回" in caption for caption in _captions(app_at))


def test_eval_button_renders_three_mode_summary(app_at):
    """点击"运行评测"后输出 vector / bm25 / hybrid 三行汇总指标。"""
    _require_index()
    app_at.button(key="eval_run_btn").click().run()

    assert len(app_at.exception) == 0, [str(exc.value) for exc in app_at.exception]
    summaries = _dataframes_with_column(app_at, "检索模式")
    assert summaries, "应输出评测汇总表"
    summary = summaries[0]
    assert list(summary["检索模式"]) == ["vector", "bm25", "hybrid"]
    hit_column = [column for column in summary.columns if str(column).startswith("Hit@")]
    assert hit_column, f"汇总表缺少 Hit@K 列: {list(summary.columns)}"
    for value in summary[hit_column[0]]:
        assert 0.0 <= float(value) <= 1.0
    assert all(int(count) == 16 for count in summary["题目数"])


def test_dual_encoder_choice_without_model_warns_but_keeps_working(app_at):
    """选择"双塔模型"向量器但当前没有模型时，只给出提示，提问不崩溃。"""
    _require_index()
    app_at.selectbox(key="rag_embedder_select").select("双塔模型 (使用当前训练结果)").run()

    assert len(app_at.exception) == 0, [str(exc.value) for exc in app_at.exception]
    warnings = [str(item.value) for item in app_at.warning]
    assert any("没有已训练的双塔模型" in warning for warning in warnings), warnings[:3]

    app_at.button(key="rag_answer_btn").click().run()
    assert len(app_at.exception) == 0, [str(exc.value) for exc in app_at.exception]
    assert any(str(item.value).startswith("### 回答") for item in app_at.markdown)


def test_empty_question_reports_error_instead_of_crashing(app_at):
    """问题为空时给出中文错误提示，不抛异常。"""
    _require_index()
    app_at.text_input(key="rag_question_input").set_value("   ")
    app_at.button(key="rag_answer_btn").click().run()

    assert len(app_at.exception) == 0, [str(exc.value) for exc in app_at.exception]
    assert any("请输入问题" in str(item.value) for item in app_at.error)


# -------------------------------------------------------------- 交互：既有功能回归
def test_embedding_lab_predict_without_model_reports_error(app_at):
    """Embedding 实验室的"计算相似度"在没有模型时给出错误提示而非异常。"""
    app_at.button(key="lab_predict_btn").click().run()

    assert len(app_at.exception) == 0, [str(exc.value) for exc in app_at.exception]
    assert any("模型未初始化" in str(item.value) for item in app_at.error)


def test_lab_sub_tabs_are_rendered(app_at):
    """Embedding 实验室的三个子 Tab 内容都能正常渲染。"""
    subheaders = [str(item.value) for item in app_at.subheader]
    assert "输入两句话，预测相似度指数" in subheaders
    assert "二维句子空间分布 (PCA降维)" in subheaders
    assert any("相似度分布" in subheader for subheader in subheaders)


def test_lcqmc_tab_is_rendered(app_at):
    """LCQMC 向量检索 Tab 正常渲染，并保留原有入口按钮。"""
    assert len(app_at.exception) == 0, [str(exc.value) for exc in app_at.exception]
    subheaders = [str(item.value) for item in app_at.subheader]
    assert "构建本地微型向量库与加速检索体验" in subheaders
    labels = [button.label for button in app_at.button]
    assert "根据当前语料库构建全量向量索引" in labels


# ============================================================ 迭代二：新增界面能力
RERANK_OPTIONS = ["不重排", "词面相关性重排 (Lexical)", "MMR 多样性重排", "词面重排 + MMR"]
UPDATE_MODES = ["全量重建索引", "增量添加 / 更新来源 (仅编码新增或变化的来源)"]


def _metric_map(at: AppTest) -> dict:
    """收集全部 metric 的 {标签: 值}。"""
    return {str(item.label): str(item.value) for item in at.metric}


def test_iteration2_controls_are_rendered(app_at):
    """迭代二新增的侧边栏与各 Tab 控件都应渲染出来（只断言存在，不点击写盘按钮）。"""
    assert len(app_at.exception) == 0, [str(exc.value) for exc in app_at.exception]

    rerank_select = app_at.selectbox(key="rag_rerank_select")
    assert list(rerank_select.options) == RERANK_OPTIONS
    assert rerank_select.value == "不重排"

    rewrite_cb = app_at.checkbox(key="rag_rewrite_cb")
    assert rewrite_cb.value is True, "查询改写默认开启"

    assert app_at.checkbox(key="compare_rewrite_cb").value is False
    assert list(app_at.radio(key="kb_update_mode").options) == UPDATE_MODES

    button_keys = [button.key for button in app_at.button]
    for key in ("eval_enhance_btn", "eval_answer_btn", "eval_export_btn", "kb_build_btn"):
        assert key in button_keys, f"缺少按钮: {key}"
    assert "rag_use_mmr" not in [widget.key for widget in app_at.checkbox], "旧 MMR 复选框应已移除"


def test_default_answer_shows_rerank_and_rewrite_caption(app_at):
    """默认回答的 caption 应包含重排策略与查询改写状态。"""
    _require_index()
    app_at.button(key="rag_answer_btn").click().run()

    assert len(app_at.exception) == 0, [str(exc.value) for exc in app_at.exception]
    captions = [caption for caption in _captions(app_at) if caption.startswith("生成器: extractive")]
    assert captions, "应输出回答 caption"
    assert "重排: none" in captions[0]
    assert "查询改写: 开启" in captions[0]
    assert "是否回退: 否" in captions[0]


def test_answer_shows_citation_check_and_rewrite_expander(app_at):
    """回答下方应展示引用校验结论、查询改写 expander 与含重排分的证据表。"""
    _require_index()
    app_at.button(key="rag_answer_btn").click().run()

    assert len(app_at.exception) == 0, [str(exc.value) for exc in app_at.exception]

    captions = _captions(app_at)
    assert any("引用校验" in caption and "无无效引用" in caption for caption in captions), captions[:8]

    expander_labels = [str(item.label) for item in app_at.expander]
    assert "查看查询改写 (Query Rewrite)" in expander_labels, expander_labels

    evidence_tables = _dataframes_with_column(app_at, "重排分")
    assert evidence_tables, "证据表应包含重排分列"
    assert "被回答引用" in list(evidence_tables[0].columns)

    history = app_at.session_state["rag_history"]
    assert len(history) == 1
    assert {"rerank", "rewritten", "cited_indices"} <= set(history[0])


@pytest.mark.parametrize(
    "option,expected",
    [
        ("词面相关性重排 (Lexical)", "重排: lexical"),
        ("MMR 多样性重排", "重排: mmr"),
        ("词面重排 + MMR", "重排: lexical+mmr"),
    ],
)
def test_rerank_selectbox_changes_answer_caption(app_at, option, expected):
    """切换重排策略后，回答 caption 如实反映生效的重排链。"""
    _require_index()
    app_at.selectbox(key="rag_rerank_select").select(option).run()
    app_at.button(key="rag_answer_btn").click().run()

    assert len(app_at.exception) == 0, [str(exc.value) for exc in app_at.exception]
    captions = [caption for caption in _captions(app_at) if caption.startswith("生成器: extractive")]
    assert captions, "应输出回答 caption"
    assert expected in captions[0]


def test_lexical_rerank_fills_score_column_in_evidence_table(app_at):
    """开启词面重排后，证据表的"重排分"列应显示具体分数。"""
    _require_index()
    app_at.selectbox(key="rag_rerank_select").select("词面相关性重排 (Lexical)").run()
    app_at.button(key="rag_answer_btn").click().run()

    assert len(app_at.exception) == 0, [str(exc.value) for exc in app_at.exception]
    tables = _dataframes_with_column(app_at, "重排分")
    assert tables, "证据表应包含重排分列"
    scores = list(tables[0]["重排分"])
    assert scores and all(score != "-" for score in scores), scores


def test_unchecking_rewrite_disables_query_rewrite(app_at):
    """取消勾选查询改写后，caption 显示"查询改写: 关闭"。"""
    _require_index()
    app_at.checkbox(key="rag_rewrite_cb").uncheck().run()
    app_at.button(key="rag_answer_btn").click().run()

    assert len(app_at.exception) == 0, [str(exc.value) for exc in app_at.exception]
    captions = [caption for caption in _captions(app_at) if caption.startswith("生成器: extractive")]
    assert captions, "应输出回答 caption"
    assert "查询改写: 关闭" in captions[0]


def test_enhance_strategy_button_renders_four_strategies(app_at):
    """点击"运行增强策略对比"后输出 4 行策略汇总，且无异常。"""
    _require_index()
    app_at.button(key="eval_enhance_btn").click().run()

    assert len(app_at.exception) == 0, [str(exc.value) for exc in app_at.exception]
    tables = _dataframes_with_column(app_at, "策略")
    assert tables, "应输出增强策略汇总表"
    summary = tables[0]
    assert list(summary["策略"]) == [
        "hybrid",
        "hybrid+rewrite",
        "hybrid+lexical",
        "hybrid+rewrite+lexical",
    ]
    assert all(int(count) == 16 for count in summary["题目数"])


def test_answer_eval_button_renders_answer_level_metrics(app_at):
    """点击"运行回答级评测"后展示关键词命中率 / 引用有效率 / 检索命中率。"""
    _require_index()
    app_at.button(key="eval_answer_btn").click().run()

    assert len(app_at.exception) == 0, [str(exc.value) for exc in app_at.exception]
    metrics = _metric_map(app_at)
    for label in ("关键词命中率", "引用有效率", "检索命中率"):
        assert label in metrics, f"缺少指标: {label}"
        assert 0.0 <= float(metrics[label]) <= 1.0, f"{label}={metrics[label]} 越界"


def test_compare_button_works_with_query_rewrite_enabled(app_at):
    """勾选对比页的查询改写后再运行三路对比，仍应无异常并给出三张表。"""
    _require_index()
    app_at.checkbox(key="compare_rewrite_cb").check().run()
    app_at.button(key="compare_btn").click().run()

    assert len(app_at.exception) == 0, [str(exc.value) for exc in app_at.exception]
    assert len(_dataframes_with_column(app_at, "排名")) >= 3
    captions = _captions(app_at)
    assert any("查询改写: 开启" in caption and "重排策略" in caption for caption in captions), captions[:8]


def test_clear_history_button_empties_rag_history(app_at):
    """回答后出现"清空对话历史"按钮，点击后 rag_history 被清空。"""
    _require_index()
    app_at.button(key="rag_answer_btn").click().run()
    assert len(app_at.session_state["rag_history"]) == 1

    button_keys = [button.key for button in app_at.button]
    assert "rag_clear_history_btn" in button_keys, "回答后应出现清空历史按钮"

    app_at.button(key="rag_clear_history_btn").click().run()

    assert len(app_at.exception) == 0, [str(exc.value) for exc in app_at.exception]
    assert list(app_at.session_state["rag_history"]) == []
    assert any("已清空对话历史" in str(item.value) for item in app_at.info)


def test_kb_tab_shows_update_mode_and_source_management(app_at):
    """知识库管理 Tab 应有增量更新单选；索引就绪时展示来源管理控件（只读检查，不点击）。"""
    assert len(app_at.exception) == 0, [str(exc.value) for exc in app_at.exception]
    assert list(app_at.radio(key="kb_update_mode").options) == UPDATE_MODES

    _require_index()
    source_tables = _dataframes_with_column(app_at, "来源")
    assert source_tables, "应展示来源管理表"
    assert {"来源", "标题", "片段数", "字符数"} <= set(source_tables[0].columns)
    assert len(source_tables[0]) == 6, "内置知识库应列出 6 个来源"

    selectbox_keys = [widget.key for widget in app_at.selectbox]
    assert "kb_remove_source_select" in selectbox_keys
    button_keys = [button.key for button in app_at.button]
    assert "kb_remove_source_btn" in button_keys
