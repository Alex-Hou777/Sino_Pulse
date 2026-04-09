import os
import tempfile
import threading
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import re

import pandas as pd
import streamlit as st
from sqlalchemy import func, desc

from sinopulse.models.database import init_db, get_session
from sinopulse.models.event import Event, Keyword
from sinopulse.models.post import Post
from sinopulse.models.crawl_log import CrawlLog
from sinopulse.models.pipeline_run import PipelineRun, PipelineState
from sinopulse.models.analysis_batch import AnalysisBatch
from sinopulse.models.analysis_result import AnalysisResult
from sinopulse.models.process_batch import ProcessBatchSummary

from sinopulse.engines.event_understanding.engine import EventUnderstandingEngine
from sinopulse.engines.data_acquisition.engine import import_csv
from sinopulse.engines.data_acquisition.importers.csv_importer import preview_csv
from sinopulse.engines.data_acquisition.field_mapper import auto_detect_fields
from sinopulse.engines.political_analysis.skills.label_sampler import (
    SAMPLING_CONFIG,
    build_review_sample,
    export_review_sample_csv,
    get_latest_human_review_metrics,
    import_human_review_rows,
    import_human_reviews_from_csv,
    label_options,
)
from sinopulse.engines.report.skills.platform_comparability import (
    compute_platform_crawl_metrics,
    generate_comparability_note,
    persist_platform_crawl_metrics,
)
from sinopulse.orchestrator.pipeline import (
    DEFAULT_CRAWL_PLATFORMS,
    PipelineConfig,
    get_pipeline_status,
    run_pipeline,
)
from sinopulse.export import export_csv, export_json, export_report
from sinopulse.utils.logger import logger

try:
    import plotly.express as px
except Exception:
    px = None

# 初始化数据库
init_db()

# 配置页面
st.set_page_config(
    page_title="Sino Pulse - 舆情分析系统",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义 CSS 样式
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

# --- 会话状态管理 ---
if "current_event_id" not in st.session_state:
    st.session_state.current_event_id = None
if "active_pipeline_run_id" not in st.session_state:
    st.session_state.active_pipeline_run_id = None

_DEFAULT_EXPORT_FORMATS = ["csv", "report"]
_SHORT_VIDEO_PLATFORMS = {"douyin", "kuaishou"}
_PIPELINE_PRESETS = {
    "Skip-Crawl Verify": {
        "skip_crawl": True,
        "skip_processing": False,
        "crawl_max_count": 50,
    },
    "Smoke 50": {
        "skip_crawl": False,
        "skip_processing": False,
        "crawl_max_count": 50,
    },
    "Full 300": {
        "skip_crawl": False,
        "skip_processing": False,
        "crawl_max_count": 300,
    },
    "Full 500": {
        "skip_crawl": False,
        "skip_processing": False,
        "crawl_max_count": 500,
    },
}
_PIPELINE_SESSION_DEFAULTS = {
    "pipeline_run_mode": "standard",
    "pipeline_export_formats": list(_DEFAULT_EXPORT_FORMATS),
    "pipeline_skip_crawl": True,
    "pipeline_skip_processing": False,
    "pipeline_crawl_max_count": 500,
    "pipeline_parallel_crawl": True,
    "pipeline_max_platform_workers": 4,
    "pipeline_platforms": list(DEFAULT_CRAWL_PLATFORMS),
    "pipeline_platform_order": list(DEFAULT_CRAWL_PLATFORMS),
    "pipeline_short_video_comments": False,
    "pipeline_short_video_comment_trigger_length": 20,
    "pipeline_comment_max_per_post": 20,
}
for _state_key, _state_value in _PIPELINE_SESSION_DEFAULTS.items():
    if _state_key not in st.session_state:
        if isinstance(_state_value, list):
            st.session_state[_state_key] = list(_state_value)
        else:
            st.session_state[_state_key] = _state_value

# --- 工具函数 ---
def run_pipeline_async(config):
    """后台运行流水线"""
    try:
        run_pipeline(config)
    except Exception as e:
        logger.exception("流水线后台线程异常: {}", str(e))


_STANCE_GROUP_MAP = {
    "support": "support",
    "lean_support": "support",
    "neutral": "neutral",
    "lean_oppose": "oppose",
    "oppose": "oppose",
}

_HUMAN_REVIEWER_MODEL = "human_reviewer"
_HUMAN_REVIEW_MODE = "human_review"
_SOURCE_BATCH_PATTERN = re.compile(r"source_batch_(\d+)")
_REVIEW_LABEL_TYPES = ["sentiment", "stance", "topic", "frame"]


def _latest_analysis_batch(session, event_id: int) -> AnalysisBatch | None:
    """获取事件最新分析批次。"""
    return (
        session.query(AnalysisBatch)
        .filter_by(event_id=event_id)
        .order_by(desc(AnalysisBatch.id))
        .first()
    )


def _resolve_day_key(publish_time, crawl_time) -> str:
    """将发布时间归一化到天；缺失时回退 crawl_time。"""
    dt = publish_time or crawl_time
    if isinstance(dt, datetime):
        return dt.date().isoformat()
    return "unknown"


def _render_sentiment_chart(df_sentiment: pd.DataFrame, title: str) -> None:
    """优先渲染饼图；无 plotly 时降级为柱状图。"""
    if df_sentiment.empty:
        st.info("暂无数据")
        return

    if px is not None:
        fig = px.pie(
            df_sentiment,
            values="count",
            names="label",
            title=title,
            hole=0.25,
        )
        st.plotly_chart(fig, use_container_width=True)
        return

    fallback = df_sentiment.set_index("label")[["count"]]
    st.bar_chart(fallback, use_container_width=True)


def _safe_bar_chart(df: pd.DataFrame, index_col: str, value_cols: list[str], empty_text: str) -> None:
    """统一柱状图渲染与空数据处理。"""
    if df.empty:
        st.info(empty_text)
        return
    st.bar_chart(df.set_index(index_col)[value_cols], use_container_width=True)


def _review_state_key(event_id: int, label_type: str) -> str:
    return f"human_review_df_{event_id}_{label_type}"


def _review_export_key(event_id: int, label_type: str) -> str:
    return f"human_review_export_{event_id}_{label_type}"


def _apply_pipeline_preset(name: str) -> None:
    preset = _PIPELINE_PRESETS[name]
    st.session_state.pipeline_skip_crawl = bool(preset["skip_crawl"])
    st.session_state.pipeline_skip_processing = bool(preset["skip_processing"])
    st.session_state.pipeline_crawl_max_count = int(preset["crawl_max_count"])
    st.session_state.pipeline_parallel_crawl = True
    st.session_state.pipeline_max_platform_workers = min(4, len(DEFAULT_CRAWL_PLATFORMS))
    st.session_state.pipeline_platforms = list(DEFAULT_CRAWL_PLATFORMS)
    st.session_state.pipeline_platform_order = list(DEFAULT_CRAWL_PLATFORMS)
    st.session_state.pipeline_short_video_comments = False
    st.session_state.pipeline_short_video_comment_trigger_length = 20
    st.session_state.pipeline_comment_max_per_post = 20


def _resolve_ordered_platforms(selected_platforms: list[str]) -> list[str]:
    selected = [str(platform) for platform in selected_platforms if str(platform).strip()]
    current_order = [
        str(platform)
        for platform in st.session_state.get("pipeline_platform_order", [])
        if str(platform).strip()
    ]
    ordered = [platform for platform in current_order if platform in selected]
    ordered.extend(
        platform
        for platform in DEFAULT_CRAWL_PLATFORMS
        if platform in selected and platform not in ordered
    )
    return ordered


def _render_platform_status_panel(status: dict) -> None:
    platform_status = status.get("platform_status") or {}
    ordered_platforms = platform_status.get("ordered_platforms") or status.get("platforms") or []
    if not ordered_platforms:
        return

    stats_map = platform_status.get("stats") or {}
    completed_platforms = list(platform_status.get("completed_platforms") or [])
    failed_platforms = list(platform_status.get("failed_platforms") or [])
    current_platform = platform_status.get("current_platform") or "待命"
    total_stored = sum(
        int((stats_map.get(platform) or {}).get("total_stored", 0) or 0)
        for platform in ordered_platforms
    )

    st.caption("平台级采集状态")
    metric_cols = st.columns(4)
    metric_cols[0].metric("当前平台", str(current_platform))
    metric_cols[1].metric("已完成平台", len(completed_platforms))
    metric_cols[2].metric("失败平台", len(failed_platforms))
    metric_cols[3].metric("已存储帖子", total_stored)

    info_cols = st.columns(2)
    info_cols[0].write(
        f"**已完成平台:** {' / '.join(completed_platforms) if completed_platforms else '暂无'}"
    )
    info_cols[1].write(
        f"**失败平台:** {' / '.join(failed_platforms) if failed_platforms else '暂无'}"
    )

    platform_rows: list[dict[str, object]] = []
    for platform in ordered_platforms:
        metrics = stats_map.get(platform) or {}
        platform_rows.append(
            {
                "平台": platform,
                "状态": str(metrics.get("status", "pending")),
                "关键词进度": (
                    f"{int(metrics.get('completed_keywords', 0) or 0)} / "
                    f"{int(metrics.get('total_keywords', 0) or 0)}"
                ),
                "失败关键词": int(metrics.get("failed_keywords", 0) or 0),
                "存储帖子": int(metrics.get("total_stored", 0) or 0),
                "短视频评论": int(metrics.get("comment_total_stored", 0) or 0),
                "错误数": int(metrics.get("error_count", 0) or 0),
            }
        )

    st.dataframe(pd.DataFrame(platform_rows), use_container_width=True, hide_index=True)


def _extract_source_batch_id(prompt_version: str) -> int | None:
    text = str(prompt_version or "")
    matched = _SOURCE_BATCH_PATTERN.search(text)
    if not matched:
        return None
    try:
        return int(matched.group(1))
    except (TypeError, ValueError):
        return None


def _claim_key(record_type: str, record_id: int, label_type: str, target: str | None) -> tuple[str, int, str, str | None]:
    normalized_target = str(target).strip() if target else None
    return (
        str(record_type),
        int(record_id),
        str(label_type),
        normalized_target,
    )


def _build_human_review_trend(event_id: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    with get_session() as session:
        batches = (
            session.query(AnalysisBatch)
            .filter(
                AnalysisBatch.event_id == event_id,
                AnalysisBatch.mode == _HUMAN_REVIEW_MODE,
                AnalysisBatch.model_name == _HUMAN_REVIEWER_MODEL,
            )
            .order_by(AnalysisBatch.id.asc())
            .all()
        )

        for batch in batches:
            human_rows = (
                session.query(AnalysisResult)
                .filter(
                    AnalysisResult.batch_id == int(batch.id),
                    AnalysisResult.model_name == _HUMAN_REVIEWER_MODEL,
                )
                .all()
            )
            if not human_rows:
                continue

            source_batch_id = _extract_source_batch_id(str(batch.prompt_version or ""))
            llm_map: dict[tuple[str, int, str, str | None], str] = {}
            if source_batch_id is not None:
                source_rows = (
                    session.query(AnalysisResult)
                    .filter(
                        AnalysisResult.batch_id == int(source_batch_id),
                        AnalysisResult.record_type == "post",
                    )
                    .all()
                )
                for source_row in source_rows:
                    key = _claim_key(
                        record_type=str(source_row.record_type),
                        record_id=int(source_row.record_id),
                        label_type=str(source_row.label_type),
                        target=str(source_row.target) if source_row.target else None,
                    )
                    llm_map[key] = str(source_row.label_value or "")

            bucket: dict[str, dict[str, int]] = {}
            for human_row in human_rows:
                label_type = str(human_row.label_type or "unknown")
                stats = bucket.setdefault(
                    label_type,
                    {"reviewed": 0, "compared": 0, "matched": 0},
                )
                stats["reviewed"] += 1
                key = _claim_key(
                    record_type=str(human_row.record_type),
                    record_id=int(human_row.record_id),
                    label_type=label_type,
                    target=str(human_row.target) if human_row.target else None,
                )
                llm_label = llm_map.get(key)
                if llm_label is None:
                    continue
                stats["compared"] += 1
                if str(llm_label).strip().lower() == str(human_row.label_value or "").strip().lower():
                    stats["matched"] += 1

            created_at = batch.created_at
            if isinstance(created_at, datetime):
                batch_time = created_at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M")
            else:
                batch_time = str(batch.created_at or "")

            for label_type, stats in bucket.items():
                compared = int(stats["compared"])
                matched = int(stats["matched"])
                reviewed = int(stats["reviewed"])
                agreement_rate = float(matched / compared) if compared > 0 else 0.0
                rows.append(
                    {
                        "batch_id": int(batch.id),
                        "created_at": batch_time,
                        "label_type": label_type,
                        "reviewed_count": reviewed,
                        "compared_count": compared,
                        "matched_count": matched,
                        "agreement_rate": round(agreement_rate, 4),
                        "source_batch_id": int(source_batch_id) if source_batch_id is not None else None,
                    }
                )

    if not rows:
        return pd.DataFrame(
            columns=[
                "batch_id",
                "created_at",
                "label_type",
                "reviewed_count",
                "compared_count",
                "matched_count",
                "agreement_rate",
                "source_batch_id",
            ]
        )
    return pd.DataFrame(rows).sort_values(["batch_id", "label_type"], ascending=[True, True])


def _load_platform_metrics(event_id: int, crawl_batch_id: str, persist: bool) -> dict[str, dict[str, float | str]]:
    metrics_map = (
        persist_platform_crawl_metrics(event_id=event_id, crawl_batch_id=crawl_batch_id)
        if persist
        else compute_platform_crawl_metrics(event_id=event_id, crawl_batch_id=crawl_batch_id)
    )
    return {platform: asdict(metric) for platform, metric in metrics_map.items()}

# --- 侧边栏：事件选择与导航 ---
with st.sidebar:
    st.title("📌 Sino Pulse")
    st.caption("基于 LLM 的中文社交媒体舆情分析系统")
    st.divider()

    # 1. 选择事件
    with get_session() as session:
        events = session.query(Event).order_by(desc(Event.id)).all()
        event_options = {e.id: f"{e.name} (ID: {e.id})" for e in events}
        
        selected_event_id = st.selectbox(
            "选择当前事件",
            options=list(event_options.keys()),
            format_func=lambda x: event_options[x],
            index=None if st.session_state.current_event_id is None else list(event_options.keys()).index(st.session_state.current_event_id) if st.session_state.current_event_id in event_options else None,
            placeholder="请先选择一个事件..."
        )
        
        if selected_event_id != st.session_state.current_event_id:
            st.session_state.current_event_id = selected_event_id
            st.rerun()

    st.divider()
    # 2. 页面导航
    menu = ["🎯 事件管理", "📁 数据管理", "🧠 分析控制", "📖 报告查看", "🧪 人工校验", "📊 平台质量看板", "📤 数据导出"]
    page = st.radio("功能导航", menu)

# --- 页面 1: 事件管理 ---
if page == "🎯 事件管理":
    st.header("🎯 事件管理")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("🆕 创建新事件")
        with st.form("create_event_form", clear_on_submit=True):
            new_event_name = st.text_input("事件名称", placeholder="例如：中美半导体贸易限制")
            run_mode = st.selectbox("分析强度", ["economy", "standard", "research"], index=1)
            submit_btn = st.form_submit_button("解析并创建", type="primary", use_container_width=True)
            
            if submit_btn:
                if not new_event_name:
                    st.error("请输入事件名称")
                else:
                    with st.spinner("Engine 1 正在解析事件结构与关键词..."):
                        try:
                            engine = EventUnderstandingEngine(run_mode=run_mode)
                            event_config = engine.parse_event(event_name=new_event_name)
                            with get_session() as session:
                                event = engine.save_event(session, event_config)
                                session.commit()
                                st.session_state.current_event_id = event.id
                                st.success(f"事件 '{event.name}' 已创建！")
                                st.rerun()
                        except Exception as e:
                            st.error(f"创建失败: {e}")

    with col2:
        st.subheader("📋 事件列表")
        with get_session() as session:
            events_list = session.query(Event).order_by(desc(Event.id)).all()
            if not events_list:
                st.info("暂无事件，请先创建。")
            else:
                for ev in events_list:
                    with st.expander(f"**{ev.name}** (ID: {ev.id}) - {ev.created_at.strftime('%Y-%m-%d')}"):
                        keywords = session.query(Keyword).filter_by(event_id=ev.id).all()
                        st.write(f"**描述:** {ev.description or '无'}")
                        st.write(f"**关键词数:** {len(keywords)} | **状态:** `{ev.status}`")

                        if keywords:
                            primary = [kw.keyword for kw in keywords if kw.is_primary]
                            expanded = [kw.keyword for kw in keywords if not kw.is_primary]
                            if primary:
                                st.write(f"**核心词条:** {', '.join(primary)}")
                            if expanded:
                                st.write(f"**扩展词条:** {', '.join(expanded)}")

                        del_col1, del_col2 = st.columns([4, 1])
                        if del_col2.button("🗑️ 删除", key=f"del_{ev.id}"):
                            session.delete(ev)
                            session.commit()
                            if st.session_state.current_event_id == ev.id:
                                st.session_state.current_event_id = None
                            st.rerun()

# --- 页面 2: 数据管理 ---
elif page == "📁 数据管理":
    st.header("📁 数据管理")
    
    if not st.session_state.current_event_id:
        st.warning("请在左侧侧边栏选择一个事件。")
    else:
        with get_session() as session:
            # 1. 统计卡片
            st.subheader("📊 数据概览")
            total = session.query(Post).filter_by(event_id=st.session_state.current_event_id).count()
            deduped = session.query(Post).filter_by(event_id=st.session_state.current_event_id, is_duplicate=False).count()
            sampled = session.query(Post).filter_by(event_id=st.session_state.current_event_id, is_sample=True).count()
            clusters = session.query(func.count(func.distinct(Post.cluster_id))).filter(Post.event_id == st.session_state.current_event_id, Post.cluster_id.isnot(None)).scalar()
            
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("总帖子数", total)
            c2.metric("去重后数量", deduped)
            c3.metric("采样数量 (分析用)", sampled)
            c4.metric("聚类数", clusters or 0)

            st.subheader("📈 数据可视化")
            v1, v2 = st.columns(2)

            platform_rows = (
                session.query(Post.platform, func.count(Post.id))
                .filter(Post.event_id == st.session_state.current_event_id)
                .group_by(Post.platform)
                .order_by(func.count(Post.id).desc())
                .all()
            )
            df_platform = pd.DataFrame(
                [{"platform": str(p or "unknown"), "count": int(c)} for p, c in platform_rows]
            )

            latest_process = (
                session.query(ProcessBatchSummary)
                .filter(ProcessBatchSummary.event_id == st.session_state.current_event_id)
                .order_by(desc(ProcessBatchSummary.id))
                .first()
            )
            if latest_process:
                df_funnel = pd.DataFrame(
                    [
                        {"stage": "原始输入", "count": int(latest_process.total_input or 0)},
                        {"stage": "去重后", "count": int(latest_process.total_after_dedup or 0)},
                        {"stage": "过滤后", "count": int(latest_process.total_after_filter or 0)},
                        {"stage": "采样", "count": int(latest_process.num_samples or 0)},
                    ]
                )
            else:
                df_funnel = pd.DataFrame(columns=["stage", "count"])

            with v1:
                st.caption("各平台数据量")
                _safe_bar_chart(
                    df_platform,
                    index_col="platform",
                    value_cols=["count"],
                    empty_text="暂无数据",
                )

            with v2:
                st.caption("数据清洗漏斗（最新处理批次）")
                _safe_bar_chart(
                    df_funnel,
                    index_col="stage",
                    value_cols=["count"],
                    empty_text="暂无数据",
                )

            st.divider()
            
            # 2. 选项卡：浏览与导入
            t1, t2 = st.tabs(["🔍 数据浏览", "📥 CSV 导入"])
            
            with t1:
                col_f1, col_f2, col_f3 = st.columns(3)
                platforms = session.query(func.distinct(Post.platform)).filter_by(event_id=st.session_state.current_event_id).all()
                p_options = ["全部"] + [p[0] for p in platforms]
                
                f_plat = col_f1.selectbox("平台", p_options)
                f_sample = col_f2.selectbox("采样状态", ["全部", "仅样本", "非样本"])
                search_q = col_f3.text_input("内容搜索")
                
                query = session.query(Post).filter_by(event_id=st.session_state.current_event_id)
                if f_plat != "全部": query = query.filter_by(platform=f_plat)
                if f_sample == "仅样本": query = query.filter_by(is_sample=True)
                elif f_sample == "非样本": query = query.filter_by(is_sample=False)
                if search_q: query = query.filter(Post.content.contains(search_q))
                
                posts = query.order_by(desc(Post.publish_time)).limit(100).all()
                if posts:
                    df = pd.DataFrame([{
                        "ID": p.id, "平台": p.platform, "发布时间": p.publish_time,
                        "正文": p.content[:50] + "...", "点赞": p.likes, "样本": "🎯" if p.is_sample else ""
                    } for p in posts])
                    st.dataframe(df, use_container_width=True)
                else:
                    st.info("没有找到匹配的数据。")

            with t2:
                uploaded_file = st.file_uploader("上传社交媒体数据 (CSV)", type=["csv"])
                if uploaded_file:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name
                    
                    try:
                        p_res = preview_csv(tmp_path)
                        st.write("### 数据预览 (前5行)")
                        st.dataframe(pd.DataFrame(p_res["rows"]).head(5))
                        
                        cols = p_res["columns"]
                        mapping = auto_detect_fields(cols)
                        
                        st.write("### 字段映射确认")
                        m_cols = st.columns(3)
                        final_map = {}
                        target_fields = ["platform", "original_id", "content", "publish_time", "likes", "comments_count", "reposts"]
                        for i, field in enumerate(target_fields):
                            with m_cols[i % 3]:
                                final_map[field] = st.selectbox(f"映射 {field}", [None] + cols, index=cols.index(mapping[field]) + 1 if field in mapping and mapping[field] in cols else 0)
                        
                        if st.button("开始导入", type="primary"):
                            with st.spinner("导入中..."):
                                res = import_csv(tmp_path, st.session_state.current_event_id, final_map)
                                st.success(f"导入完成！成功: {res.success_count}, 跳过: {res.skipped_count}")
                                st.rerun()
                    finally:
                        if os.path.exists(tmp_path): os.remove(tmp_path)

# --- 页面 3: 分析控制 ---
elif page == "🧠 分析控制":
    st.header("🧠 分析控制中心")
    
    if not st.session_state.current_event_id:
        st.warning("请先选择一个事件。")
    else:
        # 1. 配置区域
        with st.expander("⚙️ 运行配置", expanded=True):
            preset_cols = st.columns(4)
            for preset_col, preset_name in zip(preset_cols, _PIPELINE_PRESETS.keys()):
                if preset_col.button(preset_name, use_container_width=True):
                    _apply_pipeline_preset(preset_name)
                    st.rerun()

            col_c1, col_c2 = st.columns(2)
            run_mode = col_c1.radio(
                "运行模式",
                ["economy", "standard", "research"],
                horizontal=True,
                key="pipeline_run_mode",
            )
            exp_formats = col_c2.multiselect(
                "导出格式",
                ["csv", "json", "report"],
                key="pipeline_export_formats",
            )

            strategy_cols = st.columns([1.2, 1.0, 1.8])
            parallel_crawl = strategy_cols[0].checkbox(
                "启用跨平台并行",
                key="pipeline_parallel_crawl",
            )
            max_platform_workers = strategy_cols[1].number_input(
                "平台并行 Worker",
                min_value=1,
                max_value=len(DEFAULT_CRAWL_PLATFORMS),
                step=1,
                key="pipeline_max_platform_workers",
                disabled=not parallel_crawl,
            )
            strategy_label = (
                "跨平台并行 / 平台内关键词串行"
                if parallel_crawl
                else "全串行"
            )
            strategy_cols[2].info(f"采集策略：{strategy_label}")

            selected_platforms = st.multiselect(
                "采集平台（七选多，默认全选）",
                DEFAULT_CRAWL_PLATFORMS,
                key="pipeline_platforms",
                help="这里的选项会显式传入 Pipeline，不再静默回退到旧的默认平台列表。",
            )
            ordered_platforms = _resolve_ordered_platforms(selected_platforms)
            order_seed = pd.DataFrame(
                {
                    "platform": ordered_platforms,
                    "priority": list(range(1, len(ordered_platforms) + 1)),
                }
            )
            if ordered_platforms:
                edited_order_df = st.data_editor(
                    order_seed,
                    column_config={
                        "platform": st.column_config.TextColumn("平台"),
                        "priority": st.column_config.NumberColumn(
                            "执行顺序",
                            min_value=1,
                            max_value=max(1, len(ordered_platforms)),
                            step=1,
                            required=True,
                        ),
                    },
                    disabled=["platform"],
                    hide_index=True,
                    use_container_width=True,
                )
                ordered_platforms = (
                    edited_order_df.assign(
                        priority=lambda df: pd.to_numeric(
                            df["priority"],
                            errors="coerce",
                        ).fillna(len(ordered_platforms) + 1)
                    )
                    .sort_values(["priority", "platform"], kind="stable")
                    ["platform"]
                    .astype(str)
                    .tolist()
                )
            st.session_state.pipeline_platform_order = ordered_platforms
            st.caption(
                "实际执行顺序: "
                + (" -> ".join(ordered_platforms) if ordered_platforms else "未选择平台")
            )

            col_s1, col_s2 = st.columns(2)
            skip_crawl = col_s1.checkbox(
                "跳过爬虫 (使用本地/导入数据)",
                key="pipeline_skip_crawl",
            )
            skip_processing = col_s2.checkbox(
                "跳过预处理 (若数据已聚类)",
                key="pipeline_skip_processing",
            )

            crawl_max_count = st.number_input(
                "每个关键词最大采集条数",
                min_value=10,
                max_value=5000,
                step=50,
                key="pipeline_crawl_max_count",
                help="常用预设：Smoke=50，Full=300/500。",
                disabled=skip_crawl,
            )

            short_video_selected = any(
                platform in _SHORT_VIDEO_PLATFORMS for platform in ordered_platforms
            )
            comment_cols = st.columns(3)
            short_video_comments_enabled = comment_cols[0].checkbox(
                "抓取短视频评论（抖音/快手）",
                key="pipeline_short_video_comments",
                disabled=skip_crawl or not short_video_selected,
            )
            short_video_comment_trigger_length = comment_cols[1].number_input(
                "评论抓取触发阈值",
                min_value=1,
                max_value=200,
                step=1,
                key="pipeline_short_video_comment_trigger_length",
                help="仅当短视频文案长度不低于该阈值时，自动补抓评论。",
                disabled=skip_crawl or not short_video_selected or not short_video_comments_enabled,
            )
            comment_max_per_post = comment_cols[2].number_input(
                "每帖评论上限",
                min_value=5,
                max_value=200,
                step=5,
                key="pipeline_comment_max_per_post",
                disabled=skip_crawl or not short_video_selected or not short_video_comments_enabled,
            )
            if skip_crawl or not short_video_selected:
                short_video_comments_enabled = False

            if st.button("🚀 启动完整分析流水线", type="primary", use_container_width=True):
                if not exp_formats:
                    st.error("请至少选择一种导出格式。")
                elif not skip_crawl and not ordered_platforms:
                    st.error("请至少选择一个采集平台。")
                else:
                    config = PipelineConfig(
                        event_id=st.session_state.current_event_id,
                        run_mode=run_mode,
                        skip_crawl=skip_crawl,
                        skip_processing=skip_processing,
                        crawl_max_count=int(crawl_max_count),
                        platforms=ordered_platforms,
                        parallel_crawl=bool(parallel_crawl),
                        max_platform_workers=int(max_platform_workers),
                        auto_comment_for_short_video=bool(short_video_comments_enabled),
                        short_video_comment_trigger_length=int(short_video_comment_trigger_length),
                        comment_max_per_post=int(comment_max_per_post),
                        export_formats=exp_formats,
                    )
                    thread = threading.Thread(target=run_pipeline_async, args=(config,))
                    thread.start()
                    st.toast("流水线已在后台启动！")
                    time.sleep(1)
                    with get_session() as session:
                        last_run = (
                            session.query(PipelineRun)
                            .filter_by(event_id=st.session_state.current_event_id)
                            .order_by(desc(PipelineRun.id))
                            .first()
                        )
                        if last_run:
                            st.session_state.active_pipeline_run_id = last_run.id
                    st.rerun()

        # 2. 实时进度面板
        if st.session_state.active_pipeline_run_id:
            st.divider()
            st.subheader("⏳ 实时进度")
            status_container = st.empty()

            status = get_pipeline_status(st.session_state.active_pipeline_run_id)
            with status_container.container():
                st.write(f"**当前步骤:** `{status['current_engine'] or '初始化...'}`")
                st.progress(status['progress'], text=f"进度: {int(status['progress']*100)}%")
                strategy_text = (
                    "跨平台并行 / 平台内关键词串行"
                    if status.get("parallel_crawl", True)
                    else "全串行"
                )
                st.caption(
                    f"采集策略：{strategy_text} | 平台 Worker: {int(status.get('max_platform_workers', 1) or 1)}"
                )
                _render_platform_status_panel(status)

                c_ok, c_err = st.columns(2)
                c_ok.write("**✅ 已完成:**")
                for eng in status['completed_engines']:
                    c_ok.caption(f"- {eng}")

                if status['error_message']:
                    st.error(f"❌ 运行错误: {status['error_message']}")

            terminal_states = {
                PipelineState.COMPLETED.value,
                PipelineState.FAILED.value,
                PipelineState.PARTIAL_FAILED.value,
            }
            if status['state'] in terminal_states:
                if status['state'] == PipelineState.COMPLETED.value:
                    st.success("🎉 分析已圆满完成！")
                elif status['state'] == PipelineState.PARTIAL_FAILED.value:
                    st.warning("⚠️ 分析部分完成：有部分 Engine 失败，请查看错误信息。")
                st.session_state.active_pipeline_run_id = None
            else:
                time.sleep(2)
                st.rerun()

        # 3. 结果可视化
        st.divider()
        st.subheader("📊 分析结果可视化")
        with get_session() as session:
            latest_batch = _latest_analysis_batch(session, st.session_state.current_event_id)
            if latest_batch is None:
                st.info("暂无数据")
            else:
                sentiment_rows = (
                    session.query(AnalysisResult.label_value, func.count(AnalysisResult.id))
                    .join(Post, Post.id == AnalysisResult.record_id)
                    .filter(
                        AnalysisResult.batch_id == latest_batch.id,
                        AnalysisResult.record_type == "post",
                        AnalysisResult.label_type == "sentiment",
                        Post.event_id == st.session_state.current_event_id,
                    )
                    .group_by(AnalysisResult.label_value)
                    .all()
                )
                df_sentiment = pd.DataFrame(
                    [{"label": str(label), "count": int(cnt)} for label, cnt in sentiment_rows],
                    columns=["label", "count"],
                )
                if not df_sentiment.empty:
                    df_sentiment = df_sentiment.sort_values("count", ascending=False)

                _render_sentiment_chart(df_sentiment, title="情感分布")

                col_v1, col_v2 = st.columns(2)

                with col_v1:
                    st.caption("各 target 立场分布")
                    stance_rows = (
                        session.query(
                            AnalysisResult.target,
                            AnalysisResult.label_value,
                            func.count(AnalysisResult.id),
                        )
                        .join(Post, Post.id == AnalysisResult.record_id)
                        .filter(
                            AnalysisResult.batch_id == latest_batch.id,
                            AnalysisResult.record_type == "post",
                            AnalysisResult.label_type == "stance",
                            AnalysisResult.target.isnot(None),
                            Post.event_id == st.session_state.current_event_id,
                        )
                        .group_by(AnalysisResult.target, AnalysisResult.label_value)
                        .all()
                    )
                    df_stance = pd.DataFrame(
                        [
                            {
                                "target": str(target),
                                "label": str(label),
                                "count": int(cnt),
                            }
                            for target, label, cnt in stance_rows
                        ]
                    )
                    if df_stance.empty:
                        st.info("暂无数据")
                    else:
                        pivot = (
                            df_stance.pivot_table(
                                index="target",
                                columns="label",
                                values="count",
                                aggfunc="sum",
                                fill_value=0,
                            )
                            .astype(int)
                        )
                        pivot["__total__"] = pivot.sum(axis=1)
                        pivot = pivot.sort_values("__total__", ascending=False).head(10)
                        pivot = pivot.drop(columns=["__total__"])
                        st.bar_chart(pivot, use_container_width=True)

                with col_v2:
                    st.caption("议题分布")
                    topic_rows = (
                        session.query(AnalysisResult.label_value, func.count(AnalysisResult.id))
                        .join(Post, Post.id == AnalysisResult.record_id)
                        .filter(
                            AnalysisResult.batch_id == latest_batch.id,
                            AnalysisResult.record_type == "post",
                            AnalysisResult.label_type == "topic",
                            Post.event_id == st.session_state.current_event_id,
                        )
                        .group_by(AnalysisResult.label_value)
                        .order_by(func.count(AnalysisResult.id).desc())
                        .all()
                    )
                    df_topic = pd.DataFrame(
                        [{"topic": str(topic), "count": int(cnt)} for topic, cnt in topic_rows]
                    )
                    _safe_bar_chart(
                        df_topic,
                        index_col="topic",
                        value_cols=["count"],
                        empty_text="暂无数据",
                    )

        # 4. 历史记录
        st.divider()
        st.subheader("📜 历史运行记录")
        with get_session() as session:
            runs = session.query(PipelineRun).filter_by(event_id=st.session_state.current_event_id).order_by(desc(PipelineRun.id)).limit(10).all()
            if runs:
                df_runs = pd.DataFrame([{
                    "ID": r.id, "模式": r.mode, "状态": r.state.value, "耗时": str(r.ended_at - r.started_at).split(".")[0] if r.ended_at else "运行中", "开始时间": r.started_at.strftime("%Y-%m-%d %H:%M")
                } for r in runs])
                st.table(df_runs)
            else:
                st.info("该事件尚无分析历史。")

# --- 页面 4: 报告查看 ---
elif page == "📖 报告查看":
    st.header("📖 报告查看")
    
    if not st.session_state.current_event_id:
        st.warning("请先选择一个事件。")
    else:
        report_dir = Path("reports")
        report_dir.mkdir(exist_ok=True)
        # 获取匹配当前事件的报告文件 (文件名通常含 event_id 或名称)
        with get_session() as session:
            ev = session.get(Event, st.session_state.current_event_id)
            latest_batch = _latest_analysis_batch(session, st.session_state.current_event_id)

            st.subheader("📈 情感/立场时间趋势")
            if latest_batch is None:
                st.info("暂无数据")
            else:
                trend_rows = (
                    session.query(
                        Post.publish_time,
                        Post.crawl_time,
                        AnalysisResult.label_type,
                        AnalysisResult.label_value,
                    )
                    .join(Post, Post.id == AnalysisResult.record_id)
                    .filter(
                        AnalysisResult.batch_id == latest_batch.id,
                        AnalysisResult.record_type == "post",
                        AnalysisResult.label_type.in_(["sentiment", "stance"]),
                        Post.event_id == st.session_state.current_event_id,
                    )
                    .all()
                )

                day_sentiment = defaultdict(lambda: defaultdict(int))
                day_stance = defaultdict(lambda: defaultdict(int))

                for publish_time, crawl_time, label_type, label_value in trend_rows:
                    day_key = _resolve_day_key(publish_time, crawl_time)
                    if day_key == "unknown":
                        continue

                    if label_type == "sentiment":
                        if label_value in {"positive", "strong_positive"}:
                            day_sentiment[day_key]["positive"] += 1
                        elif label_value in {"negative", "strong_negative"}:
                            day_sentiment[day_key]["negative"] += 1
                        else:
                            day_sentiment[day_key]["neutral"] += 1
                    elif label_type == "stance":
                        stance_group = _STANCE_GROUP_MAP.get(str(label_value))
                        if stance_group:
                            day_stance[day_key][stance_group] += 1

                t1, t2 = st.columns(2)

                with t1:
                    st.caption("情感趋势（按天）")
                    sentiment_days = sorted(day_sentiment.keys())
                    if not sentiment_days:
                        st.info("暂无数据")
                    else:
                        df_sentiment_trend = pd.DataFrame(
                            [
                                {
                                    "date": day,
                                    "positive": day_sentiment[day].get("positive", 0),
                                    "neutral": day_sentiment[day].get("neutral", 0),
                                    "negative": day_sentiment[day].get("negative", 0),
                                }
                                for day in sentiment_days
                            ]
                        )
                        st.line_chart(
                            df_sentiment_trend.set_index("date"),
                            use_container_width=True,
                        )

                with t2:
                    st.caption("立场趋势（按天）")
                    stance_days = sorted(day_stance.keys())
                    if not stance_days:
                        st.info("暂无数据")
                    else:
                        df_stance_trend = pd.DataFrame(
                            [
                                {
                                    "date": day,
                                    "support": day_stance[day].get("support", 0),
                                    "neutral": day_stance[day].get("neutral", 0),
                                    "oppose": day_stance[day].get("oppose", 0),
                                }
                                for day in stance_days
                            ]
                        )
                        st.line_chart(
                            df_stance_trend.set_index("date"),
                            use_container_width=True,
                        )

            st.divider()
            # 简单策略：查找包含 event 名称或 ID 的 .md 文件
            files = list(report_dir.glob("*.md"))
            matched_files = [f for f in files if str(ev.id) in f.name or ev.name in f.name]
            
            if not matched_files:
                st.info("暂无该事件的报告，请前往 '分析控制' 生成报告。")
            else:
                selected_file = st.selectbox("选择报告版本", matched_files, format_func=lambda x: x.name)
                content = selected_file.read_text(encoding="utf-8")
                html_file = selected_file.with_suffix(".html")
                pdf_file = selected_file.with_suffix(".pdf")

                # 元数据 (简单解析 Markdown 的字数和标题)
                word_count = len(content)
                section_count = content.count("# ")
                
                st.divider()
                st.caption(f"📅 文件生成时间: {datetime.fromtimestamp(selected_file.stat().st_mtime).strftime('%Y-%m-%d %H:%M')} | 📝 约 {word_count} 字 | 📑 {section_count} 个章节")
                st.write(f"**Markdown:** `{selected_file}`")
                st.write(f"**HTML:** `{html_file}`" if html_file.exists() else "**HTML:** 未生成")
                st.write(f"**PDF:** `{pdf_file}`" if pdf_file.exists() else "**PDF:** 未生成")

                download_cols = st.columns(3)
                download_cols[0].download_button(
                    "📂 下载 Markdown 报告",
                    content,
                    file_name=selected_file.name,
                    mime="text/markdown",
                    use_container_width=True,
                )
                if html_file.exists():
                    download_cols[1].download_button(
                        "🌐 下载 HTML 报告",
                        html_file.read_text(encoding="utf-8"),
                        file_name=html_file.name,
                        mime="text/html",
                        use_container_width=True,
                    )
                if pdf_file.exists():
                    download_cols[2].download_button(
                        "🧾 下载 PDF 报告",
                        pdf_file.read_bytes(),
                        file_name=pdf_file.name,
                        mime="application/pdf",
                        use_container_width=True,
                    )
                
                st.markdown(content)

# --- 页面 5: 人工校验 ---
elif page == "🧪 人工校验":
    st.header("🧪 人工校验中心")

    if not st.session_state.current_event_id:
        st.warning("请先选择一个事件。")
    else:
        event_id = int(st.session_state.current_event_id)
        latest_metrics = get_latest_human_review_metrics(event_id=event_id)
        metrics_by_label = latest_metrics.get("by_label_type", {}) or {}

        metric_cols = st.columns(4)
        metric_cols[0].metric("最近一致率", f"{float(latest_metrics.get('agreement_rate', 0.0)):.2%}")
        metric_cols[1].metric("人工复核数", int(latest_metrics.get("reviewed_count", 0) or 0))
        metric_cols[2].metric("可比对样本", int(latest_metrics.get("compared_count", 0) or 0))
        metric_cols[3].metric("最近人工批次", int(latest_metrics.get("human_batch_id", 0) or 0))

        tabs = st.tabs([f"🏷️ {label_type}" for label_type in _REVIEW_LABEL_TYPES])
        for tab, label_type in zip(tabs, _REVIEW_LABEL_TYPES):
            with tab:
                label_stats = metrics_by_label.get(label_type, {}) or {}
                st.caption(
                    "最近该标签一致率：{:.2%}（reviewed={}, compared={}, matched={}）".format(
                        float(label_stats.get("agreement_rate", 0.0) or 0.0),
                        int(label_stats.get("reviewed", 0) or 0),
                        int(label_stats.get("compared", 0) or 0),
                        int(label_stats.get("matched", 0) or 0),
                    )
                )

                with st.expander("⚙️ 抽样配置", expanded=False):
                    conf_col1, conf_col2 = st.columns(2)
                    selected_size = int(
                        conf_col1.number_input(
                            "抽样总量",
                            min_value=10,
                            max_value=500,
                            value=int(SAMPLING_CONFIG.get("total_sample_size", 100)),
                            step=10,
                            key=f"sample_size_{event_id}_{label_type}",
                        )
                    )
                    selected_threshold = float(
                        conf_col2.slider(
                            "低置信度阈值",
                            min_value=0.0,
                            max_value=1.0,
                            value=float(SAMPLING_CONFIG.get("confidence_threshold", 0.8)),
                            step=0.01,
                            key=f"sample_threshold_{event_id}_{label_type}",
                        )
                    )

                    ratio_col1, ratio_col2, ratio_col3 = st.columns(3)
                    low_ratio = float(
                        ratio_col1.slider(
                            "低置信度占比",
                            min_value=0.0,
                            max_value=1.0,
                            value=float(SAMPLING_CONFIG.get("low_confidence_ratio", 0.4)),
                            step=0.05,
                            key=f"sample_low_ratio_{event_id}_{label_type}",
                        )
                    )
                    stratified_ratio = float(
                        ratio_col2.slider(
                            "分层占比",
                            min_value=0.0,
                            max_value=1.0,
                            value=float(SAMPLING_CONFIG.get("stratified_ratio", 0.4)),
                            step=0.05,
                            key=f"sample_strat_ratio_{event_id}_{label_type}",
                        )
                    )
                    random_ratio = float(
                        ratio_col3.slider(
                            "随机占比",
                            min_value=0.0,
                            max_value=1.0,
                            value=float(SAMPLING_CONFIG.get("random_ratio", 0.2)),
                            step=0.05,
                            key=f"sample_random_ratio_{event_id}_{label_type}",
                        )
                    )

                    if st.button(
                        "生成抽样并加载校验表",
                        type="primary",
                        key=f"build_sample_{event_id}_{label_type}",
                    ):
                        try:
                            sampling = build_review_sample(
                                event_id=event_id,
                                label_type=label_type,
                                config={
                                    "total_sample_size": selected_size,
                                    "low_confidence_ratio": low_ratio,
                                    "stratified_ratio": stratified_ratio,
                                    "random_ratio": random_ratio,
                                    "confidence_threshold": selected_threshold,
                                },
                            )
                            review_key = _review_state_key(event_id, label_type)
                            st.session_state[review_key] = pd.DataFrame(
                                [
                                    {
                                        "selected": False,
                                        "id": int(row.id),
                                        "record_id": int(row.record_id),
                                        "content": row.content,
                                        "llm_label": row.llm_label,
                                        "confidence": float(row.confidence),
                                        "label_type": row.label_type,
                                        "target": row.target or "",
                                        "source_batch_id": int(row.source_batch_id),
                                        "platform": row.platform,
                                        "llm_model": row.llm_model,
                                        "llm_prompt_version": row.llm_prompt_version,
                                        "human_label": "",
                                        "review_action": "",
                                        "review_note": "",
                                    }
                                    for row in sampling.records
                                ]
                            )

                            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                            export_path = Path("exports") / (
                                f"human_review_event{event_id}_batch{sampling.source_batch_id}_{sampling.label_type}_{ts}.csv"
                            )
                            export_review_sample_csv(sampling=sampling, output_path=export_path)
                            st.session_state[_review_export_key(event_id, label_type)] = str(export_path)
                            st.success(
                                f"抽样完成：{sampling.sampled}/{sampling.total_candidates} 条，"
                                f"来源批次={sampling.source_batch_id}。"
                            )
                        except Exception as exc:
                            st.error(f"抽样失败: {exc}")

                export_path_str = st.session_state.get(_review_export_key(event_id, label_type))
                if export_path_str and os.path.exists(export_path_str):
                    with open(export_path_str, "rb") as fp:
                        st.download_button(
                            "⬇️ 下载抽样 CSV",
                            fp,
                            file_name=os.path.basename(export_path_str),
                            mime="text/csv",
                            use_container_width=True,
                            key=f"download_sample_csv_{event_id}_{label_type}",
                        )

                review_key = _review_state_key(event_id, label_type)
                review_df = st.session_state.get(review_key)
                if not isinstance(review_df, pd.DataFrame) or review_df.empty:
                    st.info("该标签类型暂无已加载抽样，请先生成抽样。")
                    continue

                for must_col, default_val in (
                    ("selected", False),
                    ("human_label", ""),
                    ("review_action", ""),
                    ("review_note", ""),
                ):
                    if must_col not in review_df.columns:
                        review_df[must_col] = default_val

                options = label_options(label_type)
                if not options:
                    llm_values = sorted({
                        str(v).strip()
                        for v in review_df.get("llm_label", pd.Series(dtype=str)).tolist()
                        if str(v).strip()
                    })
                    options = llm_values or [""]

                editable_df = st.data_editor(
                    review_df,
                    use_container_width=True,
                    height=320,
                    column_config={
                        "selected": st.column_config.CheckboxColumn("选中"),
                        "human_label": st.column_config.SelectboxColumn(
                            "人工标签",
                            options=options,
                            required=False,
                        ),
                        "review_action": st.column_config.SelectboxColumn(
                            "动作",
                            options=["", "confirm", "correct"],
                            required=False,
                        ),
                        "review_note": st.column_config.TextColumn("备注"),
                    },
                    disabled=[
                        "id",
                        "record_id",
                        "content",
                        "llm_label",
                        "confidence",
                        "label_type",
                        "target",
                        "source_batch_id",
                        "platform",
                        "llm_model",
                        "llm_prompt_version",
                    ],
                    key=f"editor_{event_id}_{label_type}",
                )
                st.session_state[review_key] = editable_df

                selected_mask = editable_df["selected"].fillna(False).astype(bool)
                selected_count = int(selected_mask.sum())
                reviewed_count = int(
                    editable_df["human_label"].astype(str).str.strip().replace({"nan": ""}).ne("").sum()
                )
                st.caption(f"已校验 {reviewed_count}/{len(editable_df)} | 当前选中 {selected_count} 条")

                batch_col1, batch_col2, batch_col3 = st.columns([1.2, 1.2, 1.0])
                if batch_col1.button("批量确认已选", key=f"batch_confirm_{event_id}_{label_type}"):
                    if selected_count <= 0:
                        st.warning("请先勾选需要批量处理的样本。")
                    else:
                        st.session_state[review_key].loc[selected_mask, "human_label"] = (
                            st.session_state[review_key].loc[selected_mask, "llm_label"].astype(str).str.strip()
                        )
                        st.session_state[review_key].loc[selected_mask, "review_action"] = "confirm"
                        st.success(f"已批量确认 {selected_count} 条。")
                        st.rerun()

                batch_corrected_label = batch_col2.selectbox(
                    "批量修正为",
                    options=options,
                    index=0 if options else None,
                    key=f"batch_correct_label_{event_id}_{label_type}",
                )
                if batch_col2.button("批量修正已选", key=f"batch_correct_{event_id}_{label_type}"):
                    if selected_count <= 0:
                        st.warning("请先勾选需要批量处理的样本。")
                    else:
                        st.session_state[review_key].loc[selected_mask, "human_label"] = str(batch_corrected_label).strip()
                        st.session_state[review_key].loc[selected_mask, "review_action"] = "correct"
                        st.success(f"已批量修正 {selected_count} 条。")
                        st.rerun()

                if batch_col3.button("清空勾选", key=f"batch_clear_{event_id}_{label_type}"):
                    st.session_state[review_key]["selected"] = False
                    st.rerun()

                action_col1, action_col2 = st.columns(2)
                if action_col1.button(
                    "写入人工校验结果并计算一致率",
                    use_container_width=True,
                    key=f"import_review_rows_{event_id}_{label_type}",
                ):
                    try:
                        rows = st.session_state[review_key].to_dict(orient="records")
                        result = import_human_review_rows(event_id=event_id, rows=rows)
                        st.success(
                            f"导入完成：写入 {result.inserted_rows} 条，"
                            f"一致率 {result.agreement.agreement_rate:.2%}。"
                        )
                        st.caption(f"人工批次 ID: {', '.join(str(x) for x in result.human_batch_ids)}")
                    except Exception as exc:
                        st.error(f"写入失败: {exc}")

                progress_csv = st.session_state[review_key].to_csv(index=False).encode("utf-8-sig")
                action_col2.download_button(
                    "⬇️ 导出当前校验进度 CSV",
                    data=progress_csv,
                    file_name=f"human_review_progress_event{event_id}_{label_type}.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key=f"download_progress_{event_id}_{label_type}",
                )

        st.divider()
        st.subheader("📈 一致率趋势")
        trend_df = _build_human_review_trend(event_id=event_id)
        if trend_df.empty:
            st.info("暂无人工校验趋势数据。")
        else:
            if px is not None:
                fig = px.line(
                    trend_df,
                    x="batch_id",
                    y="agreement_rate",
                    color="label_type",
                    markers=True,
                    hover_data=["created_at", "reviewed_count", "compared_count", "matched_count"],
                    title="人工校验一致率趋势",
                )
                fig.update_yaxes(tickformat=".0%")
                st.plotly_chart(fig, use_container_width=True)
            else:
                pivot = trend_df.pivot_table(
                    index="batch_id",
                    columns="label_type",
                    values="agreement_rate",
                    aggfunc="mean",
                    fill_value=0.0,
                )
                st.line_chart(pivot, use_container_width=True)

            display_df = trend_df.copy()
            display_df["agreement_rate"] = display_df["agreement_rate"].map(lambda x: f"{float(x):.2%}")
            st.dataframe(display_df, use_container_width=True)

            quality_rows = [
                {
                    "scope": "overall",
                    "agreement_rate": float(latest_metrics.get("agreement_rate", 0.0) or 0.0),
                    "reviewed_count": int(latest_metrics.get("reviewed_count", 0) or 0),
                    "compared_count": int(latest_metrics.get("compared_count", 0) or 0),
                    "matched_count": int(latest_metrics.get("matched_count", 0) or 0),
                }
            ]
            for label_type in _REVIEW_LABEL_TYPES:
                stats = metrics_by_label.get(label_type, {}) or {}
                quality_rows.append(
                    {
                        "scope": label_type,
                        "agreement_rate": float(stats.get("agreement_rate", 0.0) or 0.0),
                        "reviewed_count": int(stats.get("reviewed", 0) or 0),
                        "compared_count": int(stats.get("compared", 0) or 0),
                        "matched_count": int(stats.get("matched", 0) or 0),
                    }
                )
            quality_df = pd.DataFrame(quality_rows)
            st.download_button(
                "⬇️ 导出标注质量报告 CSV",
                data=quality_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"label_quality_report_event{event_id}.csv",
                mime="text/csv",
                use_container_width=True,
                key=f"download_quality_report_{event_id}",
            )

        st.divider()
        st.subheader("📥 导入离线人工校验 CSV")
        uploaded_review_csv = st.file_uploader(
            "上传已填写 human_label 的 CSV",
            type=["csv"],
            key=f"upload_human_review_{event_id}",
        )
        if uploaded_review_csv and st.button("导入 CSV 并计算一致率", key=f"import_human_csv_{event_id}"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp_file:
                tmp_file.write(uploaded_review_csv.getvalue())
                tmp_path = tmp_file.name
            try:
                result = import_human_reviews_from_csv(event_id=event_id, csv_path=tmp_path)
                st.success(
                    f"导入完成：写入 {result.inserted_rows} 条，"
                    f"一致率 {result.agreement.agreement_rate:.2%}。"
                )
            except Exception as exc:
                st.error(f"导入失败: {exc}")
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

# --- 页面 6: 平台质量看板 ---
elif page == "📊 平台质量看板":
    st.header("📊 平台质量看板")
    if not st.session_state.current_event_id:
        st.warning("请先选择一个事件。")
    else:
        event_id = int(st.session_state.current_event_id)
        with get_session() as session:
            batch_rows = (
                session.query(CrawlLog.batch_id)
                .filter(CrawlLog.event_id == event_id)
                .order_by(desc(CrawlLog.id))
                .all()
            )

        batch_options: list[str] = []
        seen_batches: set[str] = set()
        for row in batch_rows:
            batch_id = str(row[0] or "").strip()
            if not batch_id or batch_id in seen_batches:
                continue
            seen_batches.add(batch_id)
            batch_options.append(batch_id)

        if not batch_options:
            st.info("暂无采集批次数据，先执行 Engine 2 采集。")
        else:
            selected_batch_id = st.selectbox("选择采集批次", options=batch_options, index=0)
            refresh_col1, refresh_col2 = st.columns([1.2, 2])
            should_persist = refresh_col1.button(
                "刷新并写回指标",
                type="primary",
                key=f"refresh_platform_metrics_{event_id}_{selected_batch_id}",
            )
            if should_persist:
                refresh_col2.caption("将重新计算指标并写入 CrawlLog.metrics_json。")

            metrics_payload = _load_platform_metrics(
                event_id=event_id,
                crawl_batch_id=selected_batch_id,
                persist=should_persist,
            )

            if not metrics_payload:
                st.warning("当前批次没有可计算的平台指标。")
            else:
                df_metrics = pd.DataFrame(list(metrics_payload.values())).sort_values("platform")
                avg_cols = st.columns(4)
                avg_cols[0].metric("平均采集成功率", f"{df_metrics['crawl_success_rate'].mean():.2%}")
                avg_cols[1].metric("平均有效保留率", f"{df_metrics['effective_kept_rate'].mean():.2%}")
                avg_cols[2].metric("平均超时率", f"{df_metrics['timeout_rate'].mean():.2%}")
                avg_cols[3].metric("平均噪声率", f"{df_metrics['noise_rate'].mean():.2%}")

                st.subheader("关键指标对比")
                rate_chart_df = df_metrics[
                    [
                        "platform",
                        "crawl_success_rate",
                        "effective_kept_rate",
                        "comment_availability_rate",
                        "timeout_rate",
                        "noise_rate",
                    ]
                ]
                st.bar_chart(rate_chart_df.set_index("platform"), use_container_width=True)

                st.subheader("文本长度与采集耗时")
                duration_df = df_metrics[["platform", "mean_text_length", "mean_crawl_duration"]]
                st.bar_chart(duration_df.set_index("platform"), use_container_width=True)

                table_df = df_metrics.copy()
                for col in [
                    "crawl_success_rate",
                    "effective_kept_rate",
                    "comment_availability_rate",
                    "timeout_rate",
                    "dedup_rate",
                    "noise_rate",
                ]:
                    table_df[col] = table_df[col].map(lambda x: f"{float(x):.2%}")
                st.dataframe(table_df, use_container_width=True)

                comparability_note = generate_comparability_note(
                    [str(item) for item in df_metrics["platform"].tolist()]
                )
                st.subheader("平台可比性声明")
                st.markdown(comparability_note)

                st.download_button(
                    "⬇️ 导出平台质量指标 CSV",
                    data=df_metrics.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"platform_metrics_event{event_id}_batch{selected_batch_id}.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key=f"download_platform_metrics_{event_id}_{selected_batch_id}",
                )

# --- 页面 7: 数据导出 ---
elif page == "📤 数据导出":
    st.header("📤 数据导出")
    
    if not st.session_state.current_event_id:
        st.warning("请先选择一个事件。")
    else:
        st.subheader("🛠️ 导出配置")
        col_e1, col_e2 = st.columns(2)
        
        with col_e1:
            formats = st.multiselect("选择导出格式", ["CSV", "JSON", "Report"], default=["CSV"])
            include_text = st.checkbox("包含全文 (Content)", value=True)
            
        with col_e2:
            anonymize = st.checkbox("数据匿名化 (脱敏 ID)", value=True)
            include_evidence = st.checkbox("包含审计证据 (JSON 专用)", value=True)

        if st.button("📦 开始打包导出", type="primary", use_container_width=True):
            with st.spinner("正在生成导出文件..."):
                export_dir = "exports"
                os.makedirs(export_dir, exist_ok=True)
                
                results = []
                if "CSV" in formats:
                    res = export_csv(
                        event_id=st.session_state.current_event_id,
                        output_dir=export_dir,
                        include_text=include_text,
                        anonymize=anonymize,
                    )
                    results.append(("📊 数据报表 (CSV)", res.get("data_file") or res.get("file")))
                
                if "JSON" in formats:
                    res = export_json(
                        event_id=st.session_state.current_event_id,
                        output_dir=export_dir,
                        include_evidence=include_evidence,
                    )
                    results.append(("📄 结构化数据 (JSON)", res.get("file")))
                
                if "Report" in formats:
                    res = export_report(event_id=st.session_state.current_event_id, output_dir=export_dir)
                    results.append(("📖 分析报告 (MD)", res.get("file")))
                
                st.success("导出文件已生成！")
                for label, path in results:
                    if path and os.path.exists(path):
                        with open(path, "rb") as f:
                            st.download_button(f"⬇️ 下载 {label}", f, file_name=os.path.basename(path), use_container_width=True)
                    else:
                        st.error(f"文件生成失败: {label}")
