"""Engine 6 — Synthesis Engine 单元测试。"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from sinopulse.engines.synthesis.agents.cross_platform import (
    CrossPlatformAgent,
    CrossPlatformResult,
)
from sinopulse.engines.synthesis.agents.debater import DebaterAgent
from sinopulse.engines.synthesis.agents.forum_host import ForumHostAgent, ForumResult
from sinopulse.engines.synthesis.agents.trend_summarizer import TrendSummarizerAgent
from sinopulse.engines.synthesis.discussion_logger import DiscussionLog, save_discussion_log
from sinopulse.engines.synthesis.engine import synthesize
from sinopulse.llm.client import LLMResponse
from sinopulse.models.analysis_batch import AnalysisBatch
from sinopulse.models.analysis_result import AnalysisResult
from sinopulse.models.database import Base
from sinopulse.models.event import Event
from sinopulse.models.post import Post


def _make_mock_get_session(db_engine):
    @contextmanager
    def mock_get_session():
        with Session(db_engine) as session:
            try:
                yield session
                session.commit()
            except Exception:
                session.rollback()
                raise

    return mock_get_session


def _seed_event_with_platforms(db_engine, platforms: list[str]) -> int:
    with Session(db_engine) as session:
        event = Event(
            name="中美贸易战",
            description="用于综合分析单测",
            status="active",
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
        )
        session.add(event)
        session.flush()

        batch = AnalysisBatch(
            event_id=event.id,
            mode="standard",
            model_name="mock-model",
            prompt_version="v-test",
            llm_seed=42,
            total_analyzed=0,
        )
        session.add(batch)
        session.flush()

        for idx, platform in enumerate(platforms, start=1):
            post = Post(
                event_id=event.id,
                platform=platform,
                original_id=f"{platform}_{idx}",
                content=f"{platform} 平台讨论样本 {idx}",
                clean_content=f"{platform} 平台清洗后文本 {idx}",
                likes=idx * 100,
                source_type="crawled",
                comments_count=0,
                reposts=0,
                views=0,
                is_sample=True,
            )
            session.add(post)
            session.flush()

            session.add(
                AnalysisResult(
                    record_type="post",
                    record_id=post.id,
                    label_type="sentiment",
                    label_value="positive" if idx % 2 else "negative",
                    target=None,
                    confidence=0.9,
                    model_name="mock-model",
                    prompt_version="v-test",
                    batch_id=batch.id,
                    is_inferred=False,
                )
            )
            session.add(
                AnalysisResult(
                    record_type="post",
                    record_id=post.id,
                    label_type="stance",
                    label_value="support" if idx % 2 else "oppose",
                    target="美国对华关税政策",
                    confidence=0.8,
                    model_name="mock-model",
                    prompt_version="v-test",
                    batch_id=batch.id,
                    is_inferred=False,
                )
            )
            session.add(
                AnalysisResult(
                    record_type="post",
                    record_id=post.id,
                    label_type="topic",
                    label_value="economic_impact",
                    target=None,
                    confidence=0.85,
                    model_name="mock-model",
                    prompt_version="v-test",
                    batch_id=batch.id,
                    is_inferred=False,
                )
            )

        batch.total_analyzed = len(platforms)
        session.commit()
        return int(event.id)


def test_synthesize_multi_platform_success() -> None:
    db_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(db_engine)
    event_id = _seed_event_with_platforms(db_engine, ["weibo", "zhihu"])

    mock_agent = MagicMock()
    mock_agent.run.return_value = CrossPlatformResult(
        data={
            "cross_platform_summary": "微博与知乎在立场强度上存在明显差异。",
            "dimensions": [
                {
                    "dimension": "情感分布差异",
                    "findings": "知乎中性占比更高，微博负面表达更集中。",
                    "platform_comparison": {"weibo": "情绪更外显", "zhihu": "更偏理性讨论"},
                    "significance": "high",
                },
                {
                    "dimension": "立场分布差异",
                    "findings": "微博对关税议题更偏反对，知乎分布更分散。",
                    "platform_comparison": {"weibo": "反对占比更高", "zhihu": "中立比例更高"},
                    "significance": "high",
                },
                {
                    "dimension": "议题焦点差异",
                    "findings": "知乎更强调政策逻辑，微博更聚焦即时情绪。",
                    "platform_comparison": {"weibo": "热点驱动", "zhihu": "分析导向"},
                    "significance": "medium",
                },
            ],
            "key_divergences": [
                {
                    "description": "微博与知乎对同一关税政策评价方向不一致。",
                    "platforms_involved": ["weibo", "zhihu"],
                    "possible_explanation": "用户画像和内容分发机制差异导致信息接触面不同。",
                }
            ],
            "limitations": "样本规模有限，平台覆盖仍需扩展。",
        },
        model_name="deepseek-ai/DeepSeek-V3",
        prompt_version="v0.1.0",
        total_tokens=321,
        is_degraded=False,
        duration_ms=120.0,
    )

    with patch(
        "sinopulse.engines.synthesis.engine.get_session",
        _make_mock_get_session(db_engine),
    ), patch(
        "sinopulse.engines.synthesis.engine.LLMClient",
        return_value=MagicMock(),
    ), patch(
        "sinopulse.engines.synthesis.engine.CrossPlatformAgent",
        return_value=mock_agent,
    ):
        report = synthesize(event_id=event_id, run_mode="standard", seed=7)

    assert report.status == "completed"
    assert report.platform_count == 2
    assert set(report.platforms) == {"weibo", "zhihu"}
    assert report.cross_platform is not None
    assert len(report.cross_platform["dimensions"]) >= 3
    assert report.model_name == "deepseek-ai/DeepSeek-V3"
    assert report.total_tokens == 321

    payload = mock_agent.run.call_args.args[0]
    assert set(payload["platform_results"].keys()) == {"weibo", "zhihu"}
    assert set(payload["platform_samples"].keys()) == {"weibo", "zhihu"}


def test_synthesize_single_platform_graceful_degrade() -> None:
    db_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(db_engine)
    event_id = _seed_event_with_platforms(db_engine, ["weibo"])

    with patch(
        "sinopulse.engines.synthesis.engine.get_session",
        _make_mock_get_session(db_engine),
    ), patch("sinopulse.engines.synthesis.engine.CrossPlatformAgent") as mock_agent_cls:
        report = synthesize(event_id=event_id, run_mode="standard")

    assert report.status == "degraded"
    assert report.cross_platform is None
    assert report.trend_summary is not None
    assert report.trend_summary["trend_summary"] == "数据不足以做趋势分析"
    assert "仅检测到 1 个平台" in report.message
    assert report.platform_count == 1
    assert mock_agent_cls.called is False


class _FakeLLM:
    def __init__(self):
        self.calls: list[dict] = []

    def invoke_json(self, **kwargs):
        self.calls.append(kwargs)
        parsed = {
            "cross_platform_summary": "跨平台差异主要体现在表达风格。",
            "dimensions": [
                {
                    "dimension": "表达特征差异",
                    "findings": "微博更情绪化，知乎更解释性。",
                    "platform_comparison": {
                        "weibo": "短句、强情绪词",
                        "zhihu": "长文、论证结构更完整",
                    },
                    "significance": "medium",
                }
            ],
            "key_divergences": [],
            "limitations": "",
        }
        response = LLMResponse(
            content="{}",
            model_name="deepseek-ai/DeepSeek-V3",
            prompt_tokens=100,
            completion_tokens=120,
            total_tokens=220,
            is_degraded=False,
            duration_ms=88.0,
        )
        return parsed, response


def test_cross_platform_agent_enforces_heavy_and_padding() -> None:
    fake_llm = _FakeLLM()
    agent = CrossPlatformAgent(llm_client=fake_llm, run_mode="research")

    result = agent.run(
        {
            "event_context": "事件名称：中美贸易战\n事件描述：测试",
            "platform_results": {
                "weibo": {"sample_size": 30, "sentiment_distribution": {}},
                "zhihu": {"sample_size": 20, "sentiment_distribution": {}},
            },
            "platform_samples": {
                "weibo": [{"id": 1, "content": "样本1", "likes": 10}],
                "zhihu": [{"id": 2, "content": "样本2", "likes": 8}],
            },
            "seed": 11,
        }
    )

    assert fake_llm.calls[0]["model_tier"] == "heavy"
    assert len(result.data["dimensions"]) >= 3
    assert result.data["limitations"] != ""
    assert len(result.data["key_divergences"]) >= 1
    assert result.total_tokens == 220


class _FakeTrendLLM:
    def __init__(self):
        self.calls: list[dict] = []

    def invoke_json(self, **kwargs):
        self.calls.append(kwargs)
        parsed = {
            "trend_summary": "整体讨论热度先升后稳。",
            "time_segments": [
                {
                    "period": "2026-03-01",
                    "volume": 20,
                    "dominant_sentiment": "negative",
                    "dominant_stance": "oppose",
                    "key_observation": "首日负面情绪较高。",
                },
                {
                    "period": "2026-03-02",
                    "volume": 22,
                    "dominant_sentiment": "neutral",
                    "dominant_stance": "neutral",
                    "key_observation": "情绪开始回稳。",
                },
                {
                    "period": "2026-03-03",
                    "volume": 18,
                    "dominant_sentiment": "neutral",
                    "dominant_stance": "support",
                    "key_observation": "讨论趋于理性。",
                },
            ],
            "turning_points": [],
            "evolution_pattern": "持续发酵型",
            "pattern_explanation": "讨论在早期快速升温后进入平稳阶段。",
        }
        response = LLMResponse(
            content="{}",
            model_name="Qwen/Qwen3-14B",
            prompt_tokens=90,
            completion_tokens=110,
            total_tokens=200,
            is_degraded=False,
            duration_ms=77.0,
        )
        return parsed, response


def test_trend_summarizer_agent_model_tier_medium() -> None:
    fake_llm = _FakeTrendLLM()
    agent = TrendSummarizerAgent(llm_client=fake_llm, run_mode="standard")

    result = agent.run(
        {
            "event_context": "事件名称：中美贸易战\n事件描述：测试",
            "time_series": [
                {"period": "2026-03-01", "volume": 20},
                {"period": "2026-03-02", "volume": 22},
                {"period": "2026-03-03", "volume": 18},
            ],
            "period_samples": {
                "2026-03-01": [{"id": 1, "content": "样本", "likes": 1}],
            },
            "seed": 9,
        }
    )

    assert fake_llm.calls[0]["model_tier"] == "medium"
    assert result.model_tier == "medium"
    assert result.data["evolution_pattern"] == "持续发酵型"


def test_trend_summarizer_agent_model_tier_heavy() -> None:
    fake_llm = _FakeTrendLLM()
    agent = TrendSummarizerAgent(llm_client=fake_llm, run_mode="research")

    time_series = []
    for i in range(1, 10):
        time_series.append({"period": f"2026-03-{i:02d}", "volume": 35})

    result = agent.run(
        {
            "event_context": "事件名称：中美贸易战\n事件描述：测试",
            "time_series": time_series,
            "period_samples": {
                "2026-03-01": [{"id": 1, "content": "样本", "likes": 1}],
            },
            "seed": 10,
        }
    )

    assert fake_llm.calls[0]["model_tier"] == "heavy"
    assert result.model_tier == "heavy"


# ── Forum Debate Tests ──────────────────────────────────


class _FakeForumLLM:
    """模拟 LLM 客户端，按调用次序返回 Debater/CrossExam/Host 输出。"""

    def __init__(self):
        self.calls: list[dict] = []
        self._call_count = 0

    def invoke_json(self, **kwargs):
        self.calls.append(kwargs)
        self._call_count += 1
        tier = kwargs.get("model_tier", "")

        if tier == "medium":
            # Round 1: Debater 初步分析
            parsed = {
                "dimension": "测试维度",
                "findings": [
                    {
                        "claim": f"发现 {self._call_count}",
                        "evidence": "数据支撑",
                        "confidence": "high",
                        "needs_verification": False,
                        "potential_counterargument": None,
                    },
                    {
                        "claim": f"发现 {self._call_count}b",
                        "evidence": "样本引用",
                        "confidence": "medium",
                        "needs_verification": True,
                        "potential_counterargument": "可能的反驳",
                    },
                    {
                        "claim": f"发现 {self._call_count}c",
                        "evidence": "额外证据",
                        "confidence": "low",
                        "needs_verification": False,
                        "potential_counterargument": None,
                    },
                ],
                "blind_spots": ["其他维度可能遗漏的要点"],
            }
            model_name = "Qwen/Qwen3-14B"
        elif self._call_count <= 9:
            # Round 2: 交叉质疑 (calls 4-9, heavy)
            parsed = {
                "examined_dimension": "被审阅维度",
                "examinations": [
                    {
                        "target_claim": "某个主张",
                        "examination_type": "logic",
                        "challenge": "推理链存在跳跃",
                        "suggested_revision": "建议增加中间步骤",
                    },
                ],
                "agreements": ["认可的发现"],
                "new_insights": ["受启发的新发现"],
            }
            model_name = "deepseek-ai/DeepSeek-V3"
        else:
            # Round 3: Forum Host 综合裁决 (call 10, heavy)
            parsed = {
                "consensus_findings": [
                    {
                        "finding": "共识发现 1",
                        "supporting_dimensions": ["情感", "立场"],
                        "evidence_strength": "strong",
                    },
                    {
                        "finding": "共识发现 2",
                        "supporting_dimensions": ["议题"],
                        "evidence_strength": "moderate",
                    },
                ],
                "contested_findings": [
                    {
                        "finding": "争议发现",
                        "for_arguments": ["支持论据"],
                        "against_arguments": ["反对论据"],
                        "host_assessment": "主持人判断：支持方证据更充分",
                    },
                ],
                "revised_findings": [
                    {
                        "original_claim": "原始主张",
                        "revision": "修正后主张",
                        "revision_reason": "因为交叉质疑发现逻辑漏洞",
                    },
                ],
                "overall_synthesis": "综合分析结论" * 20,
                "methodology_note": "本结论通过多 Agent 辩论机制生成。",
            }
            model_name = "deepseek-ai/DeepSeek-V3"

        response = LLMResponse(
            content="{}",
            model_name=model_name,
            prompt_tokens=80,
            completion_tokens=100,
            total_tokens=180,
            is_degraded=False,
            duration_ms=50.0,
        )
        return parsed, response


def test_forum_host_full_debate() -> None:
    """Forum Host 3 轮辩论完整执行。"""
    fake_llm = _FakeForumLLM()
    agent = ForumHostAgent(llm_client=fake_llm, run_mode="research")

    result = agent.run(
        {
            "event_context": "事件名称：中美贸易战\n事件描述：测试",
            "analysis_data": {
                "weibo": {"sample_size": 30, "sentiment_distribution": {}},
            },
            "samples": [{"id": 1, "content": "样本", "likes": 10}],
            "seed": 42,
        }
    )

    # Round 1: 3 个 Debater
    assert len(result.round_1_findings) == 3
    for finding in result.round_1_findings:
        assert len(finding["findings"]) >= 3

    # Round 2: 每个 Debater 审阅其他 2 个 = 6 次质疑
    assert len(result.round_2_examinations) == 6

    # Round 3: 综合裁决
    synthesis = result.round_3_synthesis
    assert len(synthesis["consensus_findings"]) >= 2
    assert synthesis["contested_findings"][0]["host_assessment"] != ""
    assert len(synthesis["revised_findings"]) >= 1
    assert len(synthesis["overall_synthesis"]) > 0
    assert len(synthesis["methodology_note"]) > 0

    # 总计 10 次 LLM 调用：3 (R1) + 6 (R2) + 1 (R3)
    assert len(fake_llm.calls) == 10
    assert result.total_tokens == 180 * 10

    # 模型层级验证
    r1_tiers = [c["model_tier"] for c in fake_llm.calls[:3]]
    r2_tiers = [c["model_tier"] for c in fake_llm.calls[3:9]]
    r3_tier = fake_llm.calls[9]["model_tier"]
    assert all(t == "medium" for t in r1_tiers)
    assert all(t == "heavy" for t in r2_tiers)
    assert r3_tier == "heavy"


def test_debater_analysis_normalization() -> None:
    """Debater 输出规范化：confidence 修正、blind_spots 过滤。"""
    fake_llm = _FakeForumLLM()
    debater = DebaterAgent(
        llm_client=fake_llm,
        dimension="情感分析（sentiment）",
        run_mode="standard",
    )

    # 覆盖返回值以测试规范化
    def mock_invoke(**kwargs):
        parsed = {
            "dimension": "情感",
            "findings": [
                {
                    "claim": "测试发现",
                    "evidence": "证据",
                    "confidence": "invalid_value",
                    "needs_verification": True,
                    "potential_counterargument": None,
                },
            ],
            "blind_spots": ["有效盲区", "", "  "],
        }
        return parsed, LLMResponse(
            content="{}", model_name="m", prompt_tokens=10,
            completion_tokens=10, total_tokens=20,
            is_degraded=False, duration_ms=10.0,
        )

    fake_llm.invoke_json = mock_invoke

    result = debater.run_analysis(
        {
            "event_context": "测试",
            "analysis_data": {"key": "val"},
            "samples": [{"id": 1}],
        }
    )

    # invalid confidence → "medium"
    assert result.data["findings"][0]["confidence"] == "medium"
    # 空白 blind_spots 被过滤
    assert result.data["blind_spots"] == ["有效盲区"]


def test_debater_examination_model_tier() -> None:
    """交叉质疑应使用 heavy 模型。"""
    fake_llm = _FakeForumLLM()
    debater = DebaterAgent(
        llm_client=fake_llm, dimension="立场分析（stance）", run_mode="research"
    )

    # 先执行一次分析以便有 findings（触发 medium 调用）
    debater.run_analysis(
        {
            "event_context": "测试",
            "analysis_data": {"data": True},
            "samples": [{"id": 1}],
        }
    )
    assert fake_llm.calls[0]["model_tier"] == "medium"

    # 执行交叉质疑
    debater.run_examination(
        {
            "event_context": "测试",
            "examined_dimension": "情感分析",
            "examined_findings": {"dimension": "情感", "findings": []},
        }
    )
    assert fake_llm.calls[1]["model_tier"] == "heavy"


def test_discussion_log_save(tmp_path) -> None:
    """辩论日志保存到文件。"""
    log = DiscussionLog(
        event_id=42,
        round_1_findings=[{"dimension": "情感", "findings": []}],
        round_2_examinations=[{"examined_dimension": "立场"}],
        round_3_synthesis={"consensus_findings": [{"finding": "共识"}]},
        total_tokens=5000,
        total_duration_seconds=12.5,
    )

    path = save_discussion_log(log, base_dir=tmp_path)

    assert path.exists()
    assert path.name == "discussion_log.json"
    assert path.parent.name == "42"

    import json
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["event_id"] == 42
    assert data["total_tokens"] == 5000
    assert len(data["round_1_findings"]) == 1


def test_forum_host_input_validation() -> None:
    """ForumHostAgent 输入校验。"""
    import pytest

    agent = ForumHostAgent(llm_client=MagicMock(), run_mode="research")

    with pytest.raises(ValueError, match="event_context"):
        agent.run({"analysis_data": {}, "samples": []})

    with pytest.raises(ValueError, match="analysis_data"):
        agent.run({"event_context": "ctx", "samples": []})

    with pytest.raises(ValueError, match="samples"):
        agent.run({"event_context": "ctx", "analysis_data": {"k": "v"}})
