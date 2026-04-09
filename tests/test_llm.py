"""sinopulse/llm 模块最小测试集。

覆盖：
- parse_json_response 的常见场景（正常 JSON、围栏、不完整、list 包装）
- expected_count / result_validator 校验逻辑
- fallback 降级元数据
"""

from unittest.mock import MagicMock, patch

import pytest

from sinopulse.llm.client import JSONParseError, LLMClient, LLMResponse
from sinopulse.llm.models import get_model_config


@pytest.fixture
def client():
    """创建带 mock OpenAI 的 LLMClient（不实际连接 API）。"""
    with patch("sinopulse.llm.client.OpenAI"):
        yield LLMClient(engine_name="test", agent_name="test_agent")


# ======================================================================
# parse_json_response 单测
# ======================================================================

class TestParseJsonResponse:
    def test_normal_dict(self, client):
        raw = '{"results": [{"id": 1, "label": "positive"}]}'
        result = client.parse_json_response(raw)
        assert result == {"results": [{"id": 1, "label": "positive"}]}

    def test_list_auto_wrapped(self, client):
        """list 自动包装为 {"results": [...]}"""
        raw = '[{"id": 1}, {"id": 2}]'
        result = client.parse_json_response(raw)
        assert result == {"results": [{"id": 1}, {"id": 2}]}

    def test_markdown_fence(self, client):
        """markdown 代码围栏中的 JSON"""
        raw = '分析结果如下：\n```json\n{"sentiment": "positive"}\n```\n以上。'
        result = client.parse_json_response(raw)
        assert result == {"sentiment": "positive"}

    def test_prefix_text(self, client):
        """LLM 在 JSON 前添加解释文字"""
        raw = '以下是分析结果：\n{"results": [{"id": 1}]}'
        result = client.parse_json_response(raw)
        assert result == {"results": [{"id": 1}]}

    def test_incomplete_json_fixed(self, client):
        """缺少闭合括号的 JSON"""
        raw = '{"results": [{"id": 1}, {"id": 2}]'
        result = client.parse_json_response(raw)
        assert "results" in result
        assert len(result["results"]) == 2

    def test_trailing_comma(self, client):
        """尾部多余逗号"""
        raw = '{"results": [{"id": 1}, {"id": 2},]}'
        result = client.parse_json_response(raw)
        assert len(result["results"]) == 2

    def test_empty_raises(self, client):
        with pytest.raises(JSONParseError):
            client.parse_json_response("")

    def test_pure_garbage_raises(self, client):
        with pytest.raises(JSONParseError):
            client.parse_json_response("这不是 JSON 数据")


# ======================================================================
# expected_count / result_validator 单测
# ======================================================================

class TestInvokeJsonValidation:

    def test_count_match_no_retry(self, client):
        """expected_count 匹配 → 不重试"""
        mock_resp = LLMResponse(
            content='[{"id": 1}, {"id": 2}]',
            model_name="test", prompt_tokens=10,
            completion_tokens=20, total_tokens=30,
        )
        with patch.object(client, "invoke", return_value=mock_resp) as mock_invoke:
            parsed, _ = client.invoke_json(
                "light", "sys", "user", expected_count=2,
            )
            assert len(parsed["results"]) == 2
            assert mock_invoke.call_count == 1

    def test_count_mismatch_triggers_retry(self, client):
        """expected_count 不匹配 → 重试 1 次"""
        first = LLMResponse(
            content='[{"id": 1}]',
            model_name="test", prompt_tokens=10,
            completion_tokens=20, total_tokens=30,
        )
        second = LLMResponse(
            content='[{"id": 1}, {"id": 2}]',
            model_name="test", prompt_tokens=10,
            completion_tokens=20, total_tokens=30,
        )
        with patch.object(client, "invoke", side_effect=[first, second]) as mock_invoke:
            parsed, _ = client.invoke_json(
                "light", "sys", "user", expected_count=2,
            )
            assert len(parsed["results"]) == 2
            assert mock_invoke.call_count == 2

    def test_result_validator_triggers_retry(self, client):
        """自定义 validator 失败 → 重试"""
        bad = LLMResponse(
            content='{"results": [{"label": "invalid"}]}',
            model_name="test", prompt_tokens=10,
            completion_tokens=20, total_tokens=30,
        )
        good = LLMResponse(
            content='{"results": [{"label": "positive"}]}',
            model_name="test", prompt_tokens=10,
            completion_tokens=20, total_tokens=30,
        )
        valid_labels = {"positive", "negative", "neutral"}
        validator = lambda d: all(
            r["label"] in valid_labels for r in d.get("results", [])
        )
        with patch.object(client, "invoke", side_effect=[bad, good]):
            parsed, _ = client.invoke_json(
                "light", "sys", "user", result_validator=validator,
            )
            assert parsed["results"][0]["label"] == "positive"


# ======================================================================
# fallback 降级元数据单测
# ======================================================================

class TestFallbackMetadata:

    def test_no_degradation(self, client):
        """正常调用 → is_degraded=False"""
        mock_raw = MagicMock()
        mock_raw.choices = [MagicMock()]
        mock_raw.choices[0].message.content = "hello"
        mock_raw.usage.prompt_tokens = 10
        mock_raw.usage.completion_tokens = 5
        mock_raw.usage.total_tokens = 15

        with patch.object(client, "_call_with_retry", return_value=(mock_raw, 100.0)), \
             patch("sinopulse.llm.client.record_usage"):
            resp = client.invoke("light", "sys", "user")
            assert resp.is_degraded is False
            assert resp.original_tier == "light"
            assert resp.resolved_model == get_model_config("light").model_name

    def test_timeout_triggers_fallback(self, client):
        """heavy 超时 → 降级到 medium，元数据正确"""
        from openai import APITimeoutError

        heavy_config = get_model_config("heavy")
        medium_config = get_model_config("medium")

        mock_raw = MagicMock()
        mock_raw.choices = [MagicMock()]
        mock_raw.choices[0].message.content = "fallback result"
        mock_raw.usage.prompt_tokens = 10
        mock_raw.usage.completion_tokens = 5
        mock_raw.usage.total_tokens = 15

        call_count = 0

        def side_effect(config, *args):
            nonlocal call_count
            call_count += 1
            if config.model_name == heavy_config.model_name:
                raise APITimeoutError(request=MagicMock())
            return (mock_raw, 200.0)

        with patch.object(client, "_call_with_retry", side_effect=side_effect), \
             patch("sinopulse.llm.client.record_usage"):
            resp = client.invoke("heavy", "sys", "user")
            assert resp.is_degraded is True
            assert resp.original_tier == "heavy"
            assert resp.resolved_model == medium_config.model_name
            assert call_count == 2

    def test_light_no_fallback_raises(self, client):
        """light 无 fallback → 异常直接透传"""
        from openai import APITimeoutError

        with patch.object(
            client, "_call_with_retry",
            side_effect=APITimeoutError(request=MagicMock()),
        ):
            with pytest.raises(APITimeoutError):
                client.invoke("light", "sys", "user")


def test_get_model_config_with_override_keeps_policy() -> None:
    """模型名覆盖应只替换 model_name，不改变超时/重试/fallback 策略。"""
    base = get_model_config("heavy")
    override = get_model_config("heavy", "Pro/zai-org/GLM-5")

    assert override.model_name == "Pro/zai-org/GLM-5"
    assert override.timeout == base.timeout
    assert override.max_retries == base.max_retries
    assert override.fallback_tier == base.fallback_tier
