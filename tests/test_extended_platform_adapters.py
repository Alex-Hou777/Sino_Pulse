"""新增平台适配器测试（P2-D-①）。

覆盖：
1. douyin/xiaohongshu/kuaishou/tieba 的 parse_item
2. 四个平台评论 parse_comment_item
3. DataAcquisitionEngine 平台别名归一化（dy/xhs/ks）
"""

from __future__ import annotations

import pytest

from sinopulse.engines.data_acquisition.collectors.douyin_adapter import DouyinAdapter
from sinopulse.engines.data_acquisition.collectors.kuaishou_adapter import KuaishouAdapter
from sinopulse.engines.data_acquisition.collectors.tieba_adapter import TiebaAdapter
from sinopulse.engines.data_acquisition.collectors.xiaohongshu_adapter import (
    XiaohongshuAdapter,
)
from sinopulse.engines.data_acquisition.engine import (
    SUPPORTED_PLATFORMS,
    _normalize_platforms,
)


@pytest.mark.parametrize(
    ("adapter_cls", "expected_platform"),
    [
        (DouyinAdapter, "douyin"),
        (XiaohongshuAdapter, "xiaohongshu"),
        (KuaishouAdapter, "kuaishou"),
        (TiebaAdapter, "tieba"),
    ],
)
def test_new_adapter_platform_names(adapter_cls, expected_platform: str) -> None:
    adapter = adapter_cls(event_id=1, batch_id="test")
    assert adapter.platform == expected_platform


@pytest.mark.parametrize(
    ("adapter", "item", "expected_id", "content_snippet", "expected_likes", "expected_reposts"),
    [
        (
            DouyinAdapter(event_id=1, batch_id="test"),
            {
                "aweme_id": "dy_001",
                "desc": "抖音短视频文案",
                "create_time": 1710840000,
                "digg_count": "321",
                "comment_count": "45",
                "share_count": "12",
                "play_count": "12345",
                "user_id": "dy_user_1",
                "nickname": "抖音用户",
            },
            "dy_001",
            "抖音短视频文案",
            321,
            12,
        ),
        (
            XiaohongshuAdapter(event_id=1, batch_id="test"),
            {
                "note_id": "xhs_001",
                "title": "小红书笔记标题",
                "desc": "正文内容",
                "create_time": 1710840000,
                "liked_count": "88",
                "comments_count": "12",
                "collected_count": "17",
                "shared_count": "3",
                "view_count": "999",
                "user_id": "xhs_user_1",
                "nickname": "小红书用户",
            },
            "xhs_001",
            "小红书笔记标题",
            88,
            17,
        ),
        (
            KuaishouAdapter(event_id=1, batch_id="test"),
            {
                "photo_id": "ks_001",
                "caption": "快手视频文案",
                "create_time": 1710840000,
                "real_like_count": "66",
                "comment_count": "7",
                "share_count": "2",
                "play_count": "4567",
                "user_id": "ks_user_1",
                "nickname": "快手用户",
            },
            "ks_001",
            "快手视频文案",
            66,
            2,
        ),
        (
            TiebaAdapter(event_id=1, batch_id="test"),
            {
                "tid": "tb_001",
                "title": "贴吧标题",
                "content": "贴吧正文",
                "create_time": 1710840000,
                "up_num": "10",
                "reply_count": "5",
                "read_num": "100",
                "user_id": "tb_user_1",
                "nickname": "贴吧用户",
            },
            "tb_001",
            "贴吧标题",
            10,
            0,
        ),
    ],
)
def test_new_adapter_parse_item(
    adapter,
    item: dict,
    expected_id: str,
    content_snippet: str,
    expected_likes: int,
    expected_reposts: int,
) -> None:
    post_data, author_data = adapter._parse_item(item)
    assert post_data["original_id"] == expected_id
    assert content_snippet in post_data["content"]
    assert int(post_data["likes"]) == expected_likes
    assert int(post_data["reposts"]) == expected_reposts
    assert post_data["platform"] == adapter.platform
    assert author_data["platform"] == adapter.platform
    assert len(author_data["platform_uid_hash"]) == 64


@pytest.mark.parametrize(
    ("adapter", "item", "expected_post_id"),
    [
        (
            DouyinAdapter(event_id=1, batch_id="test"),
            {
                "comment_id": "dy_c_1",
                "aweme_id": "dy_001",
                "content": "抖音评论",
                "create_time": 1710840001,
                "digg_count": "9",
                "user_id": "dy_c_user_1",
                "nickname": "抖音评用户",
            },
            "dy_001",
        ),
        (
            XiaohongshuAdapter(event_id=1, batch_id="test"),
            {
                "comment_id": "xhs_c_1",
                "note_id": "xhs_001",
                "content": "小红书评论",
                "create_time": 1710840001,
                "liked_count": "6",
                "user_id": "xhs_c_user_1",
                "nickname": "小红书评用户",
            },
            "xhs_001",
        ),
        (
            KuaishouAdapter(event_id=1, batch_id="test"),
            {
                "comment_id": "ks_c_1",
                "photo_id": "ks_001",
                "content": "快手评论",
                "create_time": 1710840001,
                "digg_count": "4",
                "user_id": "ks_c_user_1",
                "nickname": "快手评用户",
            },
            "ks_001",
        ),
        (
            TiebaAdapter(event_id=1, batch_id="test"),
            {
                "comment_id": "tb_c_1",
                "tid": "tb_001",
                "content": "贴吧回复",
                "create_time": 1710840001,
                "up_num": "3",
                "user_id": "tb_c_user_1",
                "nickname": "贴吧评用户",
            },
            "tb_001",
        ),
    ],
)
def test_new_adapter_parse_comment_item(adapter, item: dict, expected_post_id: str) -> None:
    comment_data, author_data, post_original_id = adapter._parse_comment_item(item)
    assert post_original_id == expected_post_id
    assert comment_data["platform"] == adapter.platform
    assert author_data["platform"] == adapter.platform
    assert len(author_data["platform_uid_hash"]) == 64


def test_normalize_platforms_supports_aliases() -> None:
    normalized = _normalize_platforms(["dy", "xhs", "ks", "tieba", "weibo"])
    assert normalized == ["douyin", "xiaohongshu", "kuaishou", "tieba", "weibo"]


def test_supported_platforms_contains_new_ones() -> None:
    assert "douyin" in SUPPORTED_PLATFORMS
    assert "xiaohongshu" in SUPPORTED_PLATFORMS
    assert "kuaishou" in SUPPORTED_PLATFORMS
    assert "tieba" in SUPPORTED_PLATFORMS
