"""Engine 3 噪音过滤模块。"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import re
from typing import TYPE_CHECKING

from sinopulse.utils.logger import logger

if TYPE_CHECKING:
    from sinopulse.models.post import Post


@dataclass(slots=True)
class FilterConfig:
    """噪音过滤配置。"""

    min_length: int = 10
    max_repeat_ratio: float = 0.5
    ad_keywords: list[str] = field(
        default_factory=lambda: [
            "点击链接",
            "私信我",
            "加微信",
            "扫码",
            "优惠券",
            "领取福利",
            "转发抽奖",
            "关注抽奖",
            "福利群",
            "代购",
            "刷单",
        ]
    )


@dataclass(slots=True)
class FilterResult:
    """噪音过滤结果。"""

    total_input: int
    total_noise: int
    noise_breakdown: dict[str, int]


_SHORT_VIDEO_MIN_LENGTH_BY_PLATFORM: dict[str, int] = {
    "douyin": 5,
    "kuaishou": 5,
}

_TIEBA_WATERMARK_RE = re.compile(
    r"^(顶+|d{1,8}|mark|马克|沙发|占楼|路过|前排|打卡)$",
    flags=re.IGNORECASE,
)
_SUBSTANTIVE_CHAR_RE = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]")


# 平台特定噪音规则
PLATFORM_NOISE_RULES: dict[str, list[dict]] = {
    "tieba": [
        {
            "name": "tieba_flood_text",
            "reason": "tieba_flood",
            "check": lambda text, platform: (
                platform == "tieba"
                and _is_tieba_flood_text(text)
            ),
        },
    ],
    "xiaohongshu": [
        {
            "name": "xhs_pure_image_note",
            "reason": "xhs_pure_image_note",
            "check": lambda text, platform: (
                platform == "xiaohongshu"
                and _is_xhs_pure_image_note(text)
            ),
        },
    ],
    "bilibili": [
        {
            "name": "empty_video_desc",
            "reason": "bilibili_empty_desc",
            "check": lambda text, platform: platform == "bilibili" and len(text) < 10,
        },
    ],
    "zhihu": [
        {
            "name": "zhihu_ad",
            "reason": "zhihu_ad_template",
            "check": lambda text, platform: (
                platform == "zhihu" and "查看详情" in text and "推荐" in text
            ),
        },
    ],
}


def filter_noise(posts: list[Post], config: FilterConfig | None = None) -> FilterResult:
    """按规则顺序过滤噪音，命中即停止后续规则。"""

    cfg = config or FilterConfig()
    breakdown: dict[str, int] = defaultdict(int)

    for post in posts:
        post.is_noise = False
        post.noise_reason = None

        text = (post.clean_content or post.content or "").strip()
        effective_text = "".join(text.split())
        platform = getattr(post, "platform", "weibo") or "weibo"

        # 平台特定规则（高优先级）先执行，避免被通用长度规则覆盖。
        platform_rules = PLATFORM_NOISE_RULES.get(platform, [])
        platform_hit = False
        for rule in platform_rules:
            if rule["check"](text, platform):
                post.is_noise = True
                post.noise_reason = rule["reason"]
                breakdown[rule["reason"]] = breakdown.get(rule["reason"], 0) + 1
                platform_hit = True
                break
        if platform_hit:
            continue

        min_length = _SHORT_VIDEO_MIN_LENGTH_BY_PLATFORM.get(platform, cfg.min_length)
        if len(effective_text) < min_length:
            post.is_noise = True
            post.noise_reason = "too_short"
            breakdown["too_short"] += 1
            continue

        repeat_ratio = _repeat_ratio(effective_text)
        if repeat_ratio > cfg.max_repeat_ratio:
            post.is_noise = True
            post.noise_reason = "high_repeat"
            breakdown["high_repeat"] += 1
            continue

        if any(keyword and keyword in text for keyword in cfg.ad_keywords):
            post.is_noise = True
            post.noise_reason = "ad_keyword"
            breakdown["ad_keyword"] += 1
            continue

    total_noise = sum(breakdown.values())
    logger.info(
        "filter_noise completed: total_input={}, too_short={}, high_repeat={}, ad_keyword={}",
        len(posts),
        breakdown.get("too_short", 0),
        breakdown.get("high_repeat", 0),
        breakdown.get("ad_keyword", 0),
    )

    return FilterResult(
        total_input=len(posts),
        total_noise=total_noise,
        noise_breakdown=dict(breakdown),
    )


def _repeat_ratio(text: str) -> float:
    """重复字符比例 = 最高频字符出现次数 / 总字符数。"""

    if not text:
        return 0.0
    freq = Counter(text)
    return max(freq.values()) / len(text)


def _is_tieba_flood_text(text: str) -> bool:
    """贴吧灌水短语检测。"""
    normalized = "".join(str(text or "").strip().lower().split())
    if not normalized:
        return True
    return _TIEBA_WATERMARK_RE.fullmatch(normalized) is not None


def _is_xhs_pure_image_note(text: str) -> bool:
    """小红书纯图笔记检测：文本为空或仅 emoji/符号。"""
    normalized = "".join(str(text or "").strip().split())
    if not normalized:
        return True
    return _SUBSTANTIVE_CHAR_RE.search(normalized) is None
