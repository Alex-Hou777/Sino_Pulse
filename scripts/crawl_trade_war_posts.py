"""为“特朗普第二任期中美贸易战/贸易摩擦”事件采集 100-300 条微博数据。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import func, select

from sinopulse.engines.data_acquisition.engine import DataAcquisitionEngine
from sinopulse.models.database import get_session
from sinopulse.models.event import Event, Keyword
from sinopulse.models.post import Post


DEFAULT_EVENT_ID = 2
DEFAULT_TARGET_MIN = 100
DEFAULT_TARGET_MAX = 300
DEFAULT_MAX_COUNT_PER_KEYWORD = 30


def main() -> None:
    args = _parse_args()

    with get_session() as session:
        event = session.get(Event, args.event_id)
        if event is None:
            raise ValueError(f"event_id={args.event_id} 不存在")
        event_name = event.name

        base_keywords = list(
            session.scalars(
                select(Keyword.keyword)
                .where(Keyword.event_id == args.event_id)
                .order_by(Keyword.is_primary.desc(), Keyword.id.asc())
            ).all()
        )

    keyword_plan = _build_keyword_plan(base_keywords)
    if not keyword_plan:
        raise ValueError(f"event_id={args.event_id} 没有可用关键词")

    print(f"开始采集: event_id={args.event_id}, event_name={event_name}")
    print(f"关键词总数: {len(keyword_plan)}")
    print(f"目标新增: {args.target_min}-{args.target_max} 条")
    print(f"每关键词最多抓取: {args.max_count_per_keyword} 条")
    print(f"搜索类型: {args.search_type}, headless={not args.show_browser}")
    print("-" * 72)

    total_added = 0
    attempted = 0
    successful_keywords = 0
    failed_keywords = 0

    for keyword in keyword_plan:
        if total_added >= args.target_max:
            print(f"已达到 target_max={args.target_max}，停止采集。")
            break

        before_count = _count_posts(args.event_id)
        attempted += 1
        print(f"[{attempted}/{len(keyword_plan)}] 采集关键词: {keyword}")

        try:
            result = DataAcquisitionEngine.crawl(
                event_id=args.event_id,
                keywords=[keyword],
                max_count=args.max_count_per_keyword,
                search_type=args.search_type,
                headless=not args.show_browser,
            )
            after_count = _count_posts(args.event_id)
            added = max(0, after_count - before_count)
            total_added += added
            successful_keywords += 1

            print(
                f"  -> fetched={result['total_fetched']}, stored={result['total_stored']}, "
                f"added={added}, total_added={total_added}, errors={result['error_count']}"
            )
            if result["errors"]:
                print(f"  -> 最近错误: {result['errors'][:2]}")

            if total_added >= args.target_min:
                print(f"已达到 target_min={args.target_min}，本轮采集结束。")
                break
        except Exception as exc:
            failed_keywords += 1
            print(f"  -> 采集失败: {type(exc).__name__}: {exc}")

    final_total = _count_posts(args.event_id)
    print("-" * 72)
    print(
        "采集完成: "
        f"event_id={args.event_id}, total_added={total_added}, final_total={final_total}, "
        f"attempted={attempted}, successful_keywords={successful_keywords}, failed_keywords={failed_keywords}"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="按关键词顺序为事件采集约 100-300 条微博数据。"
    )
    parser.add_argument("--event-id", type=int, default=DEFAULT_EVENT_ID)
    parser.add_argument("--target-min", type=int, default=DEFAULT_TARGET_MIN)
    parser.add_argument("--target-max", type=int, default=DEFAULT_TARGET_MAX)
    parser.add_argument(
        "--max-count-per-keyword",
        type=int,
        default=DEFAULT_MAX_COUNT_PER_KEYWORD,
    )
    parser.add_argument(
        "--search-type",
        type=str,
        default="default",
        choices=["default", "real_time", "popular", "video"],
    )
    parser.add_argument(
        "--show-browser",
        action="store_true",
        help="显示浏览器窗口，便于观察登录态或验证码。",
    )
    args = parser.parse_args()

    if args.target_min <= 0 or args.target_max <= 0:
        raise ValueError("target_min 和 target_max 必须大于 0")
    if args.target_min > args.target_max:
        raise ValueError("target_min 不能大于 target_max")
    if args.max_count_per_keyword <= 0:
        raise ValueError("max_count_per_keyword 必须大于 0")

    return args


def _build_keyword_plan(base_keywords: list[str]) -> list[str]:
    """在 Engine 1 产出的关键词基础上，追加保守扩展词。"""

    expanded_keywords = [
        "特朗普第二任期中美贸易战",
        "特朗普第二任期中美贸易摩擦",
        "特朗普任内中美贸易战",
        "特朗普中美关税战",
        "特朗普对华关税",
        "特朗普对中国加征关税",
        "特朗普对华贸易政策",
        "特朗普第二任期关税政策",
        "中美贸易战 特朗普",
        "中美贸易摩擦 特朗普",
        "#特朗普贸易战#",
        "#中美关税战#",
        "#中美贸易摩擦#",
        "美国对华关税政策",
        "美对华加征关税",
    ]

    merged: list[str] = []
    seen: set[str] = set()
    for keyword in base_keywords + expanded_keywords:
        text = str(keyword).strip()
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        merged.append(text)
    return merged


def _count_posts(event_id: int) -> int:
    """统计事件当前已有 Post 数量。"""

    with get_session() as session:
        count = session.scalar(
            select(func.count(Post.id)).where(Post.event_id == event_id)
        )
        return int(count or 0)


if __name__ == "__main__":
    main()
