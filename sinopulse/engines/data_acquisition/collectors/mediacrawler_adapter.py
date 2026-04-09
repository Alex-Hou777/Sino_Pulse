"""MediaCrawler 子进程适配器。

通过 subprocess.Popen 调用 MediaCrawler CLI 采集社交平台主贴，
解析 JSONL 输出，脱敏后写入 Post/Author/CrawlLog 表。

进程隔离原则：不 import MediaCrawler 内部任何代码。
设计约束：单关键词单次 crawl，Engine 层循环多个关键词。
支持平台：weibo（默认）/ bilibili / zhihu / douyin / xiaohongshu / kuaishou / tieba，
子类覆盖解析方法即可扩展。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from sinopulse.utils.logger import logger
from sqlalchemy.exc import IntegrityError

from sinopulse.config import settings
from sinopulse.models.author import Author
from sinopulse.models.crawl_log import CrawlLog
from sinopulse.models.comment import Comment
from sinopulse.models.database import get_session
from sinopulse.models.post import Post


class CrawlError(Exception):
    """采集过程不可恢复的错误。"""

    def __init__(self, message: str, returncode: int | None = None):
        self.returncode = returncode
        super().__init__(message)


@dataclass
class CrawlResult:
    """单次采集任务（单关键词）的结果统计。"""

    batch_id: str
    event_id: int
    platform: str
    keyword: str
    total_fetched: int = 0
    total_stored: int = 0
    total_skipped: int = 0
    total_authors: int = 0
    error_count: int = 0
    errors: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    output_dir: str = ""



# MediaCrawler CLI 平台标识映射
_PLATFORM_CLI_FLAGS: dict[str, str] = {
    "weibo": "wb",
    "bilibili": "bili",
    "zhihu": "zhihu",
    "douyin": "dy",
    "xiaohongshu": "xhs",
    "kuaishou": "ks",
    "tieba": "tieba",
}


class MediaCrawlerAdapter:
    """MediaCrawler 子进程适配器。

    职责边界：
    - 本类只负责：启动子进程 → 等待完成 → 读取输出 → 脱敏入库
    - 不负责：事件创建/词条扩展（Engine 1）、清洗聚类（Engine 3）
    - 不负责：PipelineRun 状态管理（编排层职责）
    - 不 import MediaCrawler 的任何代码（进程隔离）

    子类扩展：覆盖 ``_parse_item`` 和 ``platform`` 即可支持新平台。
    """

    DEFAULT_TIMEOUT = 1800  # 默认子进程超时时间（秒），30 分钟
    platform: str = "weibo"  # 子类覆盖

    def __init__(self, event_id: int, batch_id: str | None = None):
        self.event_id = event_id
        self.batch_id = batch_id or self._generate_batch_id()
        self._start_time: datetime | None = None

    def _generate_batch_id(self) -> str:
        """生成采集批次 ID，格式：evt{event_id}_{YYYYMMDD_HHMMSS}。"""
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        return f"evt{self.event_id}_{ts}"

    # ── 对外接口 ──────────────────────────────────

    def preflight_check(self) -> dict:
        """运行前置检查，返回检查结果。

        检查项：
        1. MediaCrawler 目录是否存在
        2. main.py 入口文件是否存在
        3. browser_data/ 目录是否存在（Cookie 存储位置）
        4. MediaCrawler `.venv` 与 Playwright CLI 是否存在
        5. Playwright 浏览器驱动是否已安装

        Returns:
            {"ready": bool, "issues": list[str]}
        """
        issues: list[str] = []
        mc_path = Path(settings.mediacrawler_path).resolve()

        if not mc_path.is_dir():
            issues.append(f"MediaCrawler 目录不存在：{mc_path}")
            return {"ready": False, "issues": issues}

        if not (mc_path / "main.py").is_file():
            issues.append(f"MediaCrawler 入口文件不存在：{mc_path / 'main.py'}")

        if not (mc_path / "browser_data").is_dir():
            issues.append(
                f"Cookie 目录不存在：{mc_path / 'browser_data'}，"
                "请先运行交互式登录获取 Cookie"
            )
        venv_python = mc_path / ".venv" / "bin" / "python"
        if not venv_python.is_file():
            issues.append(
                f"MediaCrawler 虚拟环境未创建：{venv_python}，"
                "请运行 python3 -m venv .venv && pip install -r requirements.txt"
            )
            return {"ready": False, "issues": issues}

        playwright_cli = self._resolve_playwright_cli(mc_path)
        if playwright_cli is None:
            issues.append(
                "MediaCrawler 的 Playwright CLI 不存在，"
                "请在 external/MediaCrawler/.venv 中安装 playwright"
            )

        if not self._has_playwright_browser_installation(mc_path):
            issues.append(
                "Playwright 浏览器驱动未安装：未找到 INSTALLATION_COMPLETE 标记，"
                "请运行 external/MediaCrawler/.venv/bin/python -m playwright install chromium"
            )

        return {"ready": len(issues) == 0, "issues": issues}

    @staticmethod
    def _resolve_playwright_cli(mc_path: Path) -> Path | None:
        """定位 MediaCrawler `.venv` 内的 Playwright CLI。"""
        candidates = [
            mc_path / ".venv" / "bin" / "playwright",
            mc_path / ".venv" / "Scripts" / "playwright.exe",
            mc_path / ".venv" / "Scripts" / "playwright.cmd",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    @classmethod
    def _has_playwright_browser_installation(cls, mc_path: Path) -> bool:
        """检查 Playwright 浏览器是否已安装。"""
        for cache_dir in cls._playwright_browser_cache_dirs(mc_path):
            if not cache_dir.is_dir():
                continue
            try:
                for child in cache_dir.iterdir():
                    if child.is_dir() and (child / "INSTALLATION_COMPLETE").is_file():
                        return True
            except OSError:
                continue
        return False

    @staticmethod
    def _playwright_browser_cache_dirs(mc_path: Path) -> list[Path]:
        """返回可能的 Playwright 浏览器缓存目录。"""
        env_value = str(os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "")).strip()
        candidates: list[Path] = []

        if env_value and env_value != "0":
            candidates.append(Path(env_value).expanduser())
            return candidates

        if env_value == "0":
            candidates.extend(
                mc_path.glob(
                    ".venv/lib/python*/site-packages/playwright/driver/package/.local-browsers"
                )
            )
            candidates.extend(
                mc_path.glob(
                    ".venv/Lib/site-packages/playwright/driver/package/.local-browsers"
                )
            )

        candidates.extend(
            [
                Path.home() / "Library" / "Caches" / "ms-playwright",
                Path.home() / ".cache" / "ms-playwright",
                Path.home() / "AppData" / "Local" / "ms-playwright",
            ]
        )
        return candidates

    def crawl(
        self,
        keyword: str,
        max_count: int = 100,
        search_type: str = "real_time",
        headless: bool = True,
    ) -> CrawlResult:
        """执行一次微博采集任务（单关键词）。

        流程：
        1. preflight_check → 不通过则抛出 RuntimeError
        2. 准备输出目录
        3. _build_command → 组装 subprocess 命令
        4. _start_process → 启动子进程
        5. _monitor_process → 阻塞等待完成
        6. _ingest_results → 读取 JSONL，脱敏，写入 Post/Author
        7. _write_crawl_log → 记录 CrawlLog

        部分成功优于全部失败：子进程即使中途崩溃，
        已写入 JSONL 的数据仍然尝试入库。

        Args:
            keyword: 单个搜索词条
            max_count: 最大采集条数
            search_type: 搜索类型（real_time / default / popular）
            headless: 是否无头模式运行浏览器

        Returns:
            CrawlResult 统计结果

        Raises:
            RuntimeError: preflight_check 失败
            CrawlError: 子进程失败且无任何数据可入库
        """
        # 1. 前置检查
        check = self.preflight_check()
        if not check["ready"]:
            raise RuntimeError(
                f"MediaCrawler 前置检查失败：{'; '.join(check['issues'])}"
            )

        self._start_time = datetime.now(timezone.utc)

        # 2. 准备输出目录（每个关键词独立子目录，避免 JSONL 累积重复读取）
        safe_keyword = re.sub(r"[^\w]", "_", keyword)[:50]
        output_dir = (Path(settings.mc_output_dir) / self.batch_id / safe_keyword).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        # 3. 组装命令
        cmd = self._build_command(
            keyword=keyword,
            max_count=max_count,
            search_type=search_type,
            headless=headless,
            output_dir=str(output_dir),
        )
        logger.info(
            f"启动 MediaCrawler 采集：keyword={keyword}, batch_id={self.batch_id}"
        )

        # 4. 启动子进程
        process = self._start_process(cmd)

        # 5. 监控子进程（部分成功优于全部失败）
        subprocess_error = None
        try:
            returncode = self._monitor_process(
                process, timeout=self.DEFAULT_TIMEOUT
            )
            if returncode != 0:
                subprocess_error = f"MediaCrawler 子进程退出码 {returncode}"
                logger.warning(subprocess_error)
        except CrawlError as e:
            subprocess_error = str(e)
            logger.warning(f"MediaCrawler 采集异常：{e}")

        # 6. 无论子进程是否成功，尝试入库已落盘的 JSONL
        try:
            fetched, stored, skipped, authors, ingest_errors = (
                self._ingest_results(output_dir)
            )
        except Exception as e:
            fetched = stored = skipped = authors = 0
            ingest_errors = [f"数据入库异常：{e}"]
            logger.error(f"数据入库失败：{e}")

        duration = (
            datetime.now(timezone.utc) - self._start_time
        ).total_seconds()

        errors = ingest_errors.copy()
        if subprocess_error:
            errors.insert(0, subprocess_error)

        result = CrawlResult(
            batch_id=self.batch_id,
            event_id=self.event_id,
            platform=self.platform,
            keyword=keyword,
            total_fetched=fetched,
            total_stored=stored,
            total_skipped=skipped,
            total_authors=authors,
            error_count=len(errors),
            errors=errors,
            duration_seconds=duration,
            output_dir=str(output_dir),
        )

        # 7. 写入 CrawlLog
        self._write_crawl_log(result)

        logger.info(
            f"采集完成：keyword={keyword}, "
            f"fetched={fetched}, stored={stored}, "
            f"skipped={skipped}, errors={len(errors)}"
        )

        # 如果子进程失败且无任何数据可入库，抛出异常
        if subprocess_error and stored == 0 and fetched == 0:
            raise CrawlError(subprocess_error)

        return result

    def crawl_comments(
        self,
        post_ids: list[str],
        max_per_post: int = 50,
        headless: bool = True,
    ) -> CrawlResult:
        """采集指定帖子的评论并写入 Comment 表。

        Args:
            post_ids: 平台帖子原始 ID 列表（Post.original_id）。
            max_per_post: 每个帖子最大评论采集条数。
            headless: 是否无头模式运行浏览器。
        """
        normalized_post_ids = _normalize_post_ids(post_ids)
        if not normalized_post_ids:
            raise ValueError("post_ids 不能为空")

        check = self.preflight_check()
        if not check["ready"]:
            raise RuntimeError(
                f"MediaCrawler 前置检查失败：{'; '.join(check['issues'])}"
            )

        self._start_time = datetime.now(timezone.utc)
        base_output_dir = (
            Path(settings.mc_output_dir) / self.batch_id / "comments"
        ).resolve()
        base_output_dir.mkdir(parents=True, exist_ok=True)

        subprocess_errors: list[str] = []

        # 对每个帖子单独触发评论采集，失败不影响其他帖子
        for post_oid in normalized_post_ids:
            post_output_dir = base_output_dir / re.sub(r"[^\w]", "_", post_oid)[:80]
            post_output_dir.mkdir(parents=True, exist_ok=True)

            cmd = self._build_comment_command(
                post_id=post_oid,
                max_per_post=max_per_post,
                headless=headless,
                output_dir=str(post_output_dir),
            )
            logger.info(
                "启动评论采集: event_id={}, post_oid={}, batch_id={}",
                self.event_id,
                post_oid,
                self.batch_id,
            )

            process = self._start_process(cmd)
            try:
                returncode = self._monitor_process(process, timeout=self.DEFAULT_TIMEOUT)
                if returncode != 0:
                    msg = f"post_id={post_oid} 子进程退出码 {returncode}"
                    subprocess_errors.append(msg)
                    logger.warning(msg)
            except CrawlError as exc:
                msg = f"post_id={post_oid} 评论采集异常: {exc}"
                subprocess_errors.append(msg)
                logger.warning(msg)

        # 映射 original_id -> post.id
        with get_session() as session:
            posts = (
                session.query(Post)
                .filter(
                    Post.event_id == self.event_id,
                    Post.original_id.in_(normalized_post_ids),
                )
                .all()
            )
            post_id_map = {str(p.original_id): p.id for p in posts}

        fetched = stored = skipped = authors = 0
        ingest_errors: list[str] = []
        try:
            fetched, stored, skipped, authors, ingest_errors = self._ingest_comment_results(
                output_dir=base_output_dir,
                post_id_map=post_id_map,
            )
        except Exception as exc:
            ingest_errors = [f"评论数据入库异常：{exc}"]
            logger.error("评论数据入库失败: {}", exc)

        duration = (datetime.now(timezone.utc) - self._start_time).total_seconds()
        errors = subprocess_errors + ingest_errors

        result = CrawlResult(
            batch_id=self.batch_id,
            event_id=self.event_id,
            platform=self.platform,
            keyword="comments",
            total_fetched=fetched,
            total_stored=stored,
            total_skipped=skipped,
            total_authors=authors,
            error_count=len(errors),
            errors=errors,
            duration_seconds=duration,
            output_dir=str(base_output_dir),
        )

        self._write_crawl_log(result)

        logger.info(
            "评论采集完成: posts={}, fetched={}, stored={}, skipped={}, errors={}",
            len(normalized_post_ids),
            fetched,
            stored,
            skipped,
            len(errors),
        )

        if errors and fetched == 0 and stored == 0:
            raise CrawlError("评论采集失败且无任何可入库数据")

        return result

    # ── 内部方法 ──────────────────────────────────

    def _build_command(
        self,
        keyword: str,
        max_count: int,
        search_type: str,
        headless: bool,
        output_dir: str,
    ) -> list[str]:
        """组装 MediaCrawler CLI 命令。"""
        mc_path = Path(settings.mediacrawler_path).resolve()
        cli_flag = _PLATFORM_CLI_FLAGS.get(self.platform, self.platform)
        return [
            str(mc_path / ".venv" / "bin" / "python"),
            str(mc_path / "main.py"),
            "--platform", cli_flag,
            "--type", "search",
            "--keywords", keyword,
            "--crawler_max_notes_count", str(max_count),
            "--save_data_option", "jsonl",
            "--save_data_path", output_dir,
            "--headless", str(headless).lower(),
            "--lt", "cookie",
            "--get_comment", "false",
            "--max_concurrency_num", "1",
            "--enable_cdp_mode", "true",
        ]

    def _build_comment_command(
        self,
        post_id: str,
        max_per_post: int,
        headless: bool,
        output_dir: str,
    ) -> list[str]:
        """组装 MediaCrawler 评论采集命令。"""
        mc_path = Path(settings.mediacrawler_path).resolve()
        cli_flag = _PLATFORM_CLI_FLAGS.get(self.platform, self.platform)
        return [
            str(mc_path / ".venv" / "bin" / "python"),
            str(mc_path / "main.py"),
            "--platform", cli_flag,
            "--type", "detail",
            "--post_id", str(post_id),
            "--crawler_max_comments_count", str(max_per_post),
            "--save_data_option", "jsonl",
            "--save_data_path", output_dir,
            "--headless", str(headless).lower(),
            "--lt", "cookie",
            "--get_comment", "true",
            "--max_concurrency_num", "1",
            "--enable_cdp_mode", "true",
        ]

    def _start_process(self, cmd: list[str]) -> subprocess.Popen:
        """启动 MediaCrawler 子进程。

        关键决策：
        - cwd 设为 MediaCrawler 目录，确保其内部相对路径 import 正常
        - sys.executable 确保使用同一 Python 环境
        - PYTHONPATH 设为 MediaCrawler 目录，辅助模块导入
        """
        mc_path = Path(settings.mediacrawler_path).resolve()
        clean_env = {
            key: value
            for key, value in os.environ.items()
            if key not in ("PYTHONPATH", "PYTHONHOME")
        }
        clean_env["PYTHONPATH"] = str(mc_path)

        return subprocess.Popen(
            cmd,
            cwd=str(mc_path),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=clean_env,
        )

    def _monitor_process(
        self, process: subprocess.Popen, timeout: int = 600
    ) -> int:
        """监控子进程，阻塞等待完成。

        Args:
            process: 子进程对象
            timeout: 超时秒数，默认 600 秒（10 分钟）

        Returns:
            子进程退出码

        Raises:
            CrawlError: 子进程超时
        """
        try:
            stdout, stderr = process.communicate(timeout=timeout)
            if stdout:
                logger.debug(f"MediaCrawler stdout:\n{stdout[:2000]}")
            if stderr:
                logger.debug(f"MediaCrawler stderr:\n{stderr[:2000]}")
            return process.returncode
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise CrawlError(
                f"MediaCrawler 子进程超时（{timeout}秒），已强制终止",
                returncode=-1,
            )

    def _ingest_results(
        self, output_dir: Path
    ) -> tuple[int, int, int, int, list[str]]:
        """读取 JSONL 输出 → 脱敏 → 写入 Post/Author。

        使用 savepoint (session.begin_nested()) 处理 Post 重复，
        避免 IntegrityError 回滚已成功写入的记录。

        Returns:
            (total_fetched, total_stored, total_skipped, total_authors, errors)
        """
        total_fetched = 0
        total_stored = 0
        total_skipped = 0
        total_authors = 0
        errors: list[str] = []

        # 优先只读取当前平台子目录的 JSONL，避免跨平台重复读取
        cli_flag = _PLATFORM_CLI_FLAGS.get(self.platform, self.platform)
        all_jsonl = list(output_dir.rglob("*.jsonl"))
        platform_jsonl = [
            f for f in all_jsonl
            if self.platform in f.parts or cli_flag in f.parts
        ]
        jsonl_files = platform_jsonl if platform_jsonl else all_jsonl
        if not jsonl_files:
            logger.warning(f"未找到 JSONL 输出文件：{output_dir}")
            return total_fetched, total_stored, total_skipped, total_authors, errors

        with get_session() as session:
            for jsonl_file in jsonl_files:
                logger.info(f"处理 JSONL 文件：{jsonl_file}")
                lines = jsonl_file.read_text(encoding="utf-8").splitlines()

                for line_num, line in enumerate(lines, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    total_fetched += 1

                    # 解析 JSON
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError as e:
                        errors.append(
                            f"{jsonl_file.name}:{line_num} JSON 解析失败：{e}"
                        )
                        continue

                    # 字段映射（子类通过覆盖 _parse_item 支持新平台）
                    try:
                        post_data, author_data = self._parse_item(item)
                    except Exception as e:
                        errors.append(
                            f"{jsonl_file.name}:{line_num} 字段解析失败：{e}"
                        )
                        continue

                    # Author: get_or_create（按 platform + platform_uid_hash 去重）
                    author = session.query(Author).filter_by(
                        platform=author_data["platform"],
                        platform_uid_hash=author_data["platform_uid_hash"],
                    ).first()
                    if not author:
                        author = Author(**author_data)
                        session.add(author)
                        session.flush()
                        total_authors += 1

                    # Post: 使用 savepoint 安全插入，避免重复回滚整个事务
                    post = Post(
                        event_id=self.event_id,
                        author_id=author.id,
                        **post_data,
                    )
                    nested = session.begin_nested()
                    try:
                        session.add(post)
                        nested.commit()
                        total_stored += 1
                    except IntegrityError:
                        nested.rollback()
                        total_skipped += 1

            # get_session() 上下文管理器自动 commit

        return total_fetched, total_stored, total_skipped, total_authors, errors

    def _ingest_comment_results(
        self,
        output_dir: Path,
        post_id_map: dict[str, int],
    ) -> tuple[int, int, int, int, list[str]]:
        """读取评论 JSONL 输出并写入 Comment/Author。"""
        total_fetched = 0
        total_stored = 0
        total_skipped = 0
        total_authors = 0
        errors: list[str] = []

        jsonl_files = list(output_dir.rglob("*.jsonl"))
        if not jsonl_files:
            logger.warning("未找到评论 JSONL 输出文件：{}", output_dir)
            return total_fetched, total_stored, total_skipped, total_authors, errors

        with get_session() as session:
            for jsonl_file in jsonl_files:
                logger.info("处理评论 JSONL 文件：{}", jsonl_file)
                lines = jsonl_file.read_text(encoding="utf-8").splitlines()

                for line_num, line in enumerate(lines, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    total_fetched += 1

                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError as exc:
                        errors.append(f"{jsonl_file.name}:{line_num} JSON 解析失败：{exc}")
                        continue

                    try:
                        comment_data, author_data, post_original_id = self._parse_comment_item(item)
                    except Exception as exc:
                        errors.append(f"{jsonl_file.name}:{line_num} 字段解析失败：{exc}")
                        continue

                    post_db_id = post_id_map.get(post_original_id)
                    if post_db_id is None:
                        errors.append(
                            f"{jsonl_file.name}:{line_num} 未匹配到 Post.original_id={post_original_id}"
                        )
                        continue

                    author = session.query(Author).filter_by(
                        platform=author_data["platform"],
                        platform_uid_hash=author_data["platform_uid_hash"],
                    ).first()
                    if not author:
                        author = Author(**author_data)
                        session.add(author)
                        session.flush()
                        total_authors += 1

                    comment_original_id = str(comment_data.get("original_id") or "").strip()
                    if comment_original_id:
                        exists = session.query(Comment.id).filter_by(
                            post_id=post_db_id,
                            platform=comment_data["platform"],
                            original_id=comment_original_id,
                        ).first()
                        if exists:
                            total_skipped += 1
                            continue

                    comment = Comment(
                        post_id=post_db_id,
                        author_id=author.id,
                        **comment_data,
                    )

                    nested = session.begin_nested()
                    try:
                        session.add(comment)
                        nested.commit()
                        total_stored += 1
                    except IntegrityError:
                        nested.rollback()
                        total_skipped += 1

        return total_fetched, total_stored, total_skipped, total_authors, errors

    def _parse_item(self, item: dict) -> tuple[dict, dict]:
        """解析单条 JSONL，返回 (post_data, author_data)。

        子类覆盖此方法以支持新平台。默认实现分派到 _parse_weibo_item。
        """
        return self._parse_weibo_item(item)

    def _parse_weibo_item(self, item: dict) -> tuple[dict, dict]:
        """解析单条微博 JSONL，返回 (post_data, author_data)。

        字段映射基于 MediaCrawler store/weibo/ 的 JSONL 输出格式。
        """
        # ── Author 数据（脱敏）──
        raw_user_id = str(item.get("user_id", ""))
        author_data = {
            "platform": "weibo",
            "platform_uid_hash": hashlib.sha256(
                f"weibo:{raw_user_id}".encode()
            ).hexdigest(),
            "nickname": item.get("nickname"),
            "is_verified": False,
        }

        # ── Post 数据 ──
        post_data = {
            "platform": "weibo",
            "original_id": str(item.get("note_id", "")),
            "content": item.get("content", ""),
            "publish_time": _parse_timestamp(item.get("create_time")),
            "url": item.get("note_url"),
            "likes": _safe_int(item.get("liked_count", 0)),
            "comments_count": _safe_int(item.get("comments_count", 0)),
            "reposts": _safe_int(item.get("shared_count", 0)),
            "views": 0,  # 微博搜索结果无浏览量
            "source_type": "crawled",
            "source_keyword": item.get("source_keyword"),
            "crawl_batch_id": self.batch_id,
            "raw_json": self._sanitize_raw_json(item),
        }

        return post_data, author_data

    def _parse_comment_item(self, item: dict) -> tuple[dict, dict, str]:
        """解析单条评论 JSON，返回 (comment_data, author_data, post_original_id)。

        子类覆盖此方法以支持新平台。默认实现分派到 _parse_weibo_comment_item。
        """
        return self._parse_weibo_comment_item(item)

    def _parse_weibo_comment_item(self, item: dict) -> tuple[dict, dict, str]:
        """解析单条微博评论 JSON，返回 (comment_data, author_data, post_original_id)。"""
        user_obj = item.get("user") if isinstance(item.get("user"), dict) else {}
        raw_user_id = str(
            item.get("user_id")
            or item.get("uid")
            or user_obj.get("user_id")
            or user_obj.get("uid")
            or item.get("comment_id")
            or item.get("id")
            or ""
        )
        nickname = item.get("nickname") or user_obj.get("nickname")

        author_data = {
            "platform": "weibo",
            "platform_uid_hash": hashlib.sha256(f"weibo:{raw_user_id}".encode()).hexdigest(),
            "nickname": str(nickname).strip() if nickname else None,
            "is_verified": False,
        }

        post_original_id = str(
            item.get("note_id")
            or item.get("post_id")
            or item.get("noteId")
            or ""
        ).strip()
        if not post_original_id:
            raise ValueError("缺少 note_id/post_id 字段")

        content = str(item.get("content") or item.get("text") or "").strip()
        if not content:
            raise ValueError("缺少评论 content 字段")

        comment_data = {
            "content": content,
            "publish_time": _parse_timestamp(
                item.get("create_time") or item.get("create_timestamp")
            ),
            "likes": _safe_int(item.get("liked_count") or item.get("like_count") or 0),
            "platform": "weibo",
            "original_id": str(
                item.get("comment_id")
                or item.get("id")
                or item.get("cid")
                or ""
            ).strip() or None,
        }
        return comment_data, author_data, post_original_id

    def _sanitize_raw_json(self, raw_item: dict) -> str:
        """raw_json 脱敏处理。

        ARC SS5.2 脱敏要求：
        - user_id → SHA-256 hash
        - profile_url, avatar → 移除
        - 认证信息 → 仅保留 is_verified 布尔值
        """
        sanitized = dict(raw_item)

        # 1. user_id → SHA-256 hash
        if "user_id" in sanitized:
            uid = str(sanitized["user_id"])
            sanitized["user_id"] = hashlib.sha256(
                f"weibo:{uid}".encode()
            ).hexdigest()

        # 2. 移除个人主页和头像 URL
        sanitized.pop("profile_url", None)
        sanitized.pop("avatar", None)

        # 3. 认证信息简化为布尔值
        for key in ("verified_type", "verified_reason", "verified"):
            sanitized.pop(key, None)
        sanitized["is_verified"] = False

        return json.dumps(sanitized, ensure_ascii=False)

    def _write_crawl_log(self, result: CrawlResult) -> None:
        """写入 CrawlLog 记录（单关键词一条）。"""
        with get_session() as session:
            log = CrawlLog(
                batch_id=result.batch_id,
                event_id=result.event_id,
                platform=result.platform,
                keyword=result.keyword,
                start_time=self._start_time or datetime.now(timezone.utc),
                end_time=datetime.now(timezone.utc),
                total_fetched=result.total_fetched,
                total_stored=result.total_stored,
                error_count=result.error_count,
                error_messages=(
                    json.dumps(result.errors, ensure_ascii=False)
                    if result.errors
                    else None
                ),
            )
            session.add(log)

    def _cleanup(self, output_dir: Path) -> None:
        """清理临时输出目录。

        默认不在 crawl() 中调用，保留数据用于调试和审计。
        需要清理时由调用方显式调用。
        """
        if output_dir.is_dir():
            shutil.rmtree(output_dir)
            logger.info(f"已清理采集输出目录：{output_dir}")


# ── 模块级辅助函数 ──────────────────────────────────


def _safe_int(value) -> int:
    """安全转换为整数，转换失败返回 0。

    MediaCrawler 的数值字段（liked_count 等）为字符串类型。
    """
    try:
        return int(value)
    except (ValueError, TypeError):
        return 0


def _normalize_post_ids(post_ids: list[str]) -> list[str]:
    """帖子 ID 规范化与去重（保序）。"""
    if not isinstance(post_ids, list):
        return []

    normalized: list[str] = []
    seen: set[str] = set()
    for post_id in post_ids:
        text = str(post_id).strip()
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(text)
    return normalized


def _parse_timestamp(ts) -> datetime | None:
    """Unix 时间戳 → UTC datetime，转换失败返回 None。"""
    try:
        return datetime.fromtimestamp(int(ts), tz=timezone.utc)
    except (ValueError, TypeError, OSError):
        return None
