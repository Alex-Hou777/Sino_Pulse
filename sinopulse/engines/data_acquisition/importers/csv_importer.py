"""CSV 导入器。"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chardet
from sqlalchemy import select

from sinopulse.engines.data_acquisition.field_mapper import apply_mapping
from sinopulse.models.database import get_session
from sinopulse.models.post import Post


@dataclass
class ImportResult:
    """CSV 导入统计结果。"""

    total_rows: int = 0
    success_count: int = 0
    skipped_count: int = 0
    error_count: int = 0
    errors: list[str] = field(default_factory=list)


class CsvImporter:
    """CSV 文件预览与导入。"""

    @staticmethod
    def detect_encoding(file_path: str | Path) -> str:
        """使用 chardet 检测文本编码。"""
        with open(file_path, "rb") as file_obj:
            raw = file_obj.read(64 * 1024)
        detected = chardet.detect(raw)
        encoding = (detected.get("encoding") or "").lower()

        if encoding in {"gb2312", "gbk", "gb18030"}:
            return "gbk"
        if encoding in {"utf-8", "utf_8", "utf-8-sig", "ascii"}:
            return "utf-8"
        return "utf-8"

    @classmethod
    def preview_csv(cls, file_path: str | Path) -> dict[str, Any]:
        """返回 CSV 列名和前 10 行预览。"""
        encoding = cls.detect_encoding(file_path)

        with open(file_path, "r", encoding=encoding, newline="") as file_obj:
            reader = csv.DictReader(file_obj)
            rows: list[dict[str, Any]] = []
            for _, row in zip(range(10), reader):
                rows.append(dict(row))
            columns = [] if reader.fieldnames is None else list(reader.fieldnames)

        return {
            "encoding": encoding,
            "columns": columns,
            "rows": rows,
        }

    @classmethod
    def import_csv(
        cls,
        file_path: str | Path,
        event_id: int,
        field_mapping: dict[str, str],
    ) -> ImportResult:
        """导入 CSV 到 Post 表。"""
        encoding = cls.detect_encoding(file_path)
        result = ImportResult()

        with open(file_path, "r", encoding=encoding, newline="") as file_obj:
            reader = csv.DictReader(file_obj)

            with get_session() as session:
                for idx, row in enumerate(reader, start=2):
                    result.total_rows += 1
                    try:
                        post = apply_mapping(dict(row), field_mapping)
                        post.event_id = event_id

                        exists_stmt = select(Post.id).where(
                            Post.platform == post.platform,
                            Post.original_id == post.original_id,
                        ).limit(1)
                        exists = session.execute(exists_stmt).scalar_one_or_none()
                        if exists is not None:
                            result.skipped_count += 1
                            continue

                        session.add(post)
                        result.success_count += 1
                    except Exception as exc:
                        result.error_count += 1
                        result.errors.append(f"line {idx}: {exc}")

        return result


def preview_csv(file_path: str | Path) -> dict[str, Any]:
    """函数式包装：预览 CSV。"""
    return CsvImporter.preview_csv(file_path)


def import_csv(
    file_path: str | Path,
    event_id: int,
    field_mapping: dict[str, str],
) -> ImportResult:
    """函数式包装：导入 CSV。"""
    return CsvImporter.import_csv(
        file_path=file_path,
        event_id=event_id,
        field_mapping=field_mapping,
    )
