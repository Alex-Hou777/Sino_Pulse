"""Hugging Face 本地缓存辅助函数。"""

from __future__ import annotations

from pathlib import Path


def resolve_local_hf_path(model_name: str) -> str:
    """优先解析本地 snapshot 路径，避免按模型名加载时触发在线校验。"""
    model_path = Path(model_name).expanduser()
    if model_path.exists():
        return str(model_path)

    cache_dir = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / f"models--{model_name.replace('/', '--')}"
    )
    refs_main = cache_dir / "refs" / "main"
    if not refs_main.exists():
        return model_name

    revision = refs_main.read_text(encoding="utf-8").strip()
    if not revision:
        return model_name

    snapshot_dir = cache_dir / "snapshots" / revision
    if snapshot_dir.exists():
        return str(snapshot_dir)

    return model_name


__all__ = ["resolve_local_hf_path"]
