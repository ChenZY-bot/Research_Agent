"""统一路径工具。

关键修复
--------
原实现是 `os.path.join(project_root, relative_path)`。在 Windows 上，
如果 `relative_path` 是以盘符开头的绝对路径，join 会因为它是绝对路径而**丢弃前缀**——
于是"相对路径"莫名其妙变成了别的机器上的路径，看起来能跑，换台机器就崩。

这里显式区分绝对/相对路径，并且用 normpath 规整分隔符，Windows / macOS / Linux 行为一致。
"""

from __future__ import annotations

import os


def get_project_root() -> str:
    """项目根目录（本文件的上两级的绝对路径）。"""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_abs_path(relative_path: str) -> str:
    """相对路径 -> 绝对路径；已经是绝对路径就原样规整返回。"""
    if not relative_path:
        return get_project_root()
    if os.path.isabs(relative_path):
        return os.path.normpath(relative_path)
    return os.path.normpath(os.path.join(get_project_root(), relative_path))


def ensure_dir(path: str) -> str:
    """确保目录存在，返回规整后的路径。"""
    abs_path = get_abs_path(path)
    os.makedirs(abs_path, exist_ok=True)
    return abs_path
