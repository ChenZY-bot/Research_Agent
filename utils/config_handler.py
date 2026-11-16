"""YAML 配置加载。

配置里的路径一律写**相对项目根**，由 utils.path_tool.get_abs_path 负责解析。
这样仓库里不会出现任何本机绝对路径（换机器 clone 下来就能跑）。
"""

from __future__ import annotations

import os

import yaml

from utils.path_tool import get_abs_path


def _load(config_path: str, encoding: str = "utf-8") -> dict:
    if not os.path.isabs(config_path):
        config_path = get_abs_path(config_path)
    with open(config_path, "r", encoding=encoding) as f:
        # safe_load 而不是 FullLoader：配置文件不需要构造任意对象
        return yaml.safe_load(f) or {}


def load_rag_config(config_path: str = "config/rag.yml", encoding: str = "utf-8") -> dict:
    return _load(config_path, encoding)


def load_chroma_config(config_path: str = "config/chroma.yml", encoding: str = "utf-8") -> dict:
    return _load(config_path, encoding)


def load_prompt_config(config_path: str = "config/prompt.yml", encoding: str = "utf-8") -> dict:
    return _load(config_path, encoding)


rag_config = load_rag_config()
chroma_config = load_chroma_config()
prompt_config = load_prompt_config()


if __name__ == "__main__":
    print("rag_config:", rag_config)
    print("chroma_config:", chroma_config)
    print("prompt_config:", prompt_config)
