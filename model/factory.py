"""模型工厂。

与原实现的区别
--------------
原实现在模块级直接实例化：

    chat_model = ChatModelFactory().create_model()   # import 就要求 API Key

于是 `import model.factory` 在没配 Key 的机器上直接抛 ValueError，
`app.py` 连页面都渲染不出来——用户看到的是一个 traceback，而不是一句"请配置 Key"。

现在改成**惰性单例**：import 永远成功，真正要用模型时才校验 Key。
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod

# 优先加载 .env（没装 python-dotenv 也不影响运行）
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import OllamaEmbeddings
from langchain_openai import ChatOpenAI

from utils.config_handler import rag_config
from utils.path_tool import get_abs_path

ARK_BASE_URL = os.environ.get("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")

# 占位符：仓库里的 rag.yml 只放占位，真实 endpoint 由环境变量或本地配置提供
_PLACEHOLDER_PREFIX = "ep-xxxxxxxx"


class BaseModelFactory(ABC):
    @abstractmethod
    def create_model(self):
        raise NotImplementedError


class ChatModelFactory(BaseModelFactory):
    """对话模型：任何 OpenAI 兼容端点，默认接火山方舟 Ark。"""

    def create_model(self) -> BaseChatModel:
        api_key = os.environ.get("ARK_API_KEY") or rag_config.get("volc_api_key")
        if not api_key:
            raise ValueError(
                "未配置对话模型 API Key。\n"
                "请把 .env.example 复制为 .env 并填入 ARK_API_KEY=你的Key。\n"
                "（不要在 config/rag.yml 里写 Key —— 那个文件是会被提交的）"
            )

        model_name = os.environ.get("ARK_CHAT_MODEL") or rag_config.get("chat_model_name") or ""
        if not model_name or str(model_name).startswith(_PLACEHOLDER_PREFIX):
            raise ValueError(
                "还没有配置对话模型的接入点 ID。\n"
                "做法（二选一）：\n"
                "  1. 在 .env 里加一行 ARK_CHAT_MODEL=ep-你的接入点ID\n"
                "  2. 在 config/rag.yml 里填 chat_model_name（注意别提交）\n"
                "获取方式：火山方舟控制台 -> 在线推理 -> 创建推理接入点"
            )

        return ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url=ARK_BASE_URL,
            max_retries=2,
        )


class EmbeddingsFactory(BaseModelFactory):
    """embedding 模型：走本地 Ollama，不依赖外部接口。"""

    def create_model(self) -> Embeddings:
        return OllamaEmbeddings(
            model=os.environ.get("EMBEDDING_MODEL")
            or rag_config.get("embedding_model_name", "bge-m3:latest")
        )


# ---------------------------------------------------------------- 惰性单例
_chat_model = None
_embedding_model = None


def get_chat_model() -> BaseChatModel:
    global _chat_model
    if _chat_model is None:
        _chat_model = ChatModelFactory().create_model()
    return _chat_model


def get_embedding_model() -> Embeddings:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = EmbeddingsFactory().create_model()
    return _embedding_model


def get_reranker_path() -> str:
    """reranker 目录；没配置或不存在时返回空串（调用方应退化为纯向量召回）。"""
    configured = os.environ.get("RERANKER_MODEL_PATH") or rag_config.get("reranker_model_name") or ""
    if not configured:
        return ""
    abs_path = get_abs_path(configured)
    return abs_path if os.path.isdir(abs_path) else ""
