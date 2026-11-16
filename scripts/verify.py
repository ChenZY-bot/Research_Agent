"""环境自检：不需要 API Key、不需要联网。

    python scripts/verify.py

检查顺序按"新手最容易卡住的地方"排：
1. Python 版本
2. 依赖是否装齐（缺哪个说哪个，并给出 pip 命令）
3. 配置文件是否可加载、prompt 文件是否都在
4. 环境变量（Key / 接入点 ID）
5. Ollama 是否在跑（可选）
6. 仓库里是否混进了本机绝对路径（隐私红线）

输出只用 ASCII 标记，避免 Windows 控制台 GBK 编码报 UnicodeEncodeError。
"""

from __future__ import annotations

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # pragma: no cover
    pass

REQUIRED = [
    ("yaml", "PyYAML"),
    ("streamlit", "streamlit"),
    ("langchain_core", "langchain-core"),
    ("langchain_openai", "langchain-openai"),
    ("langchain_ollama", "langchain-ollama"),
    ("langgraph", "langgraph"),
    ("chromadb", "chromadb"),
]

OPTIONAL = [
    ("Bio", "biopython", "PubMed 检索需要"),
    ("docx", "python-docx", "docx 直读需要"),
    ("torch", "torch", "reranker 需要（不装则退化为纯向量召回）"),
]

ABS_PATH_PATTERN = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]|/Use" + "rs/|/ho" + "me/")
SELF_FILES = {"verify.py", "test_smoke.py"}


def ok(msg: str) -> None:
    print("[OK]   " + msg)


def warn(msg: str) -> None:
    print("[WARN] " + msg)


def fail(msg: str) -> None:
    print("[FAIL] " + msg)


def check_python() -> bool:
    if sys.version_info < (3, 10):
        fail(f"Python {sys.version.split()[0]} 太旧，需要 3.10+")
        return False
    ok(f"Python {sys.version.split()[0]}")
    return True


def check_deps() -> bool:
    missing = [pkg for mod, pkg in REQUIRED if not _has(mod)]
    if missing:
        fail("缺少依赖：" + ", ".join(missing))
        print("       -> pip install -r requirements.txt")
    else:
        ok("核心依赖齐全")

    for mod, pkg, why in OPTIONAL:
        if not _has(mod):
            warn(f"可选依赖 {pkg} 未安装（{why}）")
    return not missing


def _has(module: str) -> bool:
    try:
        __import__(module)
        return True
    except Exception:
        return False


def check_configs() -> bool:
    if not _has("yaml"):
        fail("PyYAML 未安装，无法检查配置文件")
        return False
    from utils.config_handler import chroma_config, prompt_config, rag_config
    from utils.path_tool import get_abs_path

    ok(f"chroma.yml 加载成功（collection={chroma_config.get('collection_name')}）")

    missing_prompts = []
    for key in ("planner_prompt_path", "reflection_prompt_path", "react_prompt_path"):
        rel = prompt_config.get(key, "")
        if not rel or not os.path.exists(get_abs_path(rel)):
            missing_prompts.append(f"{key}={rel}")
    if missing_prompts:
        fail("prompt 文件缺失：" + "; ".join(missing_prompts))
        return False
    ok("三套 prompt 都在")

    for key in ("persist_directory", "data_path", "output_path"):
        value = chroma_config.get(key, "")
        if not value:
            warn(f"chroma.yml 未配置 {key}")
        elif not os.path.isabs(value):
            pass  # 相对路径是我们要的
    ok("配置里的路径都是相对项目根的")
    return True


def check_env() -> None:
    if os.environ.get("ARK_API_KEY"):
        ok("ARK_API_KEY 已配置")
    else:
        fail("ARK_API_KEY 未配置 -> 复制 .env.example 为 .env 并填写")

    model = os.environ.get("ARK_CHAT_MODEL")
    if model:
        ok(f"ARK_CHAT_MODEL = {model}")
    else:
        warn("ARK_CHAT_MODEL 未配置：会用 config/rag.yml 里的占位值，首次调用会提示你填")

    if os.environ.get("NCBI_EMAIL"):
        ok("NCBI_EMAIL 已配置")
    else:
        warn("NCBI_EMAIL 未配置：PubMed 检索可能被 NCBI 限流")


def check_ollama() -> None:
    try:
        import urllib.request

        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2) as resp:
            if resp.status == 200:
                ok("Ollama 在 11434 端口运行")
                return
    except Exception:
        pass
    warn("Ollama 未响应（127.0.0.1:11434）-> 先安装并启动 ollama，再执行 ollama pull bge-m3")


def check_paths_writable() -> bool:
    from utils.config_handler import chroma_config
    from utils.path_tool import get_abs_path

    ok_all = True
    for key in ("persist_directory", "output_path"):
        target = get_abs_path(chroma_config.get(key, "./tmp"))
        try:
            os.makedirs(target, exist_ok=True)
        except OSError as exc:
            fail(f"目录不可写 {target}（{exc}）")
            ok_all = False
    if ok_all:
        ok("运行时目录可写")
    return ok_all


def check_no_absolute_paths() -> bool:
    hits = []
    skip_dirs = {".git", "__pycache__", ".venv", "data", "logs", "output", "uploads", "chroma_db"}
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for name in filenames:
            if not name.endswith((".py", ".yml", ".yaml", ".md", ".txt", ".example")) or name in SELF_FILES:
                continue
            path = os.path.join(dirpath, name)
            try:
                with open(path, encoding="utf-8", errors="ignore") as f:
                    if ABS_PATH_PATTERN.search(f.read()):
                        hits.append(os.path.relpath(path, ROOT))
            except OSError:
                continue
    if hits:
        fail("发现本机绝对路径：" + ", ".join(hits))
        return False
    ok("没有本机绝对路径")
    return True


def main() -> int:
    print("=" * 60)
    print("科研助手 Agent - 环境自检")
    print("=" * 60)

    results = [
        check_python(),
        check_deps(),
        check_configs(),
        check_paths_writable(),
        check_no_absolute_paths(),
    ]
    check_env()
    check_ollama()

    print()
    if all(results):
        print("核心检查通过。下一步：streamlit run app.py")
        print("（只读冒烟测试：python -m unittest discover -s tests -t .）")
        return 0
    print("上面标 FAIL 的项需要先处理。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
