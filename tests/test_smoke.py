"""冒烟测试：不需要 API Key、不需要联网、不需要第三方库。

    python -m unittest discover -s tests -t .

覆盖四类"曾经真的坏过"的问题：
1. 路径解析（`os.path.join` 遇到绝对路径会丢掉前缀）
2. 隐私漏项（本机绝对路径 / 邮箱 / 私有 endpoint 混进仓库）
3. 提示词里引用了不存在的工具（`read_downed_paper` 就是这么挂的）
4. `.gitignore` 没盖住运行时数据（`.idea` / 聊天记录 / 上传文件）
"""

from __future__ import annotations

import ast
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.path_tool import get_abs_path, get_project_root


def _has(module: str) -> bool:
    try:
        __import__(module)
        return True
    except Exception:
        return False


# 提示词里会点名的工具。保持与 agent/agent_tools/tools.py 一致。
EXPECTED_TOOLS = {
    "retrieve_research_papers",
    "execute_python_code",
    "search_external_academic_papers",
    "download_external_paper",
    "get_direct_file_context",
    "read_downloaded_paper",
}

# 扫描时跳过的文件（它们本身就要写这些模式串）
SELF_FILES = {"test_smoke.py", "verify.py"}

TEXT_SUFFIXES = (".py", ".yml", ".yaml", ".md", ".txt", ".example", ".cfg", ".toml")


class TestPathTool(unittest.TestCase):
    def test_project_root_is_repo_root(self):
        self.assertEqual(os.path.abspath(get_project_root()), ROOT)

    def test_relative_path_resolves_under_project_root(self):
        resolved = get_abs_path("config/rag.yml")
        self.assertTrue(resolved.startswith(ROOT))
        self.assertTrue(resolved.endswith("rag.yml"))

    def test_absolute_path_is_not_rebased(self):
        # Windows 上传一个绝对路径，原实现会被 join 吃掉前缀或者拼出怪路径
        abs_like = os.path.abspath(os.path.join(ROOT, "config", "chroma.yml"))
        self.assertEqual(get_abs_path(abs_like), os.path.normpath(abs_like))

    def test_empty_path_returns_root(self):
        self.assertEqual(get_abs_path(""), ROOT)


class TestConfigFiles(unittest.TestCase):
    def test_configs_have_no_absolute_paths(self):
        pattern = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]|/Use" + "rs/|/ho" + "me/")
        offenders = []
        for name in ("chroma.yml", "rag.yml", "prompt.yml"):
            path = os.path.join(ROOT, "config", name)
            with open(path, encoding="utf-8") as f:
                if pattern.search(f.read()):
                    offenders.append(name)
        self.assertEqual(offenders, [], f"这些配置里还有本机绝对路径：{offenders}")

    def test_prompt_files_exist(self):
        with open(os.path.join(ROOT, "config", "prompt.yml"), encoding="utf-8") as f:
            content = f.read()
        for rel in re.findall(r"path:\s*(\S+)", content):
            self.assertTrue(
                os.path.exists(get_abs_path(rel)),
                f"prompt.yml 指向的文件不存在：{rel}",
            )

    def test_chat_model_is_placeholder_not_personal(self):
        with open(os.path.join(ROOT, "config", "rag.yml"), encoding="utf-8") as f:
            text = f.read()
        # 私有接入点 ID 形如 ep-2026xxxxxxxx-xxxxx，不该出现在仓库里
        real_ids = re.findall(r"ep-\d{8,}", text)
        self.assertEqual(real_ids, [], "rag.yml 里还留着私有的方舟接入点 ID")


class TestGitignore(unittest.TestCase):
    REQUIRED = [".idea/", "chat_history.json", "/uploads/", "/output/", "/chroma_db/", ".env"]

    def test_gitignore_covers_runtime_data(self):
        with open(os.path.join(ROOT, ".gitignore"), encoding="utf-8") as f:
            content = f.read()
        for rule in self.REQUIRED:
            self.assertIn(rule, content, f".gitignore 缺少 {rule}")

    def test_no_inline_comments_in_gitignore(self):
        """.gitignore 不支持行内注释：`chat_history.json  # 备注` 会让整行失效。"""
        with open(os.path.join(ROOT, ".gitignore"), encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    self.assertNotIn("#", stripped, f".gitignore 第 {lineno} 行有行内注释，规则会失效")


class TestToolRegistry(unittest.TestCase):
    def _defined_tools(self) -> set[str]:
        path = os.path.join(ROOT, "agent", "agent_tools", "tools.py")
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        names = set()
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                if isinstance(target, ast.Name) and target.id == "tool":
                    names.add(node.name)
        return names

    def test_expected_tools_are_defined(self):
        defined = self._defined_tools()
        missing = EXPECTED_TOOLS - defined
        self.assertEqual(missing, set(), f"提示词里点名的工具没有实现：{missing}")

    def test_no_typo_of_read_downloaded_paper(self):
        """`read_downed_paper` 是历史拼写错误，README 和提示词都引用过它。"""
        bad = []
        for dirpath, dirnames, filenames in os.walk(ROOT):
            dirnames[:] = [d for d in dirnames if d not in {".git", "__pycache__", ".venv", "data"}]
            for name in filenames:
                if not name.endswith(TEXT_SUFFIXES) or name in SELF_FILES:
                    continue
                path = os.path.join(dirpath, name)
                with open(path, encoding="utf-8", errors="ignore") as f:
                    if "read_downed_paper" in f.read():
                        bad.append(os.path.relpath(path, ROOT))
        self.assertEqual(bad, [], f"仍有文件写着错拼的 read_downed_paper：{bad}")


class TestPrivacy(unittest.TestCase):
    def _iter_text_files(self):
        for dirpath, dirnames, filenames in os.walk(ROOT):
            dirnames[:] = [
                d for d in dirnames
                if d not in {".git", "__pycache__", ".venv", "data", "logs", "output", "uploads", "chroma_db"}
            ]
            for name in filenames:
                if name.endswith(TEXT_SUFFIXES) and name not in SELF_FILES:
                    yield os.path.join(dirpath, name)

    def test_no_local_absolute_paths(self):
        pattern = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]|/Use" + "rs/|/ho" + "me/")
        offenders = []
        for path in self._iter_text_files():
            with open(path, encoding="utf-8", errors="ignore") as f:
                if pattern.search(f.read()):
                    offenders.append(os.path.relpath(path, ROOT))
        self.assertEqual(offenders, [], f"这些文件里有本机绝对路径：{offenders}")

    def test_no_personal_email_in_code(self):
        # 提交邮箱请用 GitHub noreply；代码里也不要硬编码任何邮箱
        pattern = re.compile(r"[\w.+-]+@(qq|163|gmail|126|outlook)\.com")
        offenders = []
        for path in self._iter_text_files():
            with open(path, encoding="utf-8", errors="ignore") as f:
                m = pattern.search(f.read())
                if m:
                    offenders.append((os.path.relpath(path, ROOT), m.group(0)))
        self.assertEqual(offenders, [], f"发现硬编码邮箱：{offenders}")

    def test_no_api_keys(self):
        pattern = re.compile(r"sk-[A-Za-z0-9]{8,}|AKLT[A-Za-z0-9]{10,}")
        offenders = []
        for path in self._iter_text_files():
            with open(path, encoding="utf-8", errors="ignore") as f:
                if pattern.search(f.read()):
                    offenders.append(os.path.relpath(path, ROOT))
        self.assertEqual(offenders, [], f"疑似密钥：{offenders}")

    def test_no_wechat_id(self):
        pattern = re.compile(r"wxid_[A-Za-z0-9]+")
        for path in self._iter_text_files():
            with open(path, encoding="utf-8", errors="ignore") as f:
                self.assertIsNone(
                    pattern.search(f.read()),
                    f"发现微信号：{os.path.relpath(path, ROOT)}",
                )


class TestOptionalImports(unittest.TestCase):
    """import 阶段不能要求 Key / 特定盘符。

    原实现的 `model/factory.py` 在模块级实例化模型，缺 Key 时 `import` 就抛 ValueError；
    `utils/file_handler.py` 在模块级 makedirs，配置是别的机器路径时 import 就 OSError。
    """

    @unittest.skipUnless(_has("yaml"), "需要 PyYAML")
    def test_config_loads_without_side_effects(self):
        from utils.config_handler import chroma_config, prompt_config, rag_config

        self.assertIn("collection_name", chroma_config)
        self.assertIn("chat_model_name", rag_config)
        self.assertIn("planner_prompt_path", prompt_config)

    @unittest.skipUnless(
        _has("langchain_core") and _has("langchain_ollama") and _has("langchain_openai"),
        "需要 langchain-core / langchain-ollama / langchain-openai",
    )
    def test_factory_import_does_not_require_key(self):
        import model.factory as factory

        self.assertTrue(callable(factory.get_chat_model))
        self.assertTrue(callable(factory.get_embedding_model))
        self.assertTrue(callable(factory.get_reranker_path))


if __name__ == "__main__":
    unittest.main()
