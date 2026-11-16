# 科研助手 Agent（Research Agent）

> 一个会**自己查文献、跑代码、画图**，并且会被「审稿节点」打回重做的科研工作流 Agent。
> LangGraph 四节点编排 + 本地 RAG + arXiv/PubMed/Semantic Scholar 检索 + MinerU PDF 直读 +
> 会话级 Python 执行器，前端是 Streamlit 工作台。

---

## 1. 它解决什么问题

把数据集直接丢给大模型做分析，有三个反复出现的翻车点：

| 翻车点 | 表现 | 本项目的处理 |
|---|---|---|
| **编参数** | 报告里出现「该模型准确率 92.3%」这种没人算过的数字 | 强制「先检索后计算」：Planner 规划时必须先查文献拿参数，再进执行器 |
| **算错数** | 结论里的数字和执行结果对不上 | 反思节点逐项比对初稿数字与执行器真实 `stdout` |
| **图不出来** | 生成了图片，但报告里只留下一行本地路径 | 拦截绘图存成 PNG，并以 Markdown 图片语法回填（绝对路径） |

所以它不是「给 ChatGPT 套个壳」，而是**把质量要求写成可执行判据**。

> 需要说明的是：第 2 条红线依赖模型自己比对，**不是**硬校验。它降低幻觉概率，不能消除幻觉。
> 真正要防伪造，得在代码里做数字抽取 + 与 stdout 正则比对，这还在 Roadmap 里。

---

## 2. 快速开始（5 步）

```bash
# 1. 克隆（仓库根就是项目根，没有 pythonProject 子目录）
git clone git@github.com:ChenZY-bot/Research_Agent.git
cd Research_Agent

# 2. 装依赖
python -m venv .venv
.venv\Scripts\activate            # Windows；macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 3. 配 Key
copy .env.example .env            # macOS/Linux: cp .env.example .env
#   编辑 .env，填两项：
#     ARK_API_KEY=你的火山方舟 Key
#     ARK_CHAT_MODEL=ep-你的推理接入点ID

# 4. 本地向量模型
ollama pull bge-m3                # 并确保 ollama 在 11434 端口运行

# 5. 启动
streamlit run app.py
```

浏览器打开 `http://localhost:8501`，上传论文/数据文件后直接提问。

### 先验证环境（30 秒，不需要 Key）

```bash
python -m unittest discover -s tests -t .   # 冒烟测试
python scripts/verify.py                    # 依赖 / 配置 / 路径 / 隐私红线自检
```

看到 `Ran 17 tests ... OK` 与 `核心检查通过`，说明这个仓库在你的机器上是完整的。
**测试全部用标准库写，不依赖 Key、不联网、不下载模型**——这是"clone 下来能验证"的前提。

---

## 3. 配置：哪些必须改，哪些不用

仓库里的配置**全部是相对路径**，clone 下来就能用。真正需要你提供的只有环境变量：

| 变量 | 必需 | 说明 |
|---|---|---|
| `ARK_API_KEY` | ✅ | 火山方舟 API Key |
| `ARK_CHAT_MODEL` | ✅ | 推理接入点 ID（`ep-xxxx`）。不配则用 `config/rag.yml` 里的占位值，首次调用会报错提示 |
| `NCBI_EMAIL` | 建议 | PubMed 检索需要；NCBI 要求提供联系邮箱 |
| `MINERU_EXECUTABLE` | 可选 | MinerU 可执行文件路径；不配会从 PATH 找 `mineru` |
| `RERANKER_MODEL_PATH` | 可选 | 本地 bge-reranker 目录；不配则**跳过精排**，只用向量召回 |
| `MAX_REFLECTION_ROUNDS` | 可选 | 反思最多打回几轮，默认 2 |

`config/` 下的三个 yml 只有想改检索/切片/提示词时才需要动：

| 文件 | 作用 |
|---|---|
| `config/chroma.yml` | 向量库目录、论文数据目录、切片参数 |
| `config/rag.yml` | 对话模型、embedding、reranker |
| `config/prompt.yml` | 三套 prompt 的路径 |

---

## 4. 架构

```
                    ┌──────────────┐
       用户提问 ───▶ │ Task Planner │  拆成 3–6 个步骤
                    └──────┬───────┘
                           ▼
                    ┌──────────────┐
              ┌────▶│  ReAct Agent │◀───────────────┐
              │     └──────┬───────┘                │
              │            │ 有 tool_calls?         │ 反思不通过
              │      ┌─────┴─────┐                  │ 带意见回灌
              │      ▼           ▼                  │
              │ ┌─────────┐  ┌──────────────────┐   │
              │ │  Tool   │  │ Reflection Agent │───┘
              │ │Executor │  │  5 条红线校验     │
              │ └────┬────┘  └────────┬─────────┘
              │      │                │ 通过
              └──────┘                ▼
                                     END
```

- 四个节点：`task_planner` / `react_agent` / `tool_executor` / `reflection_agent`
- 两条条件边：`route_generator`（去调工具还是去送审）、`route_reflection`（通过还是打回）
- 状态用 `ResearchGraphState` 承载，`MemorySaver` + `thread_id` 做会话隔离
- 代码位置：`agent/graph.py`

**Planner 的产出会注入到 ReAct 的上下文里**（模型可以偏离计划，但要说明理由）；
**反思最多打回 `MAX_REFLECTION_ROUNDS` 轮**，到上限就放行初稿并附上未解决的问题——
避免一路撞到 `GraphRecursionError` 让用户拿到"工作流崩溃"。

---

## 5. 工具清单

| 工具 | 作用 |
|---|---|
| `retrieve_research_papers` | 本地 RAG 检索：论文里的实验设定、超参数、图表路径 |
| `search_external_academic_papers` | 外部检索：`arxiv` / `pubmed` / `semantic`，可输出 text/json/bibtex/ris/markdown |
| `download_external_paper` | 下载 PDF 到统一数据目录，返回本地路径 |
| `read_downloaded_paper` | 用 MinerU 解析已下载 PDF（保留版面、公式、表格） |
| `get_direct_file_context` | 文件直读（程序化解析，避免模型自己写解析代码） |
| `execute_python_code` | 会话级代码执行，捕获 stdout / 异常栈 / 绘图 |

> `tests/test_smoke.py` 里有一条用例专门校验**提示词点名的工具都存在**，
> 以及 README/提示词里不再出现历史错拼的工具名。

---

## 6. 目录结构

```
.
├── app.py                      # Streamlit 入口：会话管理、文件挂载、Base64 图片渲染
├── agent/
│   ├── graph.py                # StateGraph 编排（4 节点 + 2 条件边）
│   ├── state.py                # ResearchGraphState
│   ├── agent_node.py           # 四个节点的实现
│   └── agent_tools/
│       ├── tools.py            # 6 个 @tool 的注册与封装
│       ├── academic.py         # arXiv / PubMed / Semantic Scholar
│       └── excute_python_code.py   # 会话级 Python 执行器
├── rag/
│   ├── data_ingestion.py       # 入库流水线（读取 → MD5 排重 → 切片 → 写 Chroma）
│   ├── vector_store.py         # Chroma 封装 + Markdown 标题级切片
│   └── rag_service.py          # 检索 + bge-reranker 精排（可选）
├── utils/                      # 配置 / 路径 / 日志 / 文件解析 / prompt 加载
├── model/factory.py            # 模型工厂（惰性单例）
├── prompt/                     # Planner / ReAct / Reflection 三套 prompt
├── config/                     # chroma.yml / rag.yml / prompt.yml
├── scripts/verify.py           # 环境自检
└── tests/test_smoke.py         # 冒烟测试（零依赖）
```

运行时目录（**全部 gitignore**）：`data/`（论文与数据）、`uploads/`、`output/`（图表）、
`logs/`、`chroma_db/`、`chat_history.json`。

---

## 7. 隐私与数据边界

本仓库**只包含代码、配置模板与通用 prompt**。以下内容被 `.gitignore` 明确排除：

| 内容 | 为什么 |
|---|---|
| `.env` | API Key |
| `chat_history.json` | 你与 Agent 的完整对话（含研究内容） |
| `uploads/`、`data/` | 你上传的论文与数据集 |
| `output/`、`logs/` | 生成的图表与运行日志 |
| `chroma_db/` | 向量库（里面是论文原文切片） |
| `.idea/` | 编辑器配置（`dataSources.xml` 会记本机数据库路径与账号目录） |
| `md5_records.txt`、`md5.txt` | 本机处理过的文档指纹 |

**如果你 fork 后要公开自己的版本**，先跑一遍：

```bash
python -m unittest discover -s tests -t .
```

测试里的隐私 lint 会检查：本机绝对路径、硬编码邮箱、疑似密钥、微信号。
它扫的是**仓库里所有文本文件**，所以能在 push 之前拦住这类手误。

---

## 8. 已知限制（请务必先看）

1. **执行器不是沙箱。** 它在主进程里 `exec()` 执行模型生成的代码：没有进程隔离、没有超时、
   没有内存/CPU 限制、没有网络与文件系统拦截。模型如果被恶意文档诱导写出危险代码，
   会以**你的用户权限**执行。单人本地使用可以接受，多用户/暴露公网必须换成
   `subprocess` + `timeout` + 容器。
2. **反思是 LLM 自评，不是硬校验。** 5 条红线靠模型判断，仍可能放过错误结论。
3. **单用户、单进程。** 会话存在 `chat_history.json`，没有并发控制。
4. **依赖外部命令行工具。** MinerU 走 `subprocess`，它坏了 PDF 链路就断（可用 PyPDF2 兜底）。
5. **测试只覆盖纯逻辑。** 状态流转和 LLM 链路目前靠手工验证，没有自动化。
6. **reranker 需要自己下载。** 不配也能跑，只是没有精排。

---

## 9. 更新记录

这一版主要修三件事：**能 clone 能跑**、**不再泄露本机信息**、**文档与代码对齐**。

**能跑起来**

* 修 `README` 的 `cd Research_Agent/pythonProject`（仓库根本没有这个子目录）
* `utils/file_handler.py` 不再在 import 期按配置建目录（原来配置是别的机器路径时，页面都渲染不出来）
* `model/factory.py` 改成惰性单例（原来 import 就要求 Key，缺 Key 直接 traceback）
* 所有路径改为相对项目根，`utils/path_tool.py` 修掉 `os.path.join` 丢前缀的坑
* 补 `biopython`（PubMed 检索必需，原来漏登记）、`pypdf`，并给依赖加上限
* `chromadb` 下限抬到 1.0（0.6.x 在 Windows 要 MSVC 编译 hnswlib）
* reranker 变成可选：没配就跳过精排，不再 `raise`

**修功能 bug**

* `get_direct_file_context` 工具原来 100% 失败：同名函数覆盖了 import，且传了不存在的 `mode` 参数
* 新增并统一 `read_downloaded_paper`（README 与 3 个 prompt 原来都引用一个**不存在的工具**，且拼写还有两种版本）
* 绘图回填改成绝对路径（原来写的是 `app/output/...`，`os.path.exists` 恒假，图片永远不显示）
* `Task Planner` 的产出注入 ReAct 上下文（原来算完就扔，白烧一次 LLM）
* 反思结论解析改为归一化匹配（原来硬匹配三种字符串，模型多一个空格就无限打回）
* 反思增加轮数上限，到上限放行并附遗留问题（原来会撞 `GraphRecursionError`）
* 删掉 `graph.py` 里重复的第二个 `__main__` 块、路由里去掉的 `time.sleep(1)`

**隐私**

* `.idea/`、`chat_history.json` 移出版本控制；`.gitignore` 重写（原规则里 `chat_history.json  # 注释` 这种行内注释会让整条规则失效）
* `academic.py` 里硬编码的邮箱改为读 `NCBI_EMAIL`
* `config/rag.yml` 的私有接入点 ID 换成占位符，`reranker` 路径改为空（可选）
* 三份 config 与 `file_handler.py` 里的本机绝对路径全部改成相对路径
* 新增隐私 lint 测试与 `scripts/verify.py` 的自检项

**清理**

* 删除未被任何代码 import 的 vendored 目录 `agent/agent_tools/academic_research/`（约 1800 行死代码）
* 删除 `README_legacy.md`（其中的"代码级硬拦截"等功能描述与实现不符）

> 如果你之前 clone 过，请注意历史已被重写：请重新 `git clone`，不要 `git pull`。

---

## 10. 声明与许可

本项目为个人学习与研究用途。检索到的文献版权归原作者所有，请遵守各数据库的使用条款。

[MIT](LICENSE) © 2026 ChenZY-bot
