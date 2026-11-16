import os
import sys
import re
import shutil
import hashlib
import subprocess
import pandas as pd
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader

# 动态将项目根目录加入 sys.path，确保能够成功导入 utils 和 rag
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from utils.logger_handler import logger
from utils.config_handler import chroma_config
from utils.path_tool import get_abs_path

# ==========================================
# 🛠️ 跨环境配置区
# ==========================================
# 🚨 已经将 magic-pdf.exe 替换为新版的 mineru.exe
# MinerU 可执行文件：优先环境变量，其次 PATH 里找，最后才用默认名。
# 原实现写死了作者本机的绝对路径，换机器直接 FileNotFoundError。
MAGIC_PDF_EXECUTABLE = (
    os.environ.get("MINERU_EXECUTABLE")
    or shutil.which("mineru")
    or "mineru"
)

# 1. 默认兜底输出目录：项目根下的 output/mineru（相对路径，跨平台）
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "mineru")
# 2. 优先从配置读；配置里写的是相对路径，交给 get_abs_path 解析
GLOBAL_OUTPUT_DIR = get_abs_path(chroma_config.get("output_path") or DEFAULT_OUTPUT_DIR)
# 注意：这里**不再**在模块导入期 makedirs。
# 原实现在 import 时就按配置建目录，配置是别的机器的路径时，app.py 连页面都渲染不出来。
# 建目录的时机推迟到真正写文件的时候（见 _ensure_output_dir）。


def _ensure_output_dir() -> str:
    """按需创建 MinerU 输出目录，返回路径。放在这里而不是模块顶层，
    是为了让 `import utils.file_handler` 在任何机器上都不会因权限/盘符问题失败。"""
    os.makedirs(GLOBAL_OUTPUT_DIR, exist_ok=True)
    return GLOBAL_OUTPUT_DIR

def get_file_md5_hex(file_path: str) -> str:           
    """
    【纯只读哈希计算器】
    仅获取文件的md5的十六进制字符串。
    ⚠️ 注意：此函数是一个纯计算函数，绝不会将哈希值写入 md5_records.txt 或任何去重数据库。
    因此，临时直传通道调用此函数生成临时指纹是 100% 安全的，不会影响该文件后续在 RAG 流程中的正式入库。
    """
    if not os.path.exists(file_path):
        logger.error(f"[md5计算]文件 {file_path} 不存在")
        return ""

    if not os.path.isfile(file_path):
        logger.error(f"[md5计算]文件 {file_path} 不是文件")
        return ""

    md5_obj = hashlib.md5()
    chunk_size = 4096                           
    try:
        with open(file_path, "rb") as f:             
            while chunk := f.read(chunk_size):
                md5_obj.update(chunk)
        return md5_obj.hexdigest()
    except Exception as e:
        logger.error(f"[md5计算]计算文件 {file_path} md5失败: {str(e)}")
        return ""


# ==========================================
# ✂️ 配套 MinerU 的智能文档切片函数 (RAG 核心)
# ==========================================
def markdown_splitter(content: str, file_path: str) -> list[Document]:
    """
    智能文档切片：根据 Markdown 标题和内容块切片，保留元数据，专供多模态 BGE / Reranker 使用。
    保持原有逻辑，自动捕获标题层级、图片、公式、表格等多模态标记。
    """
    # 移除一些极其冗长的无意义空行，保持语义紧凑
    content = re.sub(r'\n{3,}', '\n\n', content)
    
    # 使用二级/三级标题切片，辅以字数阈值 (避免切片过大或过小)
    chunks = []
    current_chunk = []
    current_word_count = 0
    max_chunk_size = 1200  # 匹配分块大小阈值
    
    lines = content.split('\n')
    current_headers = {"h1": "", "h2": "", "h3": ""}
    
    for line in lines:
        # 捕获标题层级
        h1_match = re.match(r'^#\s+(.+)$', line)
        h2_match = re.match(r'^##\s+(.+)$', line)
        h3_match = re.match(r'^###\s+(.+)$', line)
        
        if h1_match:
            current_headers["h1"] = h1_match.group(1).strip()
            current_headers["h2"] = ""
            current_headers["h3"] = ""
        elif h2_match:
            current_headers["h2"] = h2_match.group(1).strip()
            current_headers["h3"] = ""
        elif h3_match:
            current_headers["h3"] = h3_match.group(1).strip()
            
        line_len = len(line)
        # 遇到新标题且已有内容达到一定规模，进行主动切分
        if (h1_match or h2_match or h3_match) and current_word_count > 300:
            chunk_text = "\n".join(current_chunk).strip()
            if chunk_text:
                chunks.append((chunk_text, current_headers.copy()))
            current_chunk = [line]
            current_word_count = line_len
        else:
            current_chunk.append(line)
            current_word_count += line_len
            
        # 超出最大字数强制切片
        if current_word_count >= max_chunk_size:
            chunk_text = "\n".join(current_chunk).strip()
            if chunk_text:
                chunks.append((chunk_text, current_headers.copy()))
            current_chunk = []
            current_word_count = 0
            
    # 兜底
    if current_chunk:
        chunk_text = "\n".join(current_chunk).strip()
        if chunk_text:
            chunks.append((chunk_text, current_headers.copy()))
            
    documents = []
    for i, (chunk, headers) in enumerate(chunks):
        # 智能化多模态特征识别
        has_image = 1 if re.search(r'!\[.*?\]\(.*?\)', chunk) else 0
        has_formula = 1 if re.search(r'\$\$.*?\$\$|\$.*?\$', chunk) else 0
        has_table = 1 if "|" in chunk and "-|-" in chunk else 0
        
        doc = Document(
            page_content=chunk,
            metadata={
                "file_type": "pdf",
                "content_type": "text",
                "source": file_path,
                "chunk_index": i,
                "h1": headers["h1"],
                "h2": headers["h2"],
                "h3": headers["h3"],
                "has_image": has_image,
                "has_formula": has_formula,
                "has_table": has_table
            }
        )
        documents.append(doc)
        
    logger.info(f"[智能切片] 向量入库处理：文件 {file_path} 解析切片完毕，共生成 {len(documents)} 个智能分块。")
    return documents


# ==========================================
# ⚙️ 调用 MinerU 的 PDF 高精解析器 (RAG 核心)
# ==========================================
def pdf_loader(file_path: str, password: str = "") -> list[Document]:
    """
    PDF文件加载器 - 调用 MinerU (mineru.exe) 进行高精度公式与排版解析，
    将生成的 Markdown 读取出来并进行文档自动切片。
    此函数直接提供给 vector_store.py 调用，支撑 data_ingestion.py 自动化脚本运行。
    """
    if not os.path.exists(file_path):
        logger.error(f"[PDF加载]文件 {file_path} 不存在")
        return []
    
    # 1. 按需建立输出目录（不在 import 期做）
    try:
        _ensure_output_dir()
    except OSError as exc:
        logger.error(f"[PDF加载] 输出目录不可写: {GLOBAL_OUTPUT_DIR}（{exc}）")
        return []

    # 构建执行命令
    cmd = [MAGIC_PDF_EXECUTABLE, "-p", file_path, "-o", GLOBAL_OUTPUT_DIR, "-b", "pipeline"]
    logger.info(f"[PDF加载] 正在调用 MinerU 解析 PDF: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",errors="ignore")
        if result.returncode != 0:
            logger.error(f"[PDF加载] MinerU 命令行执行失败，错误信息: {result.stderr}")
            return []
    except Exception as e:
        logger.error(f"[PDF加载] 调用 MinerU 运行命令出现异常: {str(e)}")
        return []
        
    # 2. 定位生成的 Markdown 结果
    file_name_without_ext = os.path.splitext(os.path.basename(file_path))[0]
    parsed_folder = os.path.join(GLOBAL_OUTPUT_DIR, file_name_without_ext)
    
    if not os.path.exists(parsed_folder):
        logger.warning(f"[PDF加载] 未找到默认 MinerU 文件夹: {parsed_folder}，尝试进行模糊检索...")
        possible_folders = [
            os.path.join(GLOBAL_OUTPUT_DIR, f) for f in os.listdir(GLOBAL_OUTPUT_DIR) 
            if os.path.isdir(os.path.join(GLOBAL_OUTPUT_DIR, f)) and file_name_without_ext in f
        ]
        if possible_folders:
            parsed_folder = possible_folders[0]
        else:
            logger.error(f"[PDF加载] 在 {GLOBAL_OUTPUT_DIR} 下未查找到任何 MinerU 渲染输出。")
            return []
            
    md_file_path = None
    for root, dirs, files in os.walk(parsed_folder):
        for file in files:
            if file.endswith(".md"):
                md_file_path = os.path.join(root, file)
                break
    
    if not md_file_path or not os.path.exists(md_file_path):
        logger.error(f"[PDF加载] 未能在输出路径找到对应的 Markdown 文件。")
        return []
        
    # 3. 读取内容并进行分块
    try:
        with open(md_file_path, "r", encoding="utf-8") as f:
            md_content = f.read()
    except Exception as e:
        logger.error(f"[PDF加载] 读取解析后的 Markdown 失败: {str(e)}")
        return []
        
    # 路由至智能切片器
    return markdown_splitter(md_content, file_path)


# ==========================================
# 📊 前端直传文件快速分析与上下文生成工具 (直通模式)
# ==========================================
def get_direct_file_context(file_path: str, max_pdf_pages: int = 15) -> dict:
    """
    【直通模式解析器】
    不经过 RAG 库，直接提取直传文件中的核心信息或生成结构预览。
    ⚠️ 核心安全设计：此流程下仅读取数据、解析文字，绝不调用任何 MD5 排重数据库写入。
    """
    result = {
        "text_content": "",
        "preview_df": None,
        "prompt_info": "",
        "file_type": ""
    }
    
    if not os.path.exists(file_path):
        logger.error(f"[直连解析] 文件不存在: {file_path}")
        return result

    file_ext = os.path.splitext(file_path)[1].lower()
    result["file_type"] = file_ext

    try:
        # 1. 处理 PDF 文件 (采用只读 pdfplumber 快速提取)
        if file_ext == ".pdf":
            try:
                import pdfplumber
                text_content = ""
                with pdfplumber.open(file_path) as pdf:
                    pages_to_extract = min(len(pdf.pages), max_pdf_pages)
                    for i in range(pages_to_extract):
                        page = pdf.pages[i]
                        extracted = page.extract_text()
                        if extracted:
                            text_content += f"--- 第 {i+1} 页 ---\n{extracted}\n"
                
                if len(pdf.pages) > max_pdf_pages:
                    text_content += f"\n(提示：由于文献篇幅过长，系统自动截取了前 {max_pdf_pages} 页进行阅读...)\n"
                
                result["text_content"] = text_content
                result["prompt_info"] = (
                    f"【系统已挂载 PDF 文献】\n"
                    f"- 文献路径: `{file_path}`\n"
                    f"- 提取页数: {pages_to_extract} 页\n"
                    f"- 全文摘要/内容详情已被注入上下文，你可以直接对其内容进行分析与总结，无需再次检索。\n"
                )
            except ImportError:
                result["prompt_info"] = f"【系统提示】检测到 PDF，但本地未安装 `pdfplumber`，无法直接阅读。请在后台终端运行 `pip install pdfplumber`。"
                logger.warning("[直连解析] 未检测到 pdfplumber 依赖。")

        # 2. 处理 CSV 数据集 (只读预览，不影响 RAG)
        elif file_ext == ".csv":
            try:
                df = pd.read_csv(file_path, nrows=5)
            except UnicodeDecodeError:
                df = pd.read_csv(file_path, nrows=5, encoding="gbk")
            
            preview_df = pd.read_csv(file_path, nrows=100) if os.path.getsize(file_path) < 50 * 1024 * 1024 else df
            result["preview_df"] = preview_df
            
            columns = df.columns.tolist()
            preview_md = df.head(3).to_markdown()
            
            result["prompt_info"] = (
                f"【系统已挂载 CSV 数据集】\n"
                f"- 文件绝对路径: `{file_path}` (当需要运行代码时，请直接读取此绝对路径)\n"
                f"- 数据列名: {columns}\n"
                f"- 数据样本 (前3行预览):\n{preview_md}\n"
                f"请随时根据用户的具体指令（如自主分析、复现试验等），利用 `execute_python_code` 生成 Python 代码并加载此数据集完成分析任务。\n"
            )

        # 3. 处理 Excel 数据集 (只读预览，不影响 RAG)
        elif file_ext in [".xlsx", ".xls"]:
            excel_file = pd.ExcelFile(file_path)
            sheet_names = excel_file.sheet_names
            df = pd.read_excel(file_path, sheet_name=sheet_names[0], nrows=5)
            
            preview_df = pd.read_excel(file_path, sheet_name=sheet_names[0], nrows=100)
            result["preview_df"] = preview_df
            
            columns = df.columns.tolist()
            preview_md = df.head(3).to_markdown()
            
            result["prompt_info"] = (
                f"【系统已挂载 Excel 数据集】\n"
                f"- 文件绝对路径: `{file_path}`\n"
                f"- 默认工作表 (Sheet): `{sheet_names[0]}` (包含 Sheets: {sheet_names})\n"
                f"- 数据列名: {columns}\n"
                f"- 数据样本 (前3行预览):\n{preview_md}\n"
                f"请使用 `execute_python_code` 处理数据，加载代码为：`pd.read_excel(r'{file_path}', sheet_name='{sheet_names[0]}')`。\n"
            )

        # 4. 处理 纯文本文件 (TXT)
        elif file_ext == ".txt":
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text_content = f.read(5000)
            result["text_content"] = text_content
            result["prompt_info"] = f"【系统已挂载 文本文件】\n- 路径: `{file_path}`\n- 部分文本预览:\n{text_content}...\n"

    except Exception as e:
        logger.error(f"[直连解析] 解析文件 {file_path} 异常: {str(e)}")
        result["prompt_info"] = f"【系统提示】直传文件解析失败，原因: {str(e)}"
        
    return result


# ==========================================
# 🗂️ 结构化数据加载器 (向下兼容)
# ==========================================
def xlsx_loader(file_path: str, password: str = "") -> list[Document]:
    """Excel文件加载器"""
    try:
        excel_file = pd.ExcelFile(file_path)
        documents = []
        for sheet_name in excel_file.sheet_names:
            df = pd.read_excel(file_path, sheet_name=sheet_name)
            for i, row in df.iterrows():
                content = f"Sheet {sheet_name}, Row {i}:\n" + row.to_string()
                document = Document(
                    page_content=content,
                    metadata={
                        "file_type": "xlsx",
                        "content_type": "structured",
                        "source": file_path,
                        "sheet_name": sheet_name,
                        "row_index": i,
                        "columns": list(df.columns)
                    }
                )
                documents.append(document)
        return documents
    except Exception as e:
        logger.error(f"[XLSX加载]文件 {file_path} 加载失败: {str(e)}")
        return []

def txt_loader(file_path: str, password: str = "") -> list[Document]:           
    return TextLoader(file_path, password=password, encoding="utf-8").load()

def csv_loader(file_path: str, password: str = "") -> list[Document]:           
    """CSV文件加载器 - 使用Pandas处理"""
    try:
        df = pd.read_csv(file_path)
        documents = []
        for i, row in df.iterrows():
            content = f"Row {i}:\n" + row.to_string()
            document = Document(
                page_content=content,
                metadata={
                    "file_type": "csv",
                    "content_type": "structured",
                    "source": file_path,
                    "row_index": i,
                    "columns": list(df.columns)
                }
            )
            documents.append(document)
        return documents
    except Exception as e:
        logger.error(f"[CSV加载]文件 {file_path} 加载失败: {str(e)}")
        return []