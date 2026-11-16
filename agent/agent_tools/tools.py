import sys
import os
from langchain_core.tools import tool

#修复处：因为文件多进了一级目录(agent_tools)，需要多加一个 dirname 才能指向 pythonProject 根目录
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from langchain_core.tools import tool

from rag.rag_service import RagService
from utils.logger_handler import logger
from agent.agent_tools.excute_python_code import PythonSessionSandbox
from agent.agent_tools.academic import search_arxiv, search_pubmed, search_semantic, format_text, download_pdf, Source
# 注意：这里必须 import 模块而不是函数。
# 原实现 `from utils.file_handler import get_direct_file_context`，下面又用 @tool
# 定义了同名函数，全局名被覆盖，函数体里再调用 `get_direct_file_context(...)`
# 解析到的是 StructuredTool 对象本身 —— 这个工具 100% 抛 TypeError。
from utils import file_handler

# 使用单例模式缓存 RagSummarizeService 实例，避免大模型多次调用工具时重复加载 Reranker 模型
_rag_service_instance = None

def get_rag_service():
    global _rag_service_instance
    if _rag_service_instance is None:
        _rag_service_instance = RagService()
    return _rag_service_instance

@tool
def retrieve_research_papers(query: str) -> str:
    """
    核心科研文献检索工具 (Research Retrieval Tool)。
    【功能】：当需要查找科研论文的内容、定义、公式、图表数据或具体指标时，必须调用此工具。
    【输入参数】：query (str) - 针对所需的具体信息构造的搜索词（例如："全局最小方差投资组合", "LS类GMV组合 表现 图表"）。如果一次没查到，请变换关键词多次调用。
    【输出】：包含相关文献段落、图表本地绝对路径和参考来源的综合观察结果 (Observation)。
    """
    logger.info(f"--- [Tool Executor] 大模型主动调用检索工具，搜索词: '{query}' ---")
    
    try:
        rag_service = get_rag_service()
        # 调用 RAG 服务获取 Document 列表
        docs = rag_service.retrieve_docs(query)
        
        if not docs:
            logger.warning(f"--- [Tool Executor] 未能检索到结果 ---")
            return f"未能检索到与 '{query}' 相关的文献或数据，请尝试简化或更换其他专业术语（关键词）重新检索。"
        
        # 将检索结果拼装成大模型可读的“观察 (Observation)”字符串
        observation = f"以下是基于关键词 '{query}' 检索到的可靠文献参考资料：\n\n"
        
        for i, doc in enumerate(docs):
            meta = doc.metadata
            paper_title = meta.get('paper_title', meta.get('source_file', '未知文献'))
            year = meta.get('year', '未知年份')
            has_table = meta.get('has_table', False)
            images = meta.get('images', [])
            
            observation += f"### [参考资料 {i+1}] (文献: {paper_title}, 年份: {year})\n"
            observation += f"【正文内容】: {doc.page_content}\n"
            
            # 把图片和表格状态明文告诉大模型，激发图文渲染规则
            if has_table:
                observation += ">> [系统提示]: 上述正文中包含 Markdown 表格数据。\n"
            
            if images:
                # 兼容字符串或列表格式的 images
                if isinstance(images, str):
                    images_list = [img.strip() for img in images.split(',') if img.strip()]
                else:
                    images_list = images
                    
                if images_list:
                    observation += f">> [系统提示]: 上述正文关联了原始图表，请在最终报告中直接使用 Markdown 语法渲染以下绝对路径: {images_list}\n"
            
            observation += "-" * 50 + "\n"
            
        logger.info(f"--- [Tool Executor] 成功向大模型返回 {len(docs)} 条参考资料。 ---")
        return observation
        
    except Exception as e:
        logger.error(f"--- [Tool Executor] 检索工具执行异常: {e} ---")
        return f"检索出错: {str(e)}。系统异常，请告知用户稍后重试。"





# 初始化全局单实例沙箱，保障在 LangGraph 循环会话中变量连续不丢失
global_sandbox = PythonSessionSandbox()

@tool
def execute_python_code(code: str) -> str:
    """
    Python 代码交互沙箱。用于进行统计分析、读取 CSV/Excel 数据、画图（支持 Matplotlib/Seaborn）、运行算法复现。
    参数:
    - code (str): 待执行的纯 Python 代码。
    
    注意事项:
    1. 环境具有状态记忆。前一步定义的变量（如 df）下一步可直接访问。
    2. 绘图代码（如 `plt.plot()`）执行后会自动截获并生成前端图片，你只需调用绘图方法即可，无需手动 `plt.savefig()`。
    3. 必须通过 `print()` 语句才能观察计算结果或打印数据状态。
    """
    return global_sandbox.run_code(code)


# ============================================================================
# 新增的两个外部学术辅助工具
# ============================================================================
@tool
def search_external_academic_papers(query: str, source: str = "arxiv", max_results: int = 3) -> str:
    """
    全网外部学术文献检索工具 (External Academic Search)。
    【功能】：当本地知识库查不到文献，或明确需要“搜索全网最新论文”时调用。
    【输入参数】：
    - query (str): 英文搜索关键词。
    - source (str): 检索来源。可选: "arxiv" (计算机/物理/数学), "pubmed" (生物/医疗), "semantic" (跨学科/引文分析)。
    - max_results (int): 返回数量，默认为 3。
    【输出】：返回相关论文信息。如果某论文包含 'PDF Download URL' 字段，说明该论文可以被下载。
    """
    logger.info(f"--- [Tool Executor] 外部文献检索 | 来源: {source} | 关键词: '{query}' ---")
    
    try:
        if source.lower() == "arxiv":
            papers = search_arxiv(query=query, max_results=max_results)
            src_enum = Source.ARXIV
        elif source.lower() == "pubmed":
            papers = search_pubmed(query=query, max_results=max_results)
            src_enum = Source.PUBMED
        elif source.lower() == "semantic":
            papers = search_semantic(query=query, max_results=max_results)
            src_enum = Source.SEMANTIC
        else:
            return f"不支持的检索源: {source}。请使用 arxiv, pubmed 或 semantic。"

        if not papers:
            return f"在 {source} 中未检索到与 '{query}' 相关的文献，请更换关键词重试。"

        return format_text(papers, src_enum)
        
    except Exception as e:
        logger.error(f"--- 外部检索异常: {e} ---")
        return f"检索外部文献库发生错误: {str(e)}"

@tool
def download_external_paper(pdf_url: str, paper_title: str) -> str:
    """
    外部文献 PDF 下载工具 (Academic Paper Downloader)。
    【功能】：当你在 search_external_academic_papers 中看到某篇你需要的论文提供了 PDF URL 时，调用此工具将其下载到本地。
    【输入参数】：
    - pdf_url (str): 必须是准确的下载链接 (例如 http://arxiv.org/pdf/xxx)。
    - paper_title (str): 论文标题 (用于生成本地文件名)。
    【输出】：返回下载成功的本地绝对路径！拿到该绝对路径后，你可以编写 Python 代码并调用 execute_python_code 去读取、解析这个本地 PDF。
    """
    logger.info(f"--- [Tool Executor] 触发 PDF 下载 | 标题: {paper_title} ---")
    try:
        local_path = download_pdf(pdf_url=pdf_url, title=paper_title)
        logger.info(f"--- 下载成功: {local_path} ---")
        return f"成功！PDF 已下载到本地绝对路径: {local_path}\n(你可以编写代码，如使用 PyPDF2 或 pdfplumber 读取此文件)"
    except Exception as e:
        logger.error(f"--- 下载失败: {e} ---")
        return f"下载失败: {str(e)}。可能是该链接需要权限或网络超时。"



@tool
def get_direct_file_context(file_path: str) -> str:
    """
    直接读取文件内容工具 (Direct File Reader)。
    【功能】：当你需要直接读取本地文件内容时调用。
    【输入参数】：
    - file_path (str): 文件路径。
    【输出】：返回文件内容。
    """
    logger.info(f"--- [Tool Executor] 直接读取文件内容 | 路径: {file_path} ---")
    try:
        # 走 file_handler 里的真实实现（签名是 (file_path, max_pdf_pages=15)）
        context = file_handler.get_direct_file_context(file_path)

        if context and "text_content" in context:
            text_content = context["text_content"]
            logger.info("--- [Tool Executor] 文献直读成功！ ---")
            # 截断以防止爆大模型 Token，15000 字对于读懂核心参数和结论已经足够
            return f"文献内容解析成功 (截取核心前15000字): \n\n{text_content[:15000]}"
        return "解析失败或内容为空。你可以尝试调用 execute_python_code 写代码用备用方案解析。"
    except Exception as e:
        logger.error(f"--- 文献直读失败: {e} ---")
        return f"读取解析文件失败: {str(e)}。请尝试使用 execute_python_code 编写 PyPDF2 代码解析。"


@tool
def read_downloaded_paper(file_path: str) -> str:
    """
    已下载文献一键直读 (MinerU PDF Parser)。
    【功能】：把 download_external_paper 下载到本地的 PDF 用 MinerU 解析成 Markdown 文本。
    【什么时候用】：下载完论文后，想读它的版面结构和公式时优先用这个，
    而不是自己写 PyPDF2 代码——自己解析会丢版面、公式和表格。
    【输入参数】：
    - file_path (str): download_external_paper 返回的本地绝对路径。
    【输出】：解析出的正文（截取前 15000 字）与图表路径。
    """
    logger.info(f"--- [Tool Executor] MinerU 直读文献 | 路径: {file_path} ---")
    try:
        if not os.path.exists(file_path):
            return f"文件不存在：{file_path}。请先调用 download_external_paper 下载。"

        docs = file_handler.pdf_loader(file_path)
        text = "\n\n".join(getattr(d, "page_content", "") for d in docs).strip()
        if not text:
            return "MinerU 没有解析出文字。可以改用 execute_python_code + PyPDF2 兜底。"
        return f"文献解析成功（MinerU，截取前 15000 字）：\n\n{text[:15000]}"
    except FileNotFoundError as e:
        logger.error(f"--- MinerU 不可用: {e} ---")
        return (
            "MinerU 未安装或路径未配置。\n"
            "处理办法：pip install mineru，或在 .env 里设置 MINERU_EXECUTABLE 指向可执行文件。\n"
            "临时方案：改用 execute_python_code 写 PyPDF2 代码解析。"
        )
    except Exception as e:
        logger.error(f"--- MinerU 解析失败: {e} ---")
        return f"MinerU 解析失败：{e}。可改用 execute_python_code + PyPDF2 兜底。"