"""
Academic Research Hub - Multi-Source Academic Paper Search

Search and retrieve academic papers from arXiv, PubMed, Semantic Scholar, and more.
Download PDFs, extract citations, and generate bibliographies.

Requires: pip install arxiv scholarly pubmed-parser semanticscholar requests
"""

import json
import sys
import os
import re
import requests
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
from enum import Enum
from utils.config_handler import load_chroma_config
from utils.logger_handler import logger

# Import handlers
try:
    import arxiv
except ImportError:
    arxiv = None
    logger.warning("arxiv 模块未安装，无法使用 arXiv 搜索。")

try:
    from semanticscholar import SemanticScholar
except ImportError:
    SemanticScholar = None
    logger.warning("semanticscholar 模块未安装，无法使用 Semantic Scholar 搜索。")

try:
    from Bio import Entrez
except ImportError:
    Entrez = None
    logger.warning("Entrez 模块未安装，无法使用 PubMed 搜索。")


class Source(Enum):
    """Available research sources"""
    ARXIV = "arxiv"
    PUBMED = "pubmed"
    SEMANTIC = "semantic"

# ============================================================================
# 新增：通用 PDF 下载核心函数
# ============================================================================
def download_pdf(pdf_url: str, title: str) -> str:
    """
    通用 PDF 下载器
    返回: 下载后的本地绝对路径
    """
    if not pdf_url:
        logger.error("PDF 下载失败:传入的URL为空。")
        raise ValueError("PDF URL 不能为空。")
    
    # 获取当前项目根目录，将 downloads 文件夹建在项目根目录下
    config = load_chroma_config()
    output_path = Path(config.get("data_path_article", "downloads"))
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 清理标题，使其成为合法的文件名
    clean_title = re.sub(r'[^\w\s-]', '', title).strip().replace(' ', '_')
    filename = f"{clean_title[:50]}.pdf"  # 限制文件名长度
    filepath = output_path / filename

    logger.info(f"[学术下载] 准备下载 PDF | 标题: '{clean_title[:30]}...' | 保存至: {filepath}")
    
       
    try:
        # 伪装成浏览器，防止部分学术网站拒绝 Python requests
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(pdf_url, headers=headers, timeout=30)
        response.raise_for_status()
        
        with open(filepath, "wb") as f:
            f.write(response.content)

        logger.info(f"[学术下载] PDF 下载成功！文件大小: {len(response.content) / 1024:.2f} KB")    
        return str(filepath.absolute())
    except requests.exceptions.RequestException as req_e:
        logger.error(f"[学术下载] 网络请求失败 URL: {pdf_url} | 错误: {req_e}")
        raise Exception(f"网络请求失败: {str(req_e)}")
    except Exception as e:
        logger.error(f"[学术下载] 文件保存或未知异常: {e}")
        raise Exception(f"下载失败: {str(e)}")

class OutputFormat(Enum):
    """Available output formats"""
    TEXT = "text"
    JSON = "json"
    BIBTEX = "bibtex"
    RIS = "ris"
    MARKDOWN = "markdown"


def check_dependencies(source: Source):
    """Check if required dependencies are installed"""
    if source == Source.ARXIV and arxiv is None:
        print("Error: arxiv library not installed", file=sys.stderr)
        print("Install with: pip install arxiv", file=sys.stderr)
        sys.exit(1)
    
    if source == Source.SEMANTIC and SemanticScholar is None:
        print("Error: semanticscholar library not installed", file=sys.stderr)
        print("Install with: pip install semanticscholar", file=sys.stderr)
        sys.exit(1)
    
    if source == Source.PUBMED and Entrez is None:
        print("Error: biopython library not installed", file=sys.stderr)
        print("Install with: pip install biopython", file=sys.stderr)
        sys.exit(1)


# ============================================================================
# arXiv Search Functions
# ============================================================================

def search_arxiv(
    query: str,
    max_results: int = 10,
    category: Optional[str] = None,
    author: Optional[str] = None,
    year: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    sort_by: str = "relevance"
) -> List[Dict[str, Any]]:
    """Search arXiv repository"""
    
    logger.info(f"[arXiv 检索] 正在检索关键词: '{query}' | 期望返回: {max_results} 篇")
    
    # Build query
    search_query = query
    
    if category:
        search_query = f"cat:{category} AND {query}"
    
    if author:
        search_query = f"{search_query} AND au:{author}"
    
    # Determine sort order
    sort_order = arxiv.SortCriterion.Relevance
    if sort_by == "date":
        sort_order = arxiv.SortCriterion.SubmittedDate
    
    try:
        search = arxiv.Search(
            query=search_query,
            max_results=max_results,
            sort_by=sort_order
        )
        client = arxiv.Client(page_size=max(3, max_results), delay_seconds=3, num_retries=3)
        
        results = []
        for paper in client.results(search):
            # Filter by date if specified
            pub_date = paper.published.date()
            
            if year and pub_date.year != year:
                continue
            
            if start_date:
                start = datetime.strptime(start_date, "%Y-%m-%d").date()
                if pub_date < start:
                    continue
            
            if end_date:
                end = datetime.strptime(end_date, "%Y-%m-%d").date()
                if pub_date > end:
                    continue
            
            results.append({
                "title": paper.title,
                "authors": [author.name for author in paper.authors],
                "published": paper.published.strftime("%Y-%m-%d"),
                "updated": paper.updated.strftime("%Y-%m-%d"),
                "arxiv_id": paper.entry_id.split("/")[-1],
                "categories": paper.categories,
                "abstract": paper.summary,
                "pdf_url": paper.pdf_url,
                "doi": paper.doi,
                "primary_category": paper.primary_category,
                "comment": paper.comment,
                "journal_ref": paper.journal_ref
            })
        logger.info(f"[arXiv 检索] 成功获取 {len(results)} 篇论文。")
        return results
    except arxiv.HTTPError as http_e:
        logger.error(f"[arXiv 检索] HTTP 429 请求超限: {http_e}")
        raise Exception("arXiv 服务器拒绝了请求 (请求太快)，请稍等一分钟。")
    except Exception as e:
        logger.error(f"[arXiv 检索] 执行异常: {e}")
        return []


# ============================================================================
# PubMed Search Functions
# ============================================================================

def search_pubmed(
    query: str,
    max_results: int = 10,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    publication_type: Optional[str] = None,
    author: Optional[str] = None,
    email: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Search PubMed database"""
    # NCBI 要求带联系邮箱：从环境变量读，不写死在代码里（原实现硬编码了作者本人邮箱）
    email = email or os.environ.get("NCBI_EMAIL", "")
    if Entrez is None:
        logger.error("[PubMed] 未安装 biopython，无法检索。请执行 pip install biopython")
        return []
    if not email:
        logger.warning("[PubMed] 未配置 NCBI_EMAIL，NCBI 可能限流或拒绝请求。请在 .env 里加一行 NCBI_EMAIL=you@example.com")

    # Set email for Entrez (required by NCBI)
    Entrez.email = email
    
    # Build query
    search_query = query
    
    if publication_type:
        search_query = f"{search_query} AND {publication_type}[Publication Type]"
    
    if author:
        search_query = f"{search_query} AND {author}[Author]"
    
    # Add date range
    date_filter = ""
    if start_date and end_date:
        date_filter = f"{start_date}:{end_date}[Date - Publication]"
    elif start_date:
        date_filter = f"{start_date}:3000[Date - Publication]"
    elif end_date:
        date_filter = f"1900:{end_date}[Date - Publication]"
    
    if date_filter:
        search_query = f"{search_query} AND {date_filter}"
    
    try:
        # Search for PMIDs
        handle = Entrez.esearch(db="pubmed", term=search_query, retmax=max_results)
        record = Entrez.read(handle)
        handle.close()
        
        pmids = record["IdList"]
        
        if not pmids:
            logger.info(f"[PubMed 检索] 未找到与 '{query}' 相关的 PMIDs。")
            return []
        
        # Fetch details
        handle = Entrez.efetch(db="pubmed", id=pmids, rettype="medline", retmode="text")
        records = handle.read()
        handle.close()
        
        logger.info(f"[PubMed 检索] 找到 PMIDs: {pmids}, 正在拉取详细信息...")
        # Parse results (simplified - would need proper MEDLINE parser)
        results = []
        for pmid in pmids:
            # Fetch individual record in XML for easier parsing
            handle = Entrez.efetch(db="pubmed", id=pmid, rettype="abstract", retmode="xml")
            record = Entrez.read(handle)
            handle.close()
            
            article = record["PubmedArticle"][0]["MedlineCitation"]["Article"]
            
            # Extract authors
            authors = []
            if "AuthorList" in article:
                for author in article["AuthorList"]:
                    if "LastName" in author and "Initials" in author:
                        authors.append(f"{author['LastName']} {author['Initials']}")
            
            # Extract abstract
            abstract = ""
            if "Abstract" in article and "AbstractText" in article["Abstract"]:
                abstract = " ".join(str(text) for text in article["Abstract"]["AbstractText"])
            
            # Extract publication date
            pub_date = ""
            if "Journal" in article and "JournalIssue" in article["Journal"]:
                issue = article["Journal"]["JournalIssue"]
                if "PubDate" in issue:
                    date = issue["PubDate"]
                    year = date.get("Year", "")
                    month = date.get("Month", "")
                    day = date.get("Day", "")
                    pub_date = f"{year}-{month}-{day}".strip("-")
            
            # Extract DOI
            doi = ""
            if "ELocationID" in article:
                for eid in article["ELocationID"]:
                    if eid.attributes.get("EIdType") == "doi":
                        doi = str(eid)
            
            results.append({
                "title": str(article.get("ArticleTitle", "No title")),
                "authors": authors,
                "journal": str(article.get("Journal", {}).get("Title", "")),
                "published": pub_date,
                "pmid": pmid,
                "doi": doi,
                "abstract": abstract,
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            })
        logger.info(f"[PubMed 检索] 成功获取 {len(results)} 篇论文详情。")
        return results
    
    except Exception as e:
        logger.error(f"[PubMed 检索] 执行异常: {e}")
        return []


# ============================================================================
# Semantic Scholar Search Functions
# ============================================================================

def search_semantic(
    query: str,
    max_results: int = 10,
    year: Optional[int] = None,
    min_citations: Optional[int] = None,
    author: Optional[str] = None,
    sort_by: str = "relevance"
) -> List[Dict[str, Any]]:
    """Search Semantic Scholar"""
    
    logger.info(f"[Semantic 检索] 正在检索 Semantic Scholar: '{query}'")

    try:
        # 直接调用官方 REST API，获取核心字段
        url = "https://api.semanticscholar.org/graph/v1/paper/search"
        params = {
            "query": query,
            "limit": max_results * 2, # 多请求几条用于过滤
            "fields": "title,authors,year,citationCount,abstract,url,openAccessPdf"
        }
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, params=params, headers=headers, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        papers = []
        for item in data.get("data", []):
            pub_year = item.get("year")
            if year and pub_year != year:
                continue
                
            citations = item.get("citationCount") or 0
            if min_citations and citations < min_citations:
                continue
            
            # 【绝对安全】的作者字段提取方式
            authors_list = item.get("authors") or []
            safe_authors = []
            if authors_list:
                for a in authors_list:
                    if hasattr(a, 'name'):
                        safe_authors.append(a.name)
                    elif isinstance(a, dict) and 'name' in a:
                        safe_authors.append(a['name'])
                    elif isinstance(a, str):
                        safe_authors.append(a)
                    else:
                        safe_authors.append(str(a))

            if author and safe_authors:
                if not any(author.lower() in a.lower() for a in safe_authors):
                    continue
            
            # 提取外部ID字典
            external_ids = item.get("externalIds") or {}
            
            papers.append({
                "title": item.get("title") or "No Title",
                "authors": safe_authors,
                "published": str(pub_year) if pub_year else "Unknown",
                "paper_id": item.get("paperId"),
                "citations": citations,
                "influential_citations": item.get("influentialCitationCount") or 0,
                # 【修正1】原生 API 的 fieldsOfStudy 已经是纯字符串列表了，千万别加 .name
                "fields": item.get("fieldsOfStudy") or [], 
                "abstract": item.get("abstract") or "",
                # 【修正2】DOI 和 ArXiv 必须从 externalIds 字典里去拿
                "doi": external_ids.get("DOI") or "",
                "arxiv_id": external_ids.get("ArXiv"),
                "url": item.get("url") or f"https://www.semanticscholar.org/paper/{item.get('paperId')}",
                "pdf_url": item.get("openAccessPdf", {}).get("url") if item.get("openAccessPdf") else None
            })
        
        # Sort results
        if sort_by == "citations":
            papers.sort(key=lambda p: p["citations"], reverse=True)
        elif sort_by == "date":
            papers.sort(key=lambda p: p["published"], reverse=True)
        logger.info(f"[Semantic 检索] 成功获取 {len(papers)} 篇论文详情。")
        return papers[:max_results]
    
    except Exception as e:
        logger.error(f"[Semantic 检索] 执行异常: {e}")
        return []


# ============================================================================
# Output Formatting Functions
# ============================================================================

def format_text(papers: List[Dict[str, Any]], source: Source) -> str:
    """Format results as plain text"""
    if not papers:
        logger.warning(f"[{source.value} 检索] 格式化警告：结果列表为空。")
        return "No results found."
    
    lines = [f"Search Results: {len(papers)} papers found\n"]
    
    for i, paper in enumerate(papers, 1):
        lines.append(f"\n{i}. {paper['title']}")
        
        if "authors" in paper:
            authors = ", ".join(paper["authors"][:5])
            if len(paper["authors"]) > 5:
                authors += " et al."
            lines.append(f"   Authors: {authors}")
        
        if "published" in paper:
            lines.append(f"   Published: {paper['published']}")
        
        if source == Source.ARXIV:
            lines.append(f"   arXiv ID: {paper.get('arxiv_id', 'N/A')}")
            lines.append(f"   Categories: {', '.join(paper.get('categories', []))}")
        
        elif source == Source.PUBMED:
            lines.append(f"   Journal: {paper.get('journal', 'N/A')}")
            lines.append(f"   PMID: {paper.get('pmid', 'N/A')}")
            if paper.get('doi'):
                lines.append(f"   DOI: {paper['doi']}")
        
        elif source == Source.SEMANTIC:
            lines.append(f"   Paper ID: {paper.get('paper_id', 'N/A')}")
            lines.append(f"   Citations: {paper.get('citations', 0)}")
            if paper.get('fields'):
                lines.append(f"   Fields: {', '.join(paper['fields'])}")
        
        if "abstract" in paper and paper["abstract"]:
            abstract = paper["abstract"][:300]
            if len(paper["abstract"]) > 300:
                abstract += "..."
            lines.append(f"   Abstract: {abstract}")
        
        # Add URLs
        if "pdf_url" in paper and paper["pdf_url"]:
            lines.append(f"   PDF: {paper['pdf_url']}")
        if "url" in paper:
            lines.append(f"   URL: {paper['url']}")
    
    return "\n".join(lines)


def format_json_output(papers: List[Dict[str, Any]]) -> str:
    """Format results as JSON"""
    return json.dumps(papers, indent=2, ensure_ascii=False)


def format_bibtex(papers: List[Dict[str, Any]], source: Source) -> str:
    """Format results as BibTeX"""
    entries = []
    
    for paper in papers:
        # Generate citation key
        first_author = paper.get("authors", ["Unknown"])[0].split()[-1].lower()
        year = paper.get("published", "0000")[:4]
        title_word = paper.get("title", "").split()[0].lower()
        key = f"{first_author}{year}{title_word}"
        
        # Build entry
        entry = f"@article{{{key},\n"
        entry += f"  title={{{paper.get('title', 'No title')}}},\n"
        
        if paper.get("authors"):
            authors = " and ".join(paper["authors"])
            entry += f"  author={{{authors}}},\n"
        
        entry += f"  year={{{year}}},\n"
        
        if source == Source.ARXIV:
            entry += f"  journal={{arXiv preprint}},\n"
            if paper.get("arxiv_id"):
                entry += f"  volume={{arXiv:{paper['arxiv_id']}}},\n"
        
        elif source == Source.PUBMED:
            if paper.get("journal"):
                entry += f"  journal={{{paper['journal']}}},\n"
            if paper.get("pmid"):
                entry += f"  note={{PMID: {paper['pmid']}}},\n"
        
        if paper.get("doi"):
            entry += f"  doi={{{paper['doi']}}},\n"
        
        if paper.get("url"):
            entry += f"  url={{{paper['url']}}},\n"
        
        entry = entry.rstrip(",\n") + "\n}\n"
        entries.append(entry)
    
    return "\n".join(entries)


def format_ris(papers: List[Dict[str, Any]], source: Source) -> str:
    """Format results as RIS"""
    entries = []
    
    for paper in papers:
        entry = "TY  - JOUR\n"
        entry += f"TI  - {paper.get('title', 'No title')}\n"
        
        for author in paper.get("authors", []):
            entry += f"AU  - {author}\n"
        
        year = paper.get("published", "0000")[:4]
        entry += f"PY  - {year}\n"
        
        if paper.get("published"):
            entry += f"DA  - {paper['published']}\n"
        
        if source == Source.ARXIV:
            entry += "JO  - arXiv preprint\n"
            if paper.get("arxiv_id"):
                entry += f"VL  - arXiv:{paper['arxiv_id']}\n"
        
        elif source == Source.PUBMED:
            if paper.get("journal"):
                entry += f"JO  - {paper['journal']}\n"
        
        if paper.get("doi"):
            entry += f"DO  - {paper['doi']}\n"
        
        if paper.get("abstract"):
            entry += f"AB  - {paper['abstract']}\n"
        
        if paper.get("url"):
            entry += f"UR  - {paper['url']}\n"
        
        entry += "ER  -\n\n"
        entries.append(entry)
    
    return "".join(entries)


def format_markdown(papers: List[Dict[str, Any]], source: Source) -> str:
    """Format results as Markdown"""
    if not papers:
        return "# Search Results\n\nNo results found."
    
    lines = [f"# Search Results: {len(papers)} papers found\n"]
    
    for i, paper in enumerate(papers, 1):
        lines.append(f"\n## {i}. {paper['title']}\n")
        
        if paper.get("authors"):
            authors = ", ".join(paper["authors"][:5])
            if len(paper["authors"]) > 5:
                authors += " et al."
            lines.append(f"**Authors:** {authors}\n")
        
        if paper.get("published"):
            lines.append(f"**Published:** {paper['published']}\n")
        
        if source == Source.ARXIV:
            lines.append(f"**arXiv ID:** {paper.get('arxiv_id', 'N/A')}\n")
            lines.append(f"**Categories:** {', '.join(paper.get('categories', []))}\n")
        
        elif source == Source.PUBMED:
            lines.append(f"**Journal:** {paper.get('journal', 'N/A')}\n")
            lines.append(f"**PMID:** {paper.get('pmid', 'N/A')}\n")
            if paper.get("doi"):
                lines.append(f"**DOI:** {paper['doi']}\n")
        
        elif source == Source.SEMANTIC:
            lines.append(f"**Citations:** {paper.get('citations', 0)}\n")
            if paper.get("fields"):
                lines.append(f"**Fields:** {', '.join(paper['fields'])}\n")
        
        if paper.get("abstract"):
            lines.append(f"**Abstract:** {paper['abstract']}\n")
        
        if paper.get("pdf_url"):
            lines.append(f"**PDF:** [Download]({paper['pdf_url']})\n")
        if paper.get("url"):
            lines.append(f"**URL:** {paper['url']}\n")
    
    return "\n".join(lines)


def format_output(papers: List[Dict[str, Any]], format_type: OutputFormat, source: Source) -> str:
    """Format results according to specified format"""
    if format_type == OutputFormat.JSON:
        return format_json_output(papers)
    elif format_type == OutputFormat.BIBTEX:
        return format_bibtex(papers, source)
    elif format_type == OutputFormat.RIS:
        return format_ris(papers, source)
    elif format_type == OutputFormat.MARKDOWN:
        return format_markdown(papers, source)
    else:  # TEXT
        return format_text(papers, source)