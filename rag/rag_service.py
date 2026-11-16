"""
科研多模态 RAG 服务核心类：
负责双语查询重写、双轨检索（MMR软匹配 + 关键词硬匹配）、重排精排，
并输出带有图表标志的结构化上下文，专供多智能体 (Multi-Agent) 调用。
"""
import os
import sys
import re
import logging
from typing import List, Tuple, Dict
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.logger_handler import logger
from model.factory import get_chat_model, get_reranker_path
from rag.vector_store import VectorStoreService
from utils.config_handler import rag_config

# ==========================================
# [新增] 强制接管 ChromaDB 与底层的日志，导向自定义的 logger
# ==========================================
# 获取 chromadb 内部的 logger
chroma_logger = logging.getLogger("chromadb")
# 强制开启 DEBUG 级别，捕获底层的 sqlite 和 hnsw 读写报错
chroma_logger.setLevel(logging.DEBUG)

# 将你自定义 logger (console_handler 和 file_handler) 赋予给 chroma_logger
for handler in logger.handlers:
    if handler not in chroma_logger.handlers:
        chroma_logger.addHandler(handler)
        
# 也可以顺便把 httpx (请求模型时的底层库) 日志给降级，防止刷屏
logging.getLogger("httpx").setLevel(logging.WARNING)
# ==========================================

class NativeBGEReranker:
    """
    使用原生 transformers 替代 FlagEmbedding，
    彻底解决 prepare_for_model 的版本冲突导致 AttributeError 的问题。
    """
    def __init__(self, model_name_or_path, use_fp16=True):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if use_fp16 and torch.cuda.is_available():
            self.model.half()
        self.model.to(self.device)
        self.model.eval()

    def compute_score(self, sentence_pairs: List[List[str]]) -> List[float]:
        if not sentence_pairs:
            return []
        
        # 将句子对拆分为独立的 queries 列表和 docs 列表，符合 transformers 输入规范
        queries = [pair[0] for pair in sentence_pairs]
        docs = [pair[1] for pair in sentence_pairs]
        
        with torch.no_grad():
            inputs = self.tokenizer(
                queries, 
                docs,
                padding=True,
                truncation=True,
                return_tensors='pt',
                max_length=512
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            scores = self.model(**inputs, return_dict=True).logits.view(-1, ).float()
            return scores.cpu().tolist()

class RagService:
    def __init__(self):
        logger.info("[RAG Service] 初始化科研混合检索服务...")
        self.vector_store_service = VectorStoreService()
        self.vector_store = self.vector_store_service.vector_store
        self.llm = get_chat_model()

        # 初始化 BGE 重排模型（可选）
        # 原实现在没配 reranker 时直接 raise，导致整个 RAG 服务不可用。
        # 现在：没配置 / 目录不存在 / 加载失败 -> 退化为纯向量召回，功能仍可用。
        reranker_path = get_reranker_path()
        self.reranker = None
        if not reranker_path:
            logger.warning(
                "[RAG Service] 未配置 reranker_model_name（或目录不存在），"
                "本次使用纯向量召回，不做精排。"
            )
        else:
            logger.info(f"[RAG Service] 正在加载 {reranker_path} 模型 (Native Transformers)...")
            try:
                self.reranker = NativeBGEReranker(reranker_path, use_fp16=True)
            except Exception as e:
                logger.exception(f"[RAG Service] 重排模型加载失败，退化为纯向量召回: {e}")
                self.reranker = None

    def _expand_query(self, original_query: str) -> Tuple[str, List[str], str]:
        """
        利用大模型进行严格的查询解析与意图识别 (升级版)
        防改写机制：强制要求大模型提取原汁原味的论文标题。
        """
        prompt = PromptTemplate.from_template("""
        你是一个极其精准的科研意图解析引擎。请分析用户的提问并按严格格式输出：

        1. 目标文献 (Target Paper)：
        - 仔细检查用户提问中是否指定了【某篇具体的论文】。
        - 触发条件：出现在“论文”、“文献”、“paper”等词汇后面，或者是一长串完整的英文学术标题。
        - 提取规则：**必须原封不动地复制原文标题（特别是英文标题），绝对不要翻译！绝对不要改写它！**
        - 如果没有明确指定，必须固定返回“无”。

        2. 核心实体关键词 (Keywords)：
        - 提取出用于检索的核心学术术语。
        - 如果存在目标文献，务必将目标文献名称（或其最具辨识度的原原本本的英文片段）作为关键词之一！
        - 严禁提取“概述”、“是什么”、“图表”、“论文”等通用废话。

        3. 扩写检索词 (Expanded Query)：
        - 将用户意图转换为适合向量匹配的陈述句。如果包含论文名，必须在句子中保留原始语言的完整的论文名。

        用户提问：{query}

        请严格按照以下格式输出：
        目标文献：[完整的论文名 或 无]
        关键词：[词1, 词2, 词3]
        扩写检索词：[中英双语检索词]
        """)
        
        chain = prompt | self.llm | StrOutputParser()
        try:
            result = chain.invoke({"query": original_query})
            keywords = []
            expanded_query = original_query
            target_paper = "无"
            
            for line in result.split('\n'):
                line = line.strip()
                if line.startswith("关键词：") or line.startswith("关键词:"):
                    kw_str = line.replace("关键词：", "").replace("关键词:", "").strip()
                    kw_str = kw_str.strip('[]')
                    keywords = [k.strip() for k in kw_str.replace('，', ',').split(',') if len(k.strip()) > 1]
                elif line.startswith("扩写检索词：") or line.startswith("扩写检索词:"):
                    expanded_query = line.replace("扩写检索词：", "").replace("扩写检索词:", "").strip()
                elif line.startswith("目标文献：") or line.startswith("目标文献:"):
                    target_paper = line.replace("目标文献：", "").replace("目标文献:", "").strip()
            
            logger.info(f"[Query Expansion] 增强Query: {expanded_query} | 硬核关键词: {keywords} | 目标文献: {target_paper}")
            return expanded_query, keywords, target_paper
            
        except Exception as e:
            logger.warning(f"[Query Expansion] LLM 解析失败。错误: {e}")
            return original_query, [original_query], "无"

    def retrieve_docs(self, query: str, top_k: int = 8) -> List[Document]:
        bilingual_query, keywords, target_paper = self._expand_query(query)
        candidate_docs_map = {} 
        
        # ==========================================
        # 路由分支一：单篇文献定点精读模式
        # ==========================================
        if target_paper != "无" and len(target_paper) > 2:
            logger.info(f"[RAG 路由] 识别到目标文献: '{target_paper}'，激活【单篇定点精读】模式！")
            try:
                dense_pool = self.vector_store.similarity_search(bilingual_query, k=50)
                hit_count = 0
                target_paper_lower = target_paper.lower()
                
                for doc in dense_pool:
                    title = doc.metadata.get('paper_title', '').lower()
                    source = doc.metadata.get('source', '').lower()
                    
                    if target_paper_lower in title or title in target_paper_lower or target_paper_lower in source:
                        candidate_docs_map[doc.page_content] = doc
                        hit_count += 1
                        
                logger.info(f"[RAG 路由] 定点检索完毕，为该文献锁定召回了 {hit_count} 个分块。")
                
            except Exception as e:
                # 升级为 logger.exception
                logger.exception(f"[RAG 路由] 单篇检索异常: {e}")

        # ==========================================
        # 路由分支二：全局多篇文献检索模式
        # ==========================================
        if not candidate_docs_map:
            if target_paper != "无":
                logger.warning(f"[RAG 路由] 未能在元数据中精准锁定 '{target_paper}'，降级为全文硬匹配。")
            try:
                mmr_docs = self.vector_store.max_marginal_relevance_search(bilingual_query, k=15, fetch_k=30, lambda_mult=0.7)
                for doc in mmr_docs:
                    candidate_docs_map[doc.page_content] = doc
                logger.info(f"[RAG 轨道 A] MMR 软匹配召回 {len(mmr_docs)} 块。")
            except Exception as e:
                # 升级为 logger.exception，这一步是找出 HNSW 报错堆栈的关键！
                logger.exception(f"[RAG 轨道 A] MMR 检索异常: {e}")

            try:
                keyword_hit_count = 0
                if keywords:
                    dense_pool = self.vector_store.similarity_search(bilingual_query, k=30)
                    norm_keywords = [kw.lower() for kw in keywords if len(kw) > 2]
                    for doc in dense_pool:
                        norm_content = doc.page_content.lower()
                        if any(kw in norm_content for kw in norm_keywords):
                            if doc.page_content not in candidate_docs_map:
                                candidate_docs_map[doc.page_content] = doc
                                keyword_hit_count += 1
                logger.info(f"[RAG 轨道 B] 关键词硬匹配新增 {keyword_hit_count} 块。")
            except Exception as e:
                # 升级为 logger.exception
                logger.exception(f"[RAG 轨道 B] 硬匹配异常: {e}")

        unique_candidates = list(candidate_docs_map.values())
        if not unique_candidates:
            return []

        # ==========================================
        # 终极裁决: BGE 重排精排（没有 reranker 就跳过）
        # ==========================================
        if self.reranker is None:
            logger.info(f"[RAG 精排] 跳过（未加载 reranker），直接返回 Top-{top_k}。")
            return unique_candidates[:top_k]

        sentence_pairs = [[query, doc.page_content] for doc in unique_candidates]
        try:
            # [修复] 智源 BGE reranker 使用的方法是 compute_score，而不是 predict
            scores = self.reranker.compute_score(sentence_pairs)
            scored_docs = list(zip(unique_candidates, scores))
            scored_docs.sort(key=lambda x: x[1], reverse=True)
            
            actual_top_k = 15 if target_paper != "无" else top_k
            final_docs = [doc for doc, score in scored_docs[:actual_top_k]]
            
            highest_score = scored_docs[0][1] if scored_docs else 0.0
            logger.info(f"[RAG 精排] 候选池 {len(unique_candidates)} 篇，输出 Top-{len(final_docs)}。最高分: {highest_score:.4f}")
            return final_docs
        except Exception as e:
            logger.exception(f"[RAG 精排] 重排打分异常: {e}，将返回原始结果。")
            return unique_candidates[:top_k]