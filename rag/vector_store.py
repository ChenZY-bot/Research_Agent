import os
import sys
import re
import threading
import time
import math

# Add project root to path for direct run
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.file_handler import pdf_loader, txt_loader, csv_loader, xlsx_loader, get_file_md5_hex
from langchain_chroma import Chroma
import chromadb
from chromadb.config import Settings
from utils.config_handler import chroma_config, rag_config
from model.factory import get_embedding_model
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from utils.path_tool import get_abs_path
from utils.logger_handler import logger

class SafeEmbeddingWrapper:
    """
    拦截 Ollama 静默返回的 NaN/Inf 向量，并将毒化文本记录到隔离区。
    同时保护检索时的 embed_query 操作。
    """
    def __init__(self, base_embedding):
        self.base_embedding = base_embedding
        self.quarantine_file = get_abs_path("./output/quarantine_chunks.txt")

    def _log_to_quarantine(self, text: str, reason: str):
        try:
            os.makedirs(os.path.dirname(self.quarantine_file), exist_ok=True)
            with open(self.quarantine_file, "a", encoding="utf-8") as f:
                f.write("="*60 + "\n")
                f.write(f"异常原因: {reason}\n")
                f.write(f"毒化内容:\n{text}\n\n")
        except Exception as e:
            logger.error(f"写入隔离区失败: {e}")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        try:
            vecs = self.base_embedding.embed_documents(texts)
        except Exception as e:
            if len(texts) == 1:
                self._log_to_quarantine(texts[0], f"模型调用崩溃: {str(e)}")
            raise e
        
        for i, v in enumerate(vecs):
            if not v or any(math.isnan(x) or math.isinf(x) for x in v):
                if len(texts) == 1:
                    self._log_to_quarantine(texts[i], "向量计算出现 NaN/Inf")
                raise ValueError(f"拦截：检测到非法 NaN/Inf 向量！")
        return vecs

    def embed_query(self, text: str) -> list[float]:
        try:
            v = self.base_embedding.embed_query(text)
            if not v or any(math.isnan(x) or math.isinf(x) for x in v):
                logger.error("[SafeEmbedding] 严重警告：检索词向量化产生 NaN！启用兜底安全向量保护系统...")
                return [1e-7] * 1024  # 防止检索阶段系统瘫痪
            return v
        except Exception as e:
            logger.error(f"[SafeEmbedding] 检索词向量化崩溃: {e}，启用兜底安全向量...")
            return [1e-7] * 1024


class VectorStoreService:
    _instance = None
    _lock = threading.Lock()  

    def __new__(cls, *args, **kwargs):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(VectorStoreService, cls).__new__(cls)
                cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        # 1. 获取原本配置的绝对路径
        self.db_abs_path = get_abs_path(chroma_config.get("persist_directory", "./chroma_db"))
        
        # ========================================================
        # [安全检查] Windows C++ Hnswlib 中文路径防崩溃机制
        # ========================================================
        if os.name == 'nt' and re.search(r'[\u4e00-\u9fa5]', self.db_abs_path):
            error_msg = f"致命错误: 检测到 ChromaDB 路径包含中文 '{self.db_abs_path}'。由于底层 C++ 库在 Windows 上的缺陷，这会导致 HNSW 索引加载失败。请将项目移动到纯英文路径，或在配置中指定纯英文的 persist_directory！"
            logger.error(error_msg)
            raise ValueError(error_msg)

        self.embedding = SafeEmbeddingWrapper(get_embedding_model())
        
        self.fallback_splitter = RecursiveCharacterTextSplitter(
            chunk_size=rag_config.get("chunk_size", 1000),
            chunk_overlap=rag_config.get("chunk_overlap", 100),
            separators=["\n\n", "</table>\n", "\n", " ", ""]
        )
        
        headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
        self.markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)

        # 强力配置：关闭遥测，明确持久化状态，避免底层锁与异步回填冲突
        client_settings = Settings(
            anonymized_telemetry=False,
            is_persistent=True
        )

        self.vector_store = Chroma(
            collection_name=chroma_config.get("collection_name", "research_collection"),
            embedding_function=self.embedding,
            persist_directory=self.db_abs_path,
            client_settings=client_settings
        )

        self.md5_record_file = os.path.join(self.db_abs_path, "md5_records.txt")
        self._initialized = True

    def extract_metadata_from_filename(self, filename: str) -> dict:
        meta = {}
        year_match = re.search(r'(19|20)\d{2}', filename)
        if year_match:
            meta['year'] = year_match.group()
        meta['paper_title'] = os.path.splitext(filename)[0]
        return meta

    def listdir_with_allowed_type(self, data_path: str, allowed_extensions: list) -> list:
        files = []
        for file in os.listdir(data_path):
            file_path = os.path.join(data_path, file)
            if os.path.isfile(file_path):
                _, ext = os.path.splitext(file_path)
                if ext.lower() in allowed_extensions:
                    files.append(file_path)
        return files

    def _check_md5(self, md5_hex: str) -> bool:
        if not md5_hex or not os.path.exists(self.md5_record_file):
            return False
        try:
            with open(self.md5_record_file, "r", encoding="utf-8") as f:
                records = f.read().splitlines()
                return md5_hex in records
        except Exception as e:
            logger.error(f"[MD5校验] 读取记录失败: {e}")
            return False

    def _record_md5(self, md5_hex: str):
        if not md5_hex:
            return
        try:
            os.makedirs(self.db_abs_path, exist_ok=True)
            with open(self.md5_record_file, "a", encoding="utf-8") as f:
                f.write(f"{md5_hex}\n")
        except Exception as e:
            logger.error(f"[MD5校验] 写入记录失败: {e}")

    def load_documents(self):
        logger.info("开启检索全量数据源目录...")
        data_path = get_abs_path(chroma_config.get("data_path", "./data"))
        if not os.path.exists(data_path):
            logger.warning(f"数据源目录 {data_path} 不存在，请检查配置。")
            return

        files = self.listdir_with_allowed_type(data_path, allowed_extensions=[".pdf", ".txt", ".csv", ".xlsx"])
        
        if not files:
            logger.info(f"目录 {data_path} 下没有受支持的文件格式。")
            return

        for path in files:
            file_name = os.path.basename(path)
            
            md5_hex = get_file_md5_hex(path)
            if self._check_md5(md5_hex):
                logger.info(f"[加载知识库]文件 {file_name} 已存在 (MD5匹配)，跳过加载")
                continue 

            logger.info(f"正在处理文件: {file_name}")
            documents = []
            
            try:
                if path.endswith(".pdf"):
                    documents = pdf_loader(path)
                elif path.endswith(".txt"):
                    documents = txt_loader(path)
                elif path.endswith(".csv"):
                    documents = csv_loader(path)
                elif path.endswith(".xlsx"):
                    documents = xlsx_loader(path)
            except Exception as e:
                logger.error(f"[加载知识库]文件 {path} 加载异常: {str(e)}")
                continue
                
            if not documents:
                logger.warning(f"文件 {file_name} 加载为空或失败。")
                continue

            split_document = []
            for doc in documents:
                if doc.metadata.get("file_type") == "pdf":
                    md_splits = self.markdown_splitter.split_text(doc.page_content)
                    fallback_splits = self.fallback_splitter.split_documents(md_splits)
                    for split in fallback_splits:
                        split.metadata.update(doc.metadata)
                    split_document.extend(fallback_splits)
                else:
                    fallback_splits = self.fallback_splitter.split_documents([doc])
                    split_document.extend(fallback_splits)

            if not split_document:
                continue

            extracted_meta = self.extract_metadata_from_filename(file_name)
            
            valid_chunks = []
            for chunk in split_document:
                text_content = str(chunk.page_content)
                
                # 依然保留基础的安全清理，防患未然
                text_content = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text_content)
                chunk.page_content = text_content
                
                if not re.search(r'[a-zA-Z0-9\u4e00-\u9fa5]', text_content):
                    continue

                chunk.metadata.update(extracted_meta)

                cleaned_meta = {}
                for k, v in chunk.metadata.items():
                    if v is None:
                        continue
                    try:
                        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                            continue
                        if str(v).lower() in ['nan', '<na>', 'nat']:
                            continue
                    except:
                        pass
                    if isinstance(v, list):
                        cleaned_meta[k] = ",".join([str(item) for item in v])
                    elif isinstance(v, (str, int, float, bool)):
                        cleaned_meta[k] = v
                    else:
                        cleaned_meta[k] = str(v)

                if "images" not in cleaned_meta or not cleaned_meta["images"]:
                    cleaned_meta["images"] = "" 
                
                if "has_table" in cleaned_meta:
                    cleaned_meta["has_table"] = str(cleaned_meta["has_table"]).lower() == 'true'
                
                chunk.metadata = cleaned_meta
                valid_chunks.append(chunk)

            split_document = valid_chunks
            # 恢复批量大小
            batch_size = 150
            total_chunks = len(split_document)
            
            if total_chunks == 0:
                logger.warning(f"文件 {file_name} 清洗后没有有效分块，跳过写入。")
                continue
                
            logger.info(f"准备将 {file_name} 写入库，提取到关键元数据: {extracted_meta}")
            logger.info(f"   -> 共 {total_chunks} 个有效分块，启用分批安全写入...")

            try:
                for i in range(0, total_chunks, batch_size):
                    batch = split_document[i: i + batch_size]
                    try:
                        # 正常批量写入
                        self.vector_store.add_documents(batch)
                        logger.info(f"   成功批量写入 {min(i + batch_size, total_chunks)} / {total_chunks} 分块...")
                    except Exception as batch_e:
                        logger.warning(f"   [警告] 批量写入引发崩溃！启动截断预检排查机制...")
                        
                        valid_docs_for_batch = []
                        # 降级：仅在内存中进行逐条测试与抢救，绝对不在此时写入数据库！
                        for idx, doc in enumerate(batch):
                            try:
                                # 尝试在内存中让大模型解析
                                self.embedding.embed_documents([doc.page_content])
                                valid_docs_for_batch.append(doc)
                            except Exception as single_e:
                                # 触发截断抢救机制
                                if len(doc.page_content) > 800:
                                    logger.info(f" [尝试二次分块] 分块过长导致崩溃，启动细粒度切分无损抢救...")
                                    sub_splitter = RecursiveCharacterTextSplitter(
                                        chunk_size=400,
                                        chunk_overlap=50
                                    )
                                    sub_docs = sub_splitter.split_documents([doc])
                                    for sub_doc in sub_docs:
                                        try:
                                            # 对细化后的小块再次进行安全预检
                                            self.embedding.embed_documents([sub_doc.page_content])
                                            valid_docs_for_batch.append(sub_doc)
                                        except Exception:
                                            logger.warning(f" [彻底丢弃] 细粒度切分后依然失败，疑似高度乱码。")
                                else:
                                    logger.warning(f" [彻底丢弃] 短分块无法抢救: {repr(doc.page_content[:100])}...")
                                    
                        # 等所有分块都在内存里被安全抢救完毕后，作为【一个大事务】写入 Chroma
                        if valid_docs_for_batch:
                            self.vector_store.add_documents(valid_docs_for_batch)
                        logger.info(f"   [恢复] 该批次内存预检与抢救完成，将 {len(valid_docs_for_batch)}/{len(batch)} 个安全分块合并单次写入。")
                    
                    time.sleep(0.1) 
                
                self._record_md5(md5_hex)
                logger.info(f"文件 {file_name} 全部入库完成，MD5 已记录。")
                
            except Exception as e:
                logger.error(f"将文件 {file_name} 写入向量库时发生异常: {e}")

    def similarity_search(self, query: str, k: int = 5):
        return self.vector_store.similarity_search(query, k=k)
        
    def get_retriever(self, search_type="similarity", k=5):
        return self.vector_store.as_retriever(search_type=search_type, search_kwargs={"k": k})