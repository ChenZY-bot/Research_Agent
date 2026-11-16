import os
import sys
import time
# 动态将项目根目录加入 sys.path，确保能够成功导入 utils 和 rag
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger_handler import logger
from utils.config_handler import chroma_config
from utils.path_tool import get_abs_path
from rag.vector_store import VectorStoreService

def main():
    logger.info("="*60)
    logger.info("启动科研助手 RAG：自动化多源数据批量入库程序 (Production)")
    logger.info("="*60)

    # 1. 动态获取 chroma.yml 中所有以 'data_path' 包含的配置进行全量入库
    target_paths = []
    for key, value in chroma_config.items():
        if "data_path" in key:  # 扩大匹配范围，兼容 data_path_research 等命名
            target_paths.append(value)
            
    target_paths = list(set(target_paths)) # 路径去重防错

    if not target_paths:
        logger.error("在 chroma.yml 中未找到任何包含 'data_path' 的配置！请检查配置文件。")
        return

    logger.info(f"解析到以下 {len(target_paths)} 个数据源目录需要进行全量扫描:")
    for p in target_paths:
        logger.info(f" - {p}")

    # 2. 初始化已封装好的强力向量服务
    logger.info("正在初始化 Chroma 向量数据库与 Embedding 模型...")
    try:
        vector_store_service = VectorStoreService()
    except Exception as e:
        logger.error(f"向量数据库初始化失败，请检查模型依赖: {e}", exc_info=True)
        return

    # 3. 遍历所有配置的目录，触发增量入库流水线
    logger.info("启动入库引擎 (已激活: 图文表格解析 | MD5增量排重)...")
    
    for path in target_paths:
        abs_path = get_abs_path(path)
        
        if not os.path.exists(abs_path):
            logger.warning(f"目录不存在，跳过处理: {abs_path}")
            continue
            
        logger.info("-" * 50)
        logger.info(f"开始批量处理目录: {abs_path}")
        
        # 【架构级魔法】: 动态修改内存配置，骗过底层的 load_document()
        # 使chroma_config["data_path"] 就是当前循环到的这个绝对路径
        chroma_config["data_path"] = abs_path
        
        try:
            # 这一行，囊括了读取、MD5排重、智能分块、写入Chroma
            vector_store_service.load_documents()
        except Exception as e:
            logger.error(f"处理目录 {abs_path} 时发生异常: {e}", exc_info=True)

    logger.info("="*60)
    logger.info("所有文档已推入队列。正在向 ChromaDB 发送系统级强制同步指令 (主动落盘)...")
    
    try:
        # 动态获取底层的 Chroma 客户端对象
        chroma_client = vector_store_service.vector_store._client
        
        # 兼容不同版本的 ChromaDB，主动触发底层强制同步与线程阻塞
        if hasattr(chroma_client, '_system'):
            chroma_client._system.stop()
        elif hasattr(chroma_client, 'persist'):
            chroma_client.persist()
            
        logger.info(" ChromaDB 系统级强制同步完毕，磁盘索引已安全固化！")
    except Exception as e:
        logger.warning(f"触发系统同步时提示: {e}。将采用备用降级策略清理句柄。")
        import gc
        gc.collect()
    logger.info("所有数据源扫描与入库流程执行完毕。")
    logger.info("="*60)

if __name__ == "__main__":
    main()