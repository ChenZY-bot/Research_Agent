from utils.config_handler import prompt_config
from utils.logger_handler import logger
from utils.path_tool import get_abs_path

def _load_prompt_base(config_key: str) -> str:
    """通用的 Prompt 加载底层函数，实现高内聚低耦合"""
    try:
        prompt_path = get_abs_path(prompt_config[config_key])
    except KeyError as e:
        logger.error(f"[Prompt Loader] 在 yaml 配置项中没有找到 {config_key} 项: {str(e)}")
        raise e

    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.error(f"[Prompt Loader] 读取提示词文件 {prompt_path} 出错: {str(e)}")
        raise e

# ==========================================
# Multi-Agent 专属 Prompt 加载器
# ==========================================

def load_planner_prompt():
    return _load_prompt_base("planner_prompt_path")

def load_reflection_prompt():
    return _load_prompt_base("reflection_prompt_path")

def load_react_prompt():
    return _load_prompt_base("react_prompt_path")



if __name__ == '__main__' :
    # 简单的本地测试
    print(load_rag_prompt())