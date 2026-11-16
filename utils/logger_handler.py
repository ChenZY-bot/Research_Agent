import logging
import os
import sys

# Handle both package and direct run cases
try:
    from .path_tool import get_abs_path
except ImportError:
    # For direct run
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from path_tool import get_abs_path

from datetime import datetime

#日志保存的根目录
log_root = get_abs_path("logs")

#确保日志的目录存在
os.makedirs(log_root, exist_ok=True)

#日志的格式配置  error info debug
default_log_format = logging.Formatter(
    "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s"   #时间-模块名-日志等级-文件名:行号-日志信息
    )

def get_logger(
    name:str = "agent",
    console_level: int = logging.INFO,
    file_level:int = logging.DEBUG,
    log_file = None
) -> logging.Logger:
    """
    获取日志记录器
    param name: 日志记录器名称
    param console_level: 控制台日志等级
    param file_level: 文件日志等级
    param log_file: 日志文件路径
    return: 日志记录器
    """

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)   #创建日志记录器，设置日志等级为INFO


    # 避免重复添加Handler
    if logger.handlers:
        return logger

    # 创建控制台Handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(default_log_format)

    logger.addHandler(console_handler)

    #文件Handler
    if not log_file:
        log_file = os.path.join(log_root, f"{name}_{datetime.now().strftime('%Y%m%d')}.log")


    file_handler = logging.FileHandler(log_file, encoding="utf-8")        # 文件Handler
    file_handler.setLevel(file_level)
    file_handler.setFormatter(default_log_format)

    logger.addHandler(file_handler)

    return logger


#快捷获取日志记录器
logger = get_logger()



if __name__ == "__main__":
    logger.info("这是一条info日志")
    logger.debug("这是一条debug日志")
    logger.error("这是一条error日志")
    logger.warning("这是一条warning日志")
