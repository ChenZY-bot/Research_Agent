"""
会话级 Python 执行器（TaskWeaver 思路）。

⚠️ 它不是安全沙箱，请务必知情
------------------------------
它在**主进程内**用 `exec()` 执行模型生成的代码：没有进程隔离、没有超时、没有内存限制、
没有网络与文件系统拦截。也就是说，如果模型被恶意文档/Prompt 注入诱导写出了危险代码，
它将以**你的用户权限**在你的机器上执行。

当前定位：单人本地使用的研究工具。
生产化必须换成 `subprocess` + `timeout` + 资源限制，或丢进容器。

核心特征：
1. 具备状态记忆（Session Stateful）：跨轮次对话变量、DataFrame、导入的库连续可访问。
2. 绘图劫持（Auto Plot Capture）：强制 'Agg' 后端，自动截获 matplotlib 绘图并存成图片。
3. 纯净流捕获：重定向 stdout/stderr，把最详细的 Traceback 反馈给模型自愈。
"""
import os
import sys
import re
import json
import io
import uuid
import traceback
import contextlib
import pandas as pd
import numpy as np

# 强制将 matplotlib 切换为无 GUI 的 Agg 后端，防止 Streamlit 绘图时主线程挂起或报错
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from langchain_core.tools import tool
from utils.logger_handler import logger

# 静态输出目录，用于保存大模型生成的图片，供 Streamlit 在前端加载
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

class PythonSessionSandbox:
    def __init__(self):
        # 核心：维护一个持久的局部命名空间，使多次 Tool Call 能够共享上下文状态
        self.locals_state = {}
        self._pre_import_environments()

    def _pre_import_environments(self):
        """预先注入科研常用数据分析和画图库，节省大模型编写 import 的 Token 并加快运行速度"""
        preset_code = """
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
"""
        try:
            exec(preset_code, {}, self.locals_state)
            logger.info("[沙箱环境] 预导入科研分析套件 (Pandas, Numpy, Matplotlib, Seaborn, Stats) 成功。")
        except Exception as e:
            logger.error(f"[沙箱环境] 预导入依赖包失败: {e}")

    def run_code(self, code: str) -> str:
        """运行 Python 代码并重定向捕获其所有的输出、错误和绘制的图像"""
        # 1. 净化代码：去除可能由大模型误带的 markdown 标记
        cleaned_code = self._clean_markdown_code(code)
        
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        
        # 2. 清除上一次画图的残留缓存，防止图像重叠
        plt.clf()
        plt.close('all')
        
        try:
            logger.info(f"[沙箱环境] 即将执行以下生成的 Python 脚本:\n{cleaned_code}")
            
            # 3. 在重定向的标准 IO 中安全执行代码
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                exec(cleaned_code, self.locals_state, self.locals_state)
            
            output = stdout_buf.getvalue()
            error = stderr_buf.getvalue()
            
            # 4. 🚀 图像自动劫持保存机制
            plot_msg = ""
            if len(plt.get_fignums()) > 0:
                # 发现代码中绘制了图表，自动保存为唯一的 png 图片
                image_name = f"plot_{uuid.uuid4().hex[:8]}.png"
                image_path = os.path.join(OUTPUT_DIR, image_name)
                plt.savefig(image_path, bbox_inches='tight', dpi=150)
                plt.close('all')
                
                # 为前端及大模型返回直观的 Markdown 图片标签。
                # 【修复】原来写的是相对路径 `app/output/xxx.png`，而文件实际在项目根的
                # output/ 下；app.py 用 os.path.exists 判断相对路径（相对 CWD）会恒假，
                # 于是图片永远渲染不出来。这里直接给绝对路径。
                plot_msg = (
                    f"\n📊 【系统检测到绘图输出】: 图像已保存至 `{image_path}`\n"
                    f"![Generated Plot]({image_path})\n"
                )
                logger.info(f"[沙箱环境] 检测到绘图活动，已拦截并自动存入: {image_path}")

            # 5. 格式化返回结果
            response_chunks = []
            if output.strip():
                response_chunks.append(f"【标准输出 (stdout)】:\n{output}")
            if error.strip():
                response_chunks.append(f"【系统报错 (stderr)】:\n{error}")
            if plot_msg:
                response_chunks.append(plot_msg)
                
            if not response_chunks:
                return "代码执行成功 (执行完毕无任何控制台输出，如需确认结果，请在代码中显式使用 `print()` 打印关键变量)。"
                
            return "\n\n".join(response_chunks)
            
        except Exception as e:
            # 捕获异常栈并返回给大模型。这步是“自我纠偏 (Self-Correction)”的最基础养料
            tb_str = traceback.format_exc()
            logger.warning(f"[沙箱环境] 代码执行崩溃，Traceback 已反馈至 Agent:\n{tb_str}")
            return f"❌ 【执行异常 (Runtime Error)】:\n{tb_str}\n\n💡 请分析上述报错信息，重新组织你的代码，修正语法错误或变量冲突后再次运行。"

    def _clean_markdown_code(self, code: str) -> str:
        """剥离大模型在 JSON/Tool Call 参数中可能错误包裹的 ```python 等标记"""
        code = re.sub(r"^```python\s*", "", code, flags=re.IGNORECASE)
        code = re.sub(r"^```\s*", "", code, flags=re.IGNORECASE)
        code = re.sub(r"```$", "", code, flags=re.IGNORECASE)
        return code.strip()
