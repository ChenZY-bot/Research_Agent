import operator
from typing import TypedDict, List, Dict, Any, Tuple
from typing_extensions import Annotated

def merge_file_context(old_val: Any, new_val: Any) -> Any:
    """
    【新增机制：挂载文件状态更新器】
    负责在 Graph 循环或多次调用时，安全地更新、替换或清空用户上传的临时文件信息。
    """
    if new_val is None:
        return old_val if old_val is not None else {}
    if isinstance(new_val, dict) and new_val.get("clear") is True:
        return {} # 接收到清空指令，卸载文件
    return new_val # 默认用新挂载的文件信息覆盖旧信息

class ResearchGraphState(TypedDict):
    """
    科研多智能体协作图的状态字典 (State)
    【ReAct 升级版】：引入动态规划、历史足迹、反思日记与工具调用状态
    """
    
    # --- 阶段 1：用户输入与会话记忆 ---
    query: str
    chat_history: List[Dict[str, str]]
    
    # ==========================================
    # 阶段 2：ReAct & Reflection 核心认知空间
    # ==========================================
    
    # 1. 规划清单：Task Planner 拆解的执行步骤（如：["1.查GMV定义", "2.查公式", "3.撰写"]）
    plan: List[str]
    
    # 2. 历史足迹：记录 Agent 每一步“执行了什么动作”以及“看到了什么结果”
    # 关键魔法：使用 Annotated 和 operator.add，确保每次返回新动作时是“追加列表”而非“覆盖”
    past_steps: Annotated[List[Tuple[str, str]], operator.add]
    
    # 3. 反思日记：记录校对打回的惨痛教训，指导大模型下一次不要犯同样的错
    reflections: Annotated[List[str], operator.add]
    
    # 4. 挂起的工具指令：当大模型决定要调用工具时，把参数写在这里交给 Executor 执行
    tool_calls: List[Dict[str, Any]]
    
    # ==========================================
    # --- 阶段 3：检索结果库 (后续将由 Tool Executor 动态填充) ---
    # ==========================================
    raw_context: str            
    extracted_images: List[str] 
    contains_table: bool        
    reference_sources: str
    
    # ==========================================
    # --- 阶段 4：智能体处理与校对 ---
    # ==========================================
    compressed_context: str     
    draft_answer: str           
    calibration_feedback: str   
    calibration_passed: bool    
    
    # ==========================================
    # --- 终态：输出 ---
    # ==========================================
    final_answer: str

    # ==========================================
    # 🚀 --- 阶段 5：直传文件/数据集沙箱环境 (本次升级唯一新增) ---
    # ==========================================
    # 用于存放前端直传的 CSV/Excel 预览信息或 PDF 直接提取文本。
    # 与阶段 3 的 raw_context (RAG知识库) 形成“双轨制”输入源。
    # 结构示例：{"file_path": "/uploads/xxx.csv", "prompt_info": "列名: A, B...", "mode": "direct"}
    file_context: Annotated[Dict[str, Any], merge_file_context]