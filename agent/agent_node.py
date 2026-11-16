import os
import re
import sys
import json
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, SystemMessage

# 动态将项目根目录加入 sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.factory import get_chat_model
from agent.state import ResearchGraphState
from utils.logger_handler import logger
from utils.prompt_loader import load_planner_prompt, load_reflection_prompt, load_react_prompt

# 最多打回几次。到上限就放行初稿并附上遗留问题，避免一路撞到 GraphRecursionError。
MAX_REFLECTION_ROUNDS = int(os.environ.get("MAX_REFLECTION_ROUNDS", "2"))


def _reflection_passed(text: str) -> bool:
    """判断反思结论是否为"通过"。

    模型输出的冒号/括号/空格不稳定（全角半角混用、中间多一个空格），
    原实现硬匹配三种固定字符串，只要模型多打一个空格就会误判成"不通过"然后无限打回。
    这里先归一化再判断。
    """
    if not text:
        return False
    normalized = re.sub(r"\s+", "", str(text))
    normalized = normalized.replace("：", ":").replace("[", "【").replace("]", "】")
    return bool(re.search(r"【结论】:?(通过|pass)", normalized.lower()))

# 导入封装好的核心工具
from agent.agent_tools.tools import (
    retrieve_research_papers,
    execute_python_code,
    search_external_academic_papers,
    download_external_paper,
    get_direct_file_context,
    read_downloaded_paper,
)

tools_list = [
    retrieve_research_papers,
    execute_python_code,
    search_external_academic_papers,
    download_external_paper,
    get_direct_file_context,
    read_downloaded_paper,
]
tools_map = {tool.name: tool for tool in tools_list}

def get_dynamic_system_context(file_context: dict) -> str:
    """
    【升级版】动态系统上下文注入：
    加入防幻觉的混合任务指令，强迫大模型在数据分析前进行参数求证。
    """
    if not file_context or not file_context.get("file_path"):
        return ""
        
    file_name = file_context.get("file_name", "未知文件")
    file_path = file_context.get("file_path", "")
    mode = file_context.get("mode", "direct")
    
    context_str = f"\n\n=== 📂 【系统检测到当前挂载激活文件】 ===\n"
    context_str += f"- 文件名称: `{file_name}`\n"
    context_str += f"- 本地物理路径: `{file_path}`\n"
    
    # 模式 A: 数据集沙箱模式 (存在 dataframe 预览)
    if file_context.get("preview_df") is not None:
        context_str += f"- 交互工作模式: `多模态混合复现 (数据+文献检索)`\n"
        context_str += f"- ⚠️ 【核心复现防幻觉法则】: 用户要求你结合本数据集进行学术复现或分析。\n"
        context_str += f"   1. 你【绝对不能】凭借主观记忆瞎编滚动窗口、时间区间、相关系数计算方式等超参数！\n"
        context_str += f"   2. 如果任务涉及特定论文，你必须【第一步】先调用 `retrieve_research_papers` 检索该论文的实验设定。\n"
        context_str += f"   3. 拿到准确参数后，【第二步】再调用 `execute_python_code` 加载此数据集编写代码。\n"
        context_str += f"- 数据特征预览: \n{file_context.get('prompt_info', '')}\n"
        
    # 模式 B: PDF / 纯文本 模式
    else:
        if mode == "rag":
            context_str += f"- 交互工作模式: `本地 RAG 知识库`\n"
            context_str += f"- ⚠️ 强制指令: 文献已入库。请**务必调用 `retrieve_research_papers` 工具**搜索该文献细节！\n"
        elif mode == "direct":
            context_str += f"- 交互工作模式: `单篇文献直读 (无工具)`\n"
            context_str += f"- ⚠️ 强制指令: 文献全文如下。请**直接阅读下文作答，绝对禁止调用外部工具**！\n"
            context_str += f"- 文献全文本快照:\n{file_context.get('text_content', '')[:10000]}\n\n"
            
    context_str += "=========================================\n"
    return context_str


# ==========================================
# 节点 1：任务规划员 (Task Planner)
# ==========================================
def task_planner(state: ResearchGraphState) -> dict:
    logger.info("--- [Node] 启动 Task Planner (任务规划员) ---")
    query = state.get("query", "")
    chat_history = state.get("chat_history", [])
    file_ctx = state.get("file_context", {})

    file_info = get_dynamic_system_context(file_ctx)
    augmented_query = f"{query}{file_info}"

    history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in chat_history]) if chat_history else "无"

    prompt = PromptTemplate.from_template(load_planner_prompt())
    chain = prompt | get_chat_model() | StrOutputParser()

    plan_result = chain.invoke({"query": augmented_query, "history": history_str})
    
    steps = [s.strip() for s in plan_result.split('\n') if s.strip() and s.strip()[0].isdigit()]
    if not steps:
        # 兜底计划加强，不再使用通用废话
        steps = [
            "1. 判定任务需求，若涉及论文复现，必须先调用检索工具查询原文的超参数设定",
            "2. 基于查找到的准确设定，调用代码沙箱工具处理数据集",
            "3. 汇总数据结果并输出严谨分析"
        ]
        
    logger.info(f"--- [Task Planner] 制定的详细计划如下 ---\n" + "\n".join(steps))
    return {"plan": steps}


# ==========================================
# 节点 2：推理核心 (Step Generator / ReAct Agent)
# ==========================================
def react_agent(state: ResearchGraphState) -> dict:
    logger.info("--- [Node] 启动 推理核心 (ReAct Agent) ---")
    query = state.get("query", "")
    past_steps = state.get("past_steps", [])
    file_ctx = state.get("file_context", {})
    plan = state.get("plan", [])
    
    file_info = get_dynamic_system_context(file_ctx)
    augmented_query = f"{query}{file_info}"

    # 【修复】Task Planner 的产出原来没有被任何下游节点使用（白烧一次 LLM 调用）。
    # 现在把它注入到推理上下文里，并在 prompt 里允许模型偏离计划、但要说明理由。
    plan_str = "\n".join(plan) if plan else "无（按需自行推进）"
    
    obs_str = ""
    for i, (action, result) in enumerate(past_steps):
        obs_str += f"[步骤 {i+1}] 动作: {action}\n结果: {result}\n\n"
        
    llm_with_tools = get_chat_model().bind_tools(tools_list)
    sys_prompt = load_react_prompt()
    
    messages = [
        SystemMessage(content=sys_prompt),
        HumanMessage(content=(
            f"当前主任务: {augmented_query}\n\n"
            f"总体规划（Task Planner 制定，优先按它推进；如果发现更优路径可以偏离，"
            f"但要在回答里说明为什么偏离）：\n{plan_str}\n\n"
            f"历史足迹与执行反馈:\n{obs_str if obs_str else '无'}\n\n"
            "请分析下一步行动："
        ))
    ]
    
    response = llm_with_tools.invoke(messages)
    
    if response.tool_calls:
        logger.info(f"--- [Node] 决策产生：准备调用工具 {[t['name'] for t in response.tool_calls]} ---")
        return {"tool_calls": response.tool_calls}
    else:
        logger.info("--- [Node] 推理完成，生成初稿 (draft_answer) ---")
        return {"draft_answer": response.content, "tool_calls": []}


# ==========================================
# 节点 3：工具执行与沙箱 (Tool Executor)
# ==========================================
def tool_executor(state: ResearchGraphState) -> dict:
    logger.info("--- [Node] 启动 工具执行器 (Tool Executor) ---")
    tool_calls = state.get("tool_calls", [])
    
    new_past_steps = []
    for tool_call in tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        
        if tool_name in tools_map:
            try:
                logger.info(f"-> 正在执行: {tool_name}")
                tool_result = tools_map[tool_name].invoke(tool_args)
                action_desc = f"调用工具: {tool_name}，参数: {json.dumps(tool_args, ensure_ascii=False)}"
                new_past_steps.append((action_desc, str(tool_result)))
                
            except Exception as e:
                logger.error(f"-> 工具 {tool_name} 崩溃报错: {str(e)}")
                action_desc = f"调用工具: {tool_name}"
                new_past_steps.append((action_desc, f"❌ 系统异常报错: {str(e)}"))
        else:
            new_past_steps.append((f"调用工具: {tool_name}", "失败：找不到工具"))
            
    return {"past_steps": new_past_steps, "tool_calls": []}


# ==========================================
# 节点 4：校准专家 (Reflection Agent)
# ==========================================
def reflection_agent(state: ResearchGraphState) -> dict:
    logger.info("--- [Node] 启动 校准专家 (Reflection Agent) ---")
    query = state.get("query", "")
    draft_answer = state.get("draft_answer", "")
    past_steps = state.get("past_steps", [])
    file_ctx = state.get("file_context", {})

    file_info = get_dynamic_system_context(file_ctx)
    augmented_query = f"{query}{file_info}"

    obs_str = ""
    for i, (action, result) in enumerate(past_steps):
        obs_str += f"[步骤 {i+1}] 动作: {action}\n结果: {result}\n\n"

    prompt = PromptTemplate.from_template(load_reflection_prompt())
    chain = prompt | get_chat_model() | StrOutputParser()

    result_raw = chain.invoke({
        "query": augmented_query,
        "past_steps": obs_str,
        "draft_answer": draft_answer
    })

    result_str = str(result_raw)

    passed = _reflection_passed(result_str)

    feedback = result_str.split("【反思意见】：")[-1].strip() if "【反思意见】" in result_str else result_str

    reflections = []
    final_answer = ""

    # 【修复】原来打到上限会一直循环到 GraphRecursionError，用户拿到的是"工作流崩溃"。
    # 现在达到上限就放行初稿，并把未解决的反思意见附在后面。
    prior_rounds = len(state.get("reflections", []))
    if not passed and prior_rounds >= MAX_REFLECTION_ROUNDS:
        logger.warning(
            f"--- [Node] 已打回 {prior_rounds} 次仍未通过，放行初稿并附上遗留问题。 ---"
        )
        final_answer = (
            f"{draft_answer}\n\n---\n\n> 说明：以下审核意见经过 {prior_rounds} 轮修改仍未完全解决，"
            f"已按现有结果交付，请人工复核。\n\n{feedback}"
        )
        passed = True
        reflections.append(feedback)

    if passed:
        logger.info("--- [Node] 校准通过！完美交付。 ---")
        final_answer = final_answer or draft_answer
    else:
        logger.warning(f"--- [Node] 校准打回！反思意见已记录: {feedback[:50]}... ---")
        reflections.append(feedback)

    return {
        "calibration_passed": passed,
        "calibration_feedback": feedback,
        "reflections": reflections,
        "final_answer": final_answer
    }