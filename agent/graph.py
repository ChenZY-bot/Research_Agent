"""LangGraph 编排：Planner -> ReAct <-> ToolExecutor -> Reflection -> END。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from agent.agent_node import reflection_agent, react_agent, task_planner, tool_executor
from agent.state import ResearchGraphState
from utils.logger_handler import logger


def route_generator(state: ResearchGraphState):
    """模型要调工具就去执行，否则说明初稿写完了，送审。"""
    if state.get("tool_calls"):
        logger.info("[Router] 探测到工具指令，流向 Tool Executor。")
        return "tool_executor"
    logger.info("[Router] 探测到草稿生成完毕，流向 Reflection Agent。")
    return "reflection_agent"


def route_reflection(state: ResearchGraphState):
    """审稿通过就收工，不通过带着意见回到推理节点。"""
    if state.get("calibration_passed", False):
        logger.info("[Router] 校准通过，流程收官。")
        return END
    # 原来这里有一句 time.sleep(1) 故意"模拟思考时间"，它会阻塞主线程，
    # 在 Streamlit 里表现为界面卡住。打回次数由 reflection_agent 内部封顶。
    logger.info("[Router] 校准失败，打回 React Agent 重新推理。")
    return "react_agent"


def build_research_graph():
    workflow = StateGraph(ResearchGraphState)

    workflow.add_node("task_planner", task_planner)
    workflow.add_node("react_agent", react_agent)
    workflow.add_node("tool_executor", tool_executor)
    workflow.add_node("reflection_agent", reflection_agent)

    workflow.set_entry_point("task_planner")
    workflow.add_edge("task_planner", "react_agent")

    workflow.add_conditional_edges(
        "react_agent",
        route_generator,
        {"tool_executor": "tool_executor", "reflection_agent": "reflection_agent"},
    )
    workflow.add_edge("tool_executor", "react_agent")
    workflow.add_conditional_edges(
        "reflection_agent",
        route_reflection,
        {END: END, "react_agent": "react_agent"},
    )

    return workflow.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    app = build_research_graph()
    config = {"configurable": {"thread_id": "local_test"}, "recursion_limit": 20}
    initial_state = ResearchGraphState(
        query="什么是全局最小方差投资组合？",
        chat_history=[],
        plan=[],
        past_steps=[],
        reflections=[],
        tool_calls=[],
        raw_context="",
        extracted_images=[],
        contains_table=False,
        reference_sources="",
        compressed_context="",
        draft_answer="",
        calibration_feedback="",
        calibration_passed=False,
        final_answer="",
        file_context={},
    )
    final_state = app.invoke(initial_state, config=config)
    print(final_state.get("final_answer"))
