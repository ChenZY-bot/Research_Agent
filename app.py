import os
import sys
import uuid
import re
import json
import shutil
import base64
import mimetypes
import pandas as pd
import streamlit as st

# 动态将项目根目录加入 sys.path，确保能正确引入同级及子目录模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent.graph import build_research_graph
from utils.file_handler import get_direct_file_context, get_file_md5_hex
from utils.config_handler import chroma_config
from utils.logger_handler import logger

# ==========================================
# 🎨 页面配置
# ==========================================
st.set_page_config(
    page_title="科研助手 Agent 工作台",
    page_icon="🔬",
    layout="wide"
)

# ==========================================
# 🖼️ 新增：本地图片 Base64 渲染拦截器
# ==========================================
def render_markdown_with_local_images(text: str) -> str:
    """
    拦截 Markdown 中的本地图片绝对路径，将其转换为 Base64 编码，
    完美绕过浏览器安全沙箱无法直接加载本地图片的限制。
    """
    if not text or not isinstance(text, str):
        return text
        
    # 正则匹配 Markdown 图片语法: ![alt](path)
    pattern = r'!\[([^\]]*)\]\(([^)]+)\)'
    
    def replace_image(match):
        alt_text = match.group(1)
        img_path = match.group(2).strip()

        # 相对路径按项目根解析（模型有时会给出 output/xxx.png 这种相对写法）
        candidate = img_path
        if not os.path.isabs(candidate):
            from utils.path_tool import get_abs_path

            candidate = get_abs_path(candidate)

        # 判断是否为本地物理存在的图片文件
        if os.path.exists(candidate):
            try:
                mime_type, _ = mimetypes.guess_type(candidate)
                if not mime_type:
                    mime_type = "image/png"  # 兜底 MIME 类型
                with open(candidate, "rb") as f:
                    b64_data = base64.b64encode(f.read()).decode('utf-8')
                # 替换为 Base64 Data URI
                return f"![{alt_text}](data:{mime_type};base64,{b64_data})"
            except Exception as e:
                logger.error(f"Base64 图片转换失败 {candidate}: {e}")
                return f"*[⚠️ 本地图片加载失败: {img_path}]*"
        
        # 如果是正常的 http 网络链接或不存在的文件，保持原样
        return match.group(0)
        
    return re.sub(pattern, replace_image, text)

# ==========================================
# 💾 本地多会话持久化记忆引擎
# ==========================================
HISTORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat_history.json")

def load_all_histories():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if "thread_id" in data and "messages" in data:
                    return {data["thread_id"]: {"title": "旧对话存档", "messages": data["messages"]}}
                return data
        except Exception as e:
            logger.error(f"读取历史记忆失败: {e}")
            return {}
    return {}

def save_all_histories(histories):
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(histories, f, ensure_ascii=False, indent=4)
    except Exception as e:
        logger.error(f"保存历史记忆失败: {e}")

UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

if "histories" not in st.session_state:
    st.session_state.histories = load_all_histories()

if "current_thread_id" not in st.session_state:
    if st.session_state.histories:
        st.session_state.current_thread_id = list(st.session_state.histories.keys())[0]
    else:
        new_id = str(uuid.uuid4())
        st.session_state.histories[new_id] = {"title": "新科研会话 1", "messages": []}
        st.session_state.current_thread_id = new_id
        save_all_histories(st.session_state.histories)

thread_id = st.session_state.current_thread_id
if thread_id not in st.session_state.histories:
    st.session_state.histories[thread_id] = {"title": "科研会话", "messages": []}

current_session = st.session_state.histories[thread_id]
st.session_state.messages = current_session["messages"]

# ==========================================
# 📊 文件状态挂载记忆
# ==========================================
if "active_file_context" not in st.session_state:
    st.session_state.active_file_context = {
        "file_path": "", "file_name": "", "prompt_info": "", "text_content": "", 
        "preview_df": None, "mode": "direct", "md5": "", "ingested": False
    }

# ==========================================
# 🛠️ 侧边栏：面板与文件挂载
# ==========================================
with st.sidebar:
    st.markdown("### 🧬 科研助手 Agent")
    st.caption("基于 Harness Engineering 逻辑 | 沙箱自愈版")
    
    st.subheader("💬 会话管理")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("➕ 新建会话", use_container_width=True):
            new_id = str(uuid.uuid4())
            st.session_state.histories[new_id] = {"title": f"会话 {len(st.session_state.histories)+1}", "messages": []}
            st.session_state.current_thread_id = new_id
            save_all_histories(st.session_state.histories)
            st.rerun()
            
    with col2:
        if st.button("🗑️ 清空当前", use_container_width=True):
            current_session["messages"] = []
            save_all_histories(st.session_state.histories)
            st.session_state.active_file_context = {
                "file_path": "", "file_name": "", "prompt_info": "", "text_content": "", 
                "preview_df": None, "mode": "direct", "md5": "", "ingested": False
            }
            st.rerun()

    session_titles = {tid: val["title"] for tid, val in st.session_state.histories.items()}
    selected_tid = st.selectbox(
        "切换历史会话",
        options=list(session_titles.keys()),
        format_func=lambda x: session_titles[x],
        index=list(session_titles.keys()).index(thread_id)
    )
    if selected_tid != thread_id:
        st.session_state.current_thread_id = selected_tid
        st.rerun()

    st.markdown("---")
    st.subheader("📁 挂载数据/文献")
    
    uploaded_file = st.file_uploader("上传 PDF/TXT 或 CSV/XLSX", type=["pdf", "csv", "xlsx", "xls", "txt"])
    
    if uploaded_file is not None:
        if st.session_state.active_file_context["file_name"] != uploaded_file.name:
            temp_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            md5_val = get_file_md5_hex(temp_path)
            file_dir = os.path.join(UPLOAD_DIR, md5_val)
            os.makedirs(file_dir, exist_ok=True)
            local_path = os.path.join(file_dir, uploaded_file.name)
            shutil.move(temp_path, local_path)
            
            with st.spinner("🔍 正在预解析文件结构..."):
                parsed_ctx = get_direct_file_context(local_path)
            
            st.session_state.active_file_context.update({
                "file_path": local_path, "file_name": uploaded_file.name,
                "prompt_info": parsed_ctx["prompt_info"], "text_content": parsed_ctx["text_content"],
                "preview_df": parsed_ctx["preview_df"], "md5": md5_val, "ingested": False
            })
            st.toast(f"✅ {uploaded_file.name} 预加载成功！", icon="📂")

        active_ctx = st.session_state.active_file_context
        st.success(f"📍 **当前挂载**: `{active_ctx['file_name']}`")
        
        if active_ctx["file_name"].lower().endswith(".pdf"):
            pdf_mode = st.radio("PDF 处理行为", ["直接送大模型阅读 (不入库)", "解析并导入本地数据库 (RAG)"],
                                index=0 if active_ctx["mode"] == "direct" else 1)
            active_ctx["mode"] = "direct" if pdf_mode == "直接送大模型阅读 (不入库)" else "rag"
            
            if active_ctx["mode"] == "rag" and not active_ctx["ingested"]:
                if st.button("🚀 确认解析并导入文献库", use_container_width=True):
                    with st.spinner("正在启动 MinerU 进行高精解析..."):
                        try:
                            from rag.vector_store import VectorStoreService
                            original_data_path = chroma_config.get("data_path")
                            chroma_config["data_path"] = os.path.dirname(active_ctx["file_path"])
                            
                            vector_store_service = VectorStoreService()
                            vector_store_service.load_documents()
                            chroma_config["data_path"] = original_data_path
                            
                            active_ctx["ingested"] = True
                            st.success("🎉 该文献已导入本地知识库！")
                        except Exception as e:
                            st.error(f"导入 RAG 失败: {str(e)}")
        elif active_ctx["preview_df"] is not None:
            active_ctx["mode"] = "direct"
            with st.expander("👁️ 预览数据"):
                st.dataframe(active_ctx["preview_df"].head(10), use_container_width=True)

        if st.button("❌ 卸载当前文件", use_container_width=True):
            st.session_state.active_file_context = {
                "file_path": "", "file_name": "", "prompt_info": "", "text_content": "", 
                "preview_df": None, "mode": "direct", "md5": "", "ingested": False
            }
            st.rerun()

# ==========================================
# 💬 对话展示区域
# ==========================================
st.title("🔬 智能科研助手 Agent 工作台")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        # 【关键渲染修复】：利用 Base64 转换器安全渲染含有本地路径的 Markdown
        st.markdown(render_markdown_with_local_images(msg["content"]))

# ==========================================
# 🚀 提问输入与 Agent 核心调度
# ==========================================
if user_query := st.chat_input("向科研助手提问..."):
    
    # 立即在前端显示用户的提问
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    active_ctx = st.session_state.active_file_context
    
    with st.chat_message("assistant"):
        with st.status("🧠 Agent 思考中...", expanded=True) as status_container:
            try:
                graph = build_research_graph()
                
                # 提取历史记录（限制长度防止超出上下文）
                chat_history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1][-6:]]
                
                inputs = {
                    "query": user_query,
                    "chat_history": chat_history,
                    "file_context": {
                        "file_path": active_ctx["file_path"],
                        "file_name": active_ctx["file_name"],
                        "prompt_info": active_ctx["prompt_info"],
                        "text_content": active_ctx["text_content"],
                        "mode": active_ctx["mode"],
                        "clear": False
                    }
                }
                
                graph_config = {
                    "configurable": {
                        "thread_id": st.session_state.current_thread_id
                    },
                    "recursion_limit": 30
                }
                
                final_answer = ""
                for output in graph.stream(inputs, config=graph_config):
                    for node_name, node_state in output.items():
                        if node_name == "task_planner":
                            st.info(f"🗺️ **任务规划员**已制定计划，共 {len(node_state.get('plan', []))} 步。")
                        elif node_name == "react_agent": 
                            if node_state.get("tool_calls"):
                                st.warning("🧠 **推理核心**发现信息不足/需计算，正在调用外部工具...")
                            else:
                                st.success("✍️ **推理核心**计算完毕，初稿撰写中...")
                        elif node_name == "tool_executor":
                            st.toast("⚙️ **沙箱/检索工具**正在运行并回传结果...", icon="🔍")
                        elif node_name == "reflection_agent":
                            if node_state.get("calibration_passed"):
                                st.success("🎯 **校准专家**审核通过，准备交付！")
                                final_answer = node_state.get("final_answer", "")
                            else:
                                feedback = node_state.get('calibration_feedback', '')
                                st.error(f"❌ **打回重写**，反思意见: {feedback[:40]}...")
                
                status_container.update(label="✅ 分析完成！", state="complete", expanded=False)
                
            except Exception as e:
                status_container.update(label="❌ 运行发生中断", state="error", expanded=True)
                st.error(f"工作流执行发生崩溃: {str(e)}")
                logger.exception("Graph stream 异常")

        if final_answer:
            # 【关键渲染修复】：在此拦截动态输出并转换 Base64
            st.markdown(render_markdown_with_local_images(final_answer))
            st.session_state.messages.append({"role": "assistant", "content": final_answer})
            
            # 保存至本地
            current_session["messages"] = st.session_state.messages
            save_all_histories(st.session_state.histories)