import streamlit as st
from brain import setup_agent_with_pdf, process_pdf
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.callbacks import StreamlitCallbackHandler
from streamlit.runtime.scriptrunner import get_script_run_ctx



st.set_page_config(page_title="InkSight PDF", layout="wide")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "agent_executor" not in st.session_state: 
    st.session_state.agent_executor = None
if "current_pdf" not in st.session_state:
    st.session_state.current_pdf = None

# Sidebar History
with st.sidebar:
    st.title("💬🕓 Chat History")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("👉🏻🗑️ Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()
    with col2:
        if st.button("➕ New PDF"):
            st.session_state.chat_history = []
            st.session_state.agent_executor = None
            st.session_state.current_pdf = None
            st.rerun()
    st.divider()
    for msg in st.session_state.chat_history:
        if isinstance(msg, HumanMessage):
            st.caption(f"🗨️ {msg.content[:40]}...")

st.title("🤖🧠👾 InkSight PDF")
st.markdown(
    f"""
    <p style='font-size: 25px; color: #f7f7f7; margin-top: -20px;'>
        Your files talk here
    </p>
    """, 
    unsafe_allow_html=True
)
uploaded_file = st.file_uploader("Upload a PDF to begin", type="pdf")

if uploaded_file and (st.session_state.current_pdf != uploaded_file.name):
    with st.spinner("Analyzing PDF..."):
        chunks = process_pdf(uploaded_file)
        # FIX: Renamed function call to match brain.py
        st.session_state.agent_executor = setup_agent_with_pdf(chunks, uploaded_file.name)
        st.session_state.current_pdf = uploaded_file.name
    st.success(f"Loaded: {uploaded_file.name}")

for message in st.session_state.chat_history:
    role = "user" if isinstance(message, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(message.content)

if prompt := st.chat_input("Ask about the document or current news..."):
    if st.session_state.agent_executor:
        st.chat_message("user").markdown(prompt)

        with st.chat_message("assistant"):
            # Attach context to fix threading warnings
            ctx = get_script_run_ctx()
            st_callback = StreamlitCallbackHandler(st.container())
            
            response = st.session_state.agent_executor.invoke(
                {"messages": st.session_state.chat_history + [HumanMessage(content=prompt)]},
                config={"callbacks": [st_callback]}
            )
            
            # Extract final text content safely
            last_ai_msg = response["messages"][-1]
            if isinstance(last_ai_msg.content, list):
                final_answer = next((b["text"] for b in last_ai_msg.content if b.get("type") == "text"), "No text found.")
            else:
                final_answer = last_ai_msg.content
            
            st.markdown(final_answer)
        
        st.session_state.chat_history.append(HumanMessage(content=prompt))
        st.session_state.chat_history.append(AIMessage(content=final_answer))
    else:
        st.warning("Please upload a PDF file first!")