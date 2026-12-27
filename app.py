# 启动: uv run streamlit run app.py
import streamlit as st
from rag import Rag

st.set_page_config(page_title="就业规则问答")
st.title("就业规则问答")


@st.cache_resource(show_spinner="正在加载模型…")
def load_rag():
    return Rag()


def show(message):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("查看检索到的原文"):
                for r in message["sources"]:
                    st.caption(r["type"])
                    st.text(r["content"])


rag = load_rag()
history = st.session_state.setdefault("history", [])

if st.sidebar.button("清空对话"):
    history.clear()

for m in history:
    show(m)

if question := st.chat_input("请输入问题（中文 / 日本語 / English）"):
    show({"role": "user", "content": question})
    try:
        with st.spinner("查询中…"):
            answer, sources = rag.ask(question, history)
    except Exception as e:
        st.error(f"调用失败: {e}")
    else:
        reply = {"role": "assistant", "content": answer, "sources": sources}
        history += [{"role": "user", "content": question}, reply]
        show(reply)
