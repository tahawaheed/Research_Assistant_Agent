import streamlit as st

from research import PIPELINE, ask_question


st.set_page_config(
    page_title="Research Assistant",
    page_icon=":mag:",
    layout="wide",
)

st.title("Research Assistant")
st.caption("Ask a question and search local documents with optional web support.")

with st.sidebar:
    st.subheader("System")
    st.write(f"Model: `{PIPELINE['model']}`")
    st.write(f"Documents loaded: `{len(PIPELINE['documents'])}`")
    st.write(f"Chunks indexed: `{len(PIPELINE['chunks'])}`")

if "history" not in st.session_state:
    st.session_state.history = []

for item in st.session_state.history:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])

query = st.chat_input("Ask a research question")

if query:
    st.session_state.history.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Researching..."):
            result = ask_question(query)
        st.markdown(result["final_answer"])
        st.caption(f"Relevance score: {result['grade']}/5")

    st.session_state.history.append(
        {
            "role": "assistant",
            "content": f"{result['final_answer']}\n\nRelevance score: {result['grade']}/5",
        }
    )
