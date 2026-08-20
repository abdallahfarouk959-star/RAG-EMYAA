import streamlit as st
from rag import rag_query

st.set_page_config(
    page_title="Colorectal Cancer RAG",
    page_icon="🩺",
    layout="centered",
)

st.title("🩺 Colorectal Cancer RAG")
st.caption("Ask questions based only on the provided colorectal cancer document.")

with st.sidebar:
    st.header("Settings")
    k = st.slider("Number of retrieved chunks", min_value=1, max_value=10, value=5)
    st.markdown("---")
    st.info(
        "Answers are generated from the indexed document. "
        "The application does not intentionally use outside knowledge."
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.markdown(
                        f"- **{source['source']}** — Page {source['page']} "
                        f"(Chunk {source['chunk_id']})"
                    )

question = st.chat_input("Ask a question about the document...")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question,
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the document and generating an answer..."):
            try:
                result = rag_query(question, k=k)
                answer = result["answer"]
                sources = result["sources"]

                st.markdown(answer)

                if sources:
                    with st.expander("Sources"):
                        seen = set()
                        for source in sources:
                            key = (source["source"], source["page"])
                            if key in seen:
                                continue
                            seen.add(key)
                            st.markdown(
                                f"- **{source['source']}** — Page {source['page']} "
                                f"(Chunk {source['chunk_id']})"
                            )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })

            except Exception as e:
                error_message = f"Something went wrong: {e}"
                st.error(error_message)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                })
