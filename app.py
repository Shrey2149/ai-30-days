import streamlit as st 
from rag import ingest, answer

st.title("Chat with my docs")

uploaded = st.file_uploader("Upload a pdf", type="pdf")

if uploaded and "ingested" not in st.session_state:
    with open("uploaded.pdf", "wb") as f:
        f.write(uploaded.getbuffer())
    n = ingest("uploaded.pdf")
    st.session_state.ingested = True
    st.success(f"Successfully ingested {n} chunks.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    st.chat_message(m["role"]).write(m["content"])

if q := st.chat_input("Ask something about your doc"):
    st.chat_message("user").write(q)
    st.session_state.messages.append({"role": "user", "content": q})
    ans, src = answer(q)
    with st.chat_message("assistant"):
        st.write(ans)
        with st.expander("Sources"):
            for s in src:
                st.write(s)
    st.session_state.messages.append({"role": "assistant", "content": ans})

