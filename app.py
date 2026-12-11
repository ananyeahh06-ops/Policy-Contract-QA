import streamlit as st
from rag.core import Index, answer

st.set_page_config(page_title="Policy Q and A", page_icon="📄")
st.title("📄 Policy and Contract Q&A")

if "index" not in st.session_state:
    st.session_state.index = Index.load()
    st.session_state.chat = []
index = st.session_state.index

with st.sidebar:
    st.header("Document")
    up = st.file_uploader("Upload PDF", type="pdf")
    if up and up.name not in index.docs():
        with st.spinner("Chunking and embedding locally..."):
            n = index.add_pdf(up, up.name)
            index.save()
        st.success(f"{up.name}: {n} chunks indexed")
    for d in index.docs():
        st.write("✅", d, "- indexed and ready")
    st.caption("Pages are split into chunks and indexed locally.")

for m in st.session_state.chat:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            for s in m["sources"]:
                with st.expander(f"Source · page {s['page']} · {s['doc']}"):
                    st.write(s["text"])

if q := st.chat_input("Ask about this document"):
    st.session_state.chat.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    if not index.chunks:
        res = {"found": False, "answer": "Upload a PDF first.", "sources": []}
    else:
        with st.spinner("Searching..."):
            res = answer(index, q)
    with st.chat_message("assistant"):
        if res["found"]:
            st.markdown(res["answer"])
            for s in res["sources"]:
                with st.expander(f"Source · page {s['page']} · {s['doc']}"):
                    st.write(s["text"])
        else:
            st.warning(res["answer"])
            st.caption("No passage matched closely enough, so the app declines instead of guessing.")
    st.session_state.chat.append({"role": "assistant", "content": res["answer"],
                                  "sources": res["sources"]})
