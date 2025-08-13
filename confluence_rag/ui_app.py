from __future__ import annotations

import streamlit as st

from confluence_rag.agent import answer_query


def main():
    st.set_page_config(page_title="Confluence RAG", page_icon="🗒️")
    st.title("Confluence Agentic RAG")
    query = st.text_input("Ask a question about your notes")
    if st.button("Search") or (query and st.session_state.get("_auto_search") != query):
        if query:
            st.session_state["_auto_search"] = query
            with st.spinner("Retrieving…"):
                ans = answer_query(query)
            st.subheader("Answer")
            st.write(ans.answer)
            st.subheader("Citations")
            for i, c in enumerate(ans.citations, start=1):
                st.markdown(f"[{i}] [{c.title} #{c.anchor}]({c.url})")


if __name__ == "__main__":
    main()

