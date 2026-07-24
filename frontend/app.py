"""
Streamlit UI for the RAG system. Talks to the FastAPI backend over HTTP.
Run the backend first (uvicorn app.main:app --reload), then:
    streamlit run frontend/app.py
"""
import streamlit as st
import requests

API_BASE = "http://localhost:8000"

st.set_page_config(page_title="Multi-Format RAG", page_icon="📚", layout="wide")
st.title("📚 Multi-Format RAG Assistant")
st.caption("Upload PDFs, DOCX, TXT, CSV, or Excel files — then ask questions grounded in their content. Runs fully locally via Ollama (llama3.2).")

# --- Sidebar: upload + sources ---
with st.sidebar:
    st.header("📂 Documents")

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "txt", "md", "csv", "xlsx", "xls"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Ingest documents", type="primary"):
        with st.spinner("Parsing, chunking, and embedding..."):
            files_payload = [
                ("files", (f.name, f.getvalue())) for f in uploaded_files
            ]
            try:
                resp = requests.post(f"{API_BASE}/upload", files=files_payload, timeout=300)
                resp.raise_for_status()
                result = resp.json()
                for item in result.get("ingested", []):
                    st.success(f"{item['file']} — {item['chunks']} chunks")
                for err in result.get("errors", []):
                    st.error(f"{err['file']}: {err['error']}")
            except requests.exceptions.ConnectionError:
                st.error("Can't reach backend. Is `uvicorn app.main:app` running on port 8000?")
            except Exception as e:
                st.error(f"Upload failed: {e}")

    st.divider()
    st.subheader("Ingested sources")
    try:
        sources = requests.get(f"{API_BASE}/sources", timeout=10).json().get("sources", [])
        if sources:
            for s in sources:
                st.write(f"• {s}")
        else:
            st.caption("No documents ingested yet.")
    except requests.exceptions.ConnectionError:
        st.caption("Backend not reachable.")

    if st.button("🗑️ Clear all documents"):
        try:
            requests.delete(f"{API_BASE}/reset", timeout=10)
            st.rerun()
        except Exception as e:
            st.error(str(e))

    st.divider()
    use_rewrite = st.checkbox("Enable query rewriting", value=True, help="Rewrites terse queries into more retrieval-friendly search text before embedding search.")

# --- Main: chat ---
if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn.get("sources"):
            with st.expander("Sources"):
                for s in turn["sources"]:
                    page = f", page {s['page']}" if s.get("page") not in (None, -1) else ""
                    st.write(f"- {s['source']}{page} (relevance: {s['score']})")

question = st.chat_input("Ask a question about your uploaded documents...")

if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving, re-ranking, and generating..."):
            try:
                resp = requests.post(
                    f"{API_BASE}/query",
                    json={"question": question, "use_query_rewrite": use_rewrite},
                    timeout=180,
                )
                resp.raise_for_status()
                data = resp.json()
                st.markdown(data["answer"])
                st.caption(f"⏱ {data['latency_seconds']}s")
                if data.get("sources"):
                    with st.expander("Sources"):
                        for s in data["sources"]:
                            page = f", page {s['page']}" if s.get("page") not in (None, -1) else ""
                            st.write(f"- {s['source']}{page} (relevance: {s['score']})")
                st.session_state.history.append({
                    "role": "assistant", "content": data["answer"], "sources": data.get("sources", [])
                })
            except requests.exceptions.ConnectionError:
                st.error("Can't reach backend. Is `uvicorn app.main:app` running on port 8000?")
            except Exception as e:
                st.error(f"Query failed: {e}")
