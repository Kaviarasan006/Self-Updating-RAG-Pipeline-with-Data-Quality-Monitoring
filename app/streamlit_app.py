"""
app/streamlit_app.py

Two-tab Streamlit app:
  1. Chat — ask questions, answered via RAG over the live vector store.
  2. Pipeline Monitoring — dashboard reading from the SQLite metrics
     store: ingestion history, embedding drift over time, and retrieval
     eval scores over time. This is the "ops view" a data team would
     actually want next to the user-facing chat.
"""
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import settings
from monitoring.metrics_store import fetch_recent
from monitoring.retrieval_eval import retrieve

st.set_page_config(page_title="Self-Updating RAG", layout="wide")
st.title("Self-Updating RAG Pipeline")

tab_chat, tab_monitor = st.tabs(["💬 Chat", "📊 Pipeline Monitoring"])

# ---------------------------------------------------------------- Chat tab
with tab_chat:
    st.caption("Answers are grounded in the live document index, refreshed on a schedule.")

    question = st.text_input("Ask a question about the knowledge base")

    if question:
        with st.spinner("Retrieving relevant context..."):
            hits = retrieve(question)

        if not hits:
            st.warning("No documents indexed yet — run the pipeline first (`python -m pipeline.chunk_embed`).")
        else:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if api_key:
                import anthropic
                client = anthropic.Anthropic(api_key=api_key)
                context = "\n---\n".join(h["text"] for h in hits)
                prompt = (
                    f"Answer the question using only the context below. "
                    f"If the answer isn't in the context, say so.\n\n"
                    f"Context:\n{context}\n\nQuestion: {question}"
                )
                response = client.messages.create(
                    model=settings.LLM_MODEL_NAME,
                    max_tokens=500,
                    messages=[{"role": "user", "content": prompt}],
                )
                st.markdown("### Answer")
                st.write(response.content[0].text)
            else:
                st.info("Set ANTHROPIC_API_KEY to enable generated answers. Showing raw retrieved chunks instead.")

            with st.expander("Retrieved chunks (sources)"):
                for h in hits:
                    st.markdown(f"**{h['source']}** · distance={h['distance']:.3f}")
                    st.text(h["text"][:500])
                    st.divider()

# ----------------------------------------------------------- Monitoring tab
with tab_monitor:
    st.caption("Live view of pipeline runs, embedding drift, and retrieval quality over time.")

    col1, col2, col3 = st.columns(3)

    runs = fetch_recent("pipeline_runs", limit=30)
    drift = fetch_recent("drift_scores", limit=30)
    evals = fetch_recent("retrieval_evals", limit=30)

    with col1:
        st.metric("Pipeline runs logged", len(runs))
        if runs:
            st.metric("Chunks upserted (last run)", runs[0]["chunks_upserted"])

    with col2:
        if drift:
            latest_drift = drift[0]["cosine_distance_from_baseline"]
            st.metric("Latest embedding drift", f"{latest_drift:.3f}",
                       delta="ALERT" if drift[0]["alert_triggered"] else "OK")
        else:
            st.metric("Latest embedding drift", "no data")

    with col3:
        if evals:
            st.metric("Latest precision@k", f"{evals[0]['precision_at_k']:.2f}",
                       delta="ALERT" if evals[0]["alert_triggered"] else "OK")
        else:
            st.metric("Latest precision@k", "no data")

    st.subheader("Ingestion history")
    if runs:
        df_runs = pd.DataFrame(runs)[["run_at", "new_docs", "deleted_docs", "quarantined_docs", "chunks_upserted"]]
        st.dataframe(df_runs, use_container_width=True)
    else:
        st.info("No pipeline runs logged yet.")

    st.subheader("Embedding drift over time")
    if drift:
        df_drift = pd.DataFrame(drift)[["run_at", "cosine_distance_from_baseline"]].iloc[::-1]
        df_drift["run_at"] = pd.to_datetime(df_drift["run_at"])
        st.line_chart(df_drift.set_index("run_at"))
    else:
        st.info("No drift scores logged yet.")

    st.subheader("Retrieval quality over time")
    if evals:
        df_eval = pd.DataFrame(evals)[["run_at", "precision_at_k", "recall_at_k"]].iloc[::-1]
        df_eval["run_at"] = pd.to_datetime(df_eval["run_at"])
        st.line_chart(df_eval.set_index("run_at"))
    else:
        st.info("No retrieval evals logged yet.")

    st.subheader("Data quality quarantine log")
    quarantine_files = list(settings.QUARANTINE_DIR.glob("*"))
    if quarantine_files:
        st.write([f.name for f in quarantine_files])
    else:
        st.info("Nothing quarantined.")
