# Self-Updating RAG Pipeline with Data Quality Monitoring

A production-style RAG system that ingests new documents on a schedule, tracks
data freshness and embedding drift, and logs retrieval quality over time —
demonstrating data-engineering/orchestration maturity on top of a standard
RAG stack.

## Why this project

Most RAG demos answer questions over a static document dump. This one treats
the knowledge base as a living thing: new docs arrive, old ones go stale,
embeddings drift as the underlying model or data distribution shifts, and
retrieval quality needs to be watched the way you'd watch any production
data pipeline.

## Architecture

```
                ┌─────────────────────┐
                │   Source documents   │  (folder watch / API / S3 bucket)
                └──────────┬───────────┘
                           │
                  ┌────────▼─────────┐
                  │  Airflow DAG      │  scheduled every N hours
                  │  (orchestration)  │
                  └────────┬──────────┘
       ┌───────────────────┼────────────────────┐
       ▼                   ▼                     ▼
┌─────────────┐   ┌─────────────────┐   ┌──────────────────┐
│  Ingest &    │   │  Chunk + Embed  │   │  Data Quality      │
│  dedupe new  │──▶│  new/changed    │──▶│  Checks            │
│  documents   │   │  docs only      │   │  (freshness, dupes,│
└─────────────┘   └────────┬─────────┘   │   schema, nulls)   │
                            │             └──────────┬─────────┘
                            ▼                        │
                  ┌──────────────────┐               │
                  │  Vector Store     │◀──────────────┘
                  │  (Chroma/pgvector)│
                  └────────┬──────────┘
                            │
                  ┌─────────▼─────────┐
                  │  Embedding Drift   │  compares centroid /
                  │  Monitor           │  distribution vs baseline
                  └────────┬───────────┘
                            │
                  ┌─────────▼─────────┐
                  │  Retrieval Eval    │  nightly eval set run,
                  │  Logger (RAGAS-    │  precision/recall/
                  │  style metrics)    │  faithfulness logged
                  └────────┬───────────┘
                            │
                  ┌─────────▼─────────┐
                  │  Streamlit App     │  chat UI + live
                  │  + Monitoring Tab  │  pipeline health dashboard
                  └────────────────────┘
```

## Project layout

```
self-updating-rag/
├── config/
│   └── settings.py          # central config (paths, thresholds, model names)
├── data/
│   ├── raw/                 # incoming documents land here
│   └── processed/           # manifest of what's already been ingested
├── pipeline/
│   ├── ingest.py            # detect new/changed/deleted docs
│   ├── chunk_embed.py       # chunking + embedding + upsert to vector store
│   └── quality_checks.py    # data quality rules (freshness, dupes, nulls)
├── monitoring/
│   ├── drift_monitor.py     # embedding distribution drift detection
│   ├── retrieval_eval.py    # retrieval quality scoring against eval set
│   └── metrics_store.py     # lightweight SQLite metrics log
├── airflow_dags/
│   └── rag_refresh_dag.py   # scheduled DAG wiring it all together
├── evals/
│   └── eval_set.jsonl       # question -> expected_doc_id pairs for scoring
├── app/
│   └── streamlit_app.py     # chat UI + monitoring dashboard
├── tests/
│   └── test_quality_checks.py
└── requirements.txt
```

## How the "self-updating" part works

1. `ingest.py` hashes every file in `data/raw/` and compares against a
   manifest (`data/processed/manifest.json`). Only new or changed files are
   passed downstream — this avoids re-embedding the whole corpus every run.
2. `chunk_embed.py` chunks only those files, embeds them, and upserts into
   the vector store, tagging each chunk with `ingested_at` and a content
   hash so stale versions can be retired.
3. `quality_checks.py` runs before anything is upserted: empty files,
   duplicate content, encoding errors, and missing metadata are flagged and
   quarantined rather than silently ingested.
4. `drift_monitor.py` runs after each batch: it compares the centroid and
   spread of newly embedded chunks against a stored baseline embedding
   distribution. A large shift (cosine distance over a threshold) raises an
   alert — this can mean the embedding model changed, or the new documents
   are topically very different from the existing corpus.
5. `retrieval_eval.py` runs a fixed eval set of questions nightly against
   the live index and logs precision@k, recall@k, and an LLM-judged
   faithfulness score, so retrieval quality regressions are caught
   automatically rather than discovered by users.
6. All of this writes to a small SQLite metrics store that the Streamlit
   dashboard reads from, so you get a live "pipeline health" view next to
   the chat interface.

## Running it

```bash
pip install -r requirements.txt

# one-off manual pipeline run (what the Airflow DAG calls on a schedule)
python -m pipeline.ingest
python -m pipeline.chunk_embed
python -m monitoring.drift_monitor
python -m monitoring.retrieval_eval

# launch the app
streamlit run app/streamlit_app.py
```

To run on a real schedule, point Airflow at `airflow_dags/rag_refresh_dag.py`
(set `AIRFLOW_HOME` and drop the file in your `dags/` folder), or replace the
DAG with a simple cron job calling the same four scripts in order.

## What this demonstrates on a resume

- Incremental ingestion (hashing/dedup) instead of full reprocessing
- Data quality gates before data enters a retrieval system
- Embedding/data drift detection — a concept usually only seen in MLOps
- Automated retrieval evaluation (precision/recall/faithfulness) tracked
  over time, not just a one-time eval
- Orchestration (Airflow DAG) and a lightweight metrics store, i.e. the
  "data engineering" half of an AI/data hybrid role
- A user-facing chat app plus an internal monitoring dashboard, showing you
  can build for both end users and stakeholders/ops
