"""
airflow_dags/rag_refresh_dag.py

Scheduled Airflow DAG that runs the self-updating RAG pipeline every 6
hours: ingest new/changed docs -> quality checks -> chunk & embed ->
drift monitor -> retrieval eval. Each step is a separate task so failures
are isolated and retried independently, and you get task-level
observability in the Airflow UI.

To use: copy/symlink this file into your Airflow `dags/` folder and make
sure the project root is on PYTHONPATH (or pip install the project as a
package).
"""
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

default_args = {
    "owner": "data-team",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}


def _task_ingest(**context):
    from pipeline.ingest import run as ingest_run
    changes = ingest_run()
    context["ti"].xcom_push(key="changes", value={
        "to_process": changes["to_process"],
        "deleted": changes["deleted"],
        "current_hashes": changes["current_hashes"],
    })


def _task_quality_checks(**context):
    from pipeline.quality_checks import run_quality_checks
    changes = context["ti"].xcom_pull(key="changes", task_ids="ingest")
    report = run_quality_checks(changes["to_process"])
    context["ti"].xcom_push(key="quality_report", value={
        "passed": report.passed,
        "quarantined": report.quarantined,
    })


def _task_chunk_embed(**context):
    from pipeline.chunk_embed import embed_and_upsert, remove_deleted
    from pipeline.ingest import update_manifest
    from monitoring.metrics_store import log_pipeline_run

    changes = context["ti"].xcom_pull(key="changes", task_ids="ingest")
    quality_report = context["ti"].xcom_pull(key="quality_report", task_ids="quality_checks")

    n_chunks = embed_and_upsert(quality_report["passed"], changes["current_hashes"])
    remove_deleted(changes["deleted"])
    update_manifest(quality_report["passed"], changes["current_hashes"], changes["deleted"])

    log_pipeline_run(
        new_docs=len(changes["to_process"]),
        changed_docs=0,
        deleted_docs=len(changes["deleted"]),
        quarantined_docs=len(quality_report["quarantined"]),
        chunks_upserted=n_chunks,
    )


def _task_drift_monitor(**context):
    from monitoring.drift_monitor import run as drift_run
    result = drift_run()
    if result.get("alert"):
        # Hook in your alerting channel of choice (Slack webhook, PagerDuty, email operator, etc.)
        print("ALERT: embedding drift threshold exceeded:", result)


def _task_retrieval_eval(**context):
    from monitoring.retrieval_eval import run as eval_run
    result = eval_run()
    if result.get("alert"):
        print("ALERT: retrieval quality below threshold:", result)


with DAG(
    dag_id="rag_self_update_pipeline",
    description="Ingest, embed, and monitor a self-updating RAG knowledge base",
    default_args=default_args,
    schedule_interval=timedelta(hours=6),
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["rag", "data-quality", "monitoring"],
) as dag:

    ingest = PythonOperator(task_id="ingest", python_callable=_task_ingest)
    quality_checks = PythonOperator(task_id="quality_checks", python_callable=_task_quality_checks)
    chunk_embed = PythonOperator(task_id="chunk_embed", python_callable=_task_chunk_embed)
    drift_monitor = PythonOperator(task_id="drift_monitor", python_callable=_task_drift_monitor)
    retrieval_eval = PythonOperator(task_id="retrieval_eval", python_callable=_task_retrieval_eval)

    ingest >> quality_checks >> chunk_embed >> [drift_monitor, retrieval_eval]
