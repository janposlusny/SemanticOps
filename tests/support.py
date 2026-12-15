"""Shared fixtures for tests that drive the service through its public operations."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from semanticops.cli import DEMO_DATA, UPDATED_PROMPT
from semanticops.domain.invariants import assert_invariants
from semanticops.domain.models import (
    ExecutionIntent,
    InferenceConfig,
    TransformationContract,
    local_identities,
)
from semanticops.inference.fake import classify_text
from semanticops.persistence import duckdb_dp, sqlite_cp
from semanticops.services.worker import ExecutionWorker
from semanticops.services.workflow import SemanticOpsService, load_source_jsonl

if TYPE_CHECKING:
    import sqlite3

    import duckdb

CONTRACT = TransformationContract.from_yaml(DEMO_DATA / "customer_sentiment.yaml")
TID = CONTRACT.transformation_id
ACTORS = local_identities()
CONFIG = InferenceConfig(model_endpoint=CONTRACT.allowed_models[0])
REPLY = classify_text(text="Great", language="en", prompt_text=UPDATED_PROMPT, config=CONFIG)
SOURCE = load_source_jsonl(DEMO_DATA / "source_conversations.jsonl")


def open_service(
    path: Path,
    parent: SemanticOpsService | None = None,
    *,
    datasets_dir: Path = DEMO_DATA,
    mlflow_dir: Path | None = None,
) -> SemanticOpsService:
    return SemanticOpsService(
        cp_db_path=path / "cp.sqlite",
        dp_db_path=path / "dp.duckdb",
        datasets_dir=datasets_dir,
        mlflow_dir=mlflow_dir,
        dp_conn=parent.dp_conn.cursor() if parent else None,
        owns_dp_conn=True,
    )


@contextmanager
def workspace(
    path: Path,
    contract: TransformationContract = CONTRACT,
    rows: int = 5,
    datasets_dir: Path = DEMO_DATA,
    mlflow_dir: Path | None = None,
) -> Iterator[SemanticOpsService]:
    """Register the contract and seed source rows, then check every invariant on exit."""
    with closing(open_service(path, datasets_dir=datasets_dir, mlflow_dir=mlflow_dir)) as svc:
        svc.register_contract(ACTORS["carol"], contract)
        svc.seed_source_data(ACTORS["carol"], SOURCE[:rows])
        yield svc
        latest = sqlite_cp.get_latest_contract(svc.cp_conn, contract.transformation_id)
        assert_invariants(svc.cp_conn, svc.dp_conn, latest)


def draft(svc: SemanticOpsService, prompt: str = UPDATED_PROMPT) -> str:
    return svc.create_draft(
        ACTORS["alice"], transformation_id=TID, prompt_text=prompt, inference_config=CONFIG
    ).draft_id


def approved(
    svc: SemanticOpsService, prompt: str = UPDATED_PROMPT, budget: float = 5
) -> ExecutionIntent:
    manifest, evidence, plan = svc.submit_manifest_and_plan(
        ACTORS["alice"], draft_id=draft(svc, prompt), authorised_budget_usd=budget
    )
    _, intent = svc.approve_manifest(
        ACTORS["bob"],
        release_id=manifest.release_id,
        plan_id=plan.plan_id,
        evidence_id=evidence.evidence_id,
        reason="reviewed",
    )
    return intent


def publish(svc: SemanticOpsService, prompt: str = UPDATED_PROMPT, arrivals: int = 0) -> str:
    intent = approved(svc, prompt)
    assert ExecutionWorker(svc).process_once().published_generation
    for i in range(arrivals):
        duckdb_dp.insert_late_arrival(
            svc.dp_conn, conversation_id=f"new_{i}", language="en", text="Great"
        )
    return intent.release_id


@contextmanager
def frozen_publication_status(cp: sqlite3.Connection) -> Iterator[None]:
    """Leave publication intents as a process that died before updating them would."""
    cp.execute("""
        CREATE TEMP TRIGGER frozen_publication_status
        BEFORE UPDATE OF status ON intents WHEN old.kind = 'publication'
        BEGIN SELECT RAISE(ABORT, 'injected crash before the status update'); END
    """)
    try:
        yield
    finally:
        cp.execute("DROP TRIGGER temp.frozen_publication_status")


@contextmanager
def read_only_history(dp: duckdb.DuckDBPyConnection) -> Iterator[None]:
    """Shadow publication_history with a view so the real commit fails at its INSERT."""
    dp.execute("CREATE TEMP VIEW publication_history AS SELECT * FROM dp.main.publication_history")
    try:
        yield
    finally:
        dp.execute("DROP VIEW temp.main.publication_history")


def claim(svc: SemanticOpsService, intent_id: str) -> dict[str, Any]:
    """Claim an intent as a worker would, for tests that drive one execution step directly."""
    claimed = sqlite_cp.claim_next_execution_intent(
        svc.cp_conn, worker_id="test-worker", intent_id=intent_id
    )
    assert claimed is not None
    return {"worker_id": "test-worker", "claim_generation": claimed.claim_generation}
