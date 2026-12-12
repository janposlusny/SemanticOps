"""Shared fixtures for tests that drive the service through its public operations."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from semanticops.cli import UPDATED_PROMPT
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

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = TransformationContract.from_yaml(ROOT / "contracts/customer_sentiment.yaml")
TID = CONTRACT.transformation_id
ACTORS = local_identities()
CONFIG = InferenceConfig(model_endpoint=CONTRACT.allowed_models[0])
REPLY = classify_text(text="Great", language="en", prompt_text=UPDATED_PROMPT, config=CONFIG)
SOURCE = load_source_jsonl(ROOT / "datasets/source_conversations.jsonl")


def open_service(
    path: Path,
    parent: SemanticOpsService | None = None,
    *,
    datasets_dir: Path = ROOT / "datasets",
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
    datasets_dir: Path = ROOT / "datasets",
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
