"""Check the persisted demo history and the two onboarding pipelines."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

from examples.onboarding import after_pipeline, before_pipeline
from semanticops.cli import INITIAL_PROMPT, UPDATED_PROMPT, run_milestone_a_demo
from semanticops.domain.invariants import assert_invariants
from semanticops.domain.models import AcceptanceEvidence, TransformationContract, local_identities
from semanticops.persistence import duckdb_dp, sqlite_cp
from semanticops.services.workflow import SemanticOpsService

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = TransformationContract.from_yaml(ROOT / "contracts/customer_sentiment.yaml")
ACTORS = local_identities()


def _open_demo(folder: Path) -> SemanticOpsService:
    return SemanticOpsService(
        cp_db_path=folder / "control_plane.sqlite",
        dp_db_path=folder / "data_plane.duckdb",
        datasets_dir=ROOT / "datasets",
    )


def test_demo_evaluations_and_frozen_releases(tmp_path: Path) -> None:
    folder = tmp_path / "demo"
    run_milestone_a_demo(folder)
    tid = CONTRACT.transformation_id
    with closing(_open_demo(folder)) as svc:
        updated, original = sqlite_cp.list_drafts(svc.cp_conn, tid)
        runs = sqlite_cp.list_evaluation_runs(svc.cp_conn, updated.draft_id)
        assert [r.dataset_kind for r in runs] == ["validation", "exploration"]
        for run in runs:
            assert run.executed_by == updated.created_by == ACTORS["alice"].user_id
            assert run.metrics.accuracy == 1 and run.mlflow_run_id

        first, second = duckdb_dp.list_publications(svc.dp_conn, tid)
        assert (first.generation, second.generation) == (1, 2)
        evidence = svc.get_acceptance_evidence_summary(ACTORS["bob"], second.release_id)
        assert isinstance(evidence, AcceptanceEvidence) and evidence.gate_passed
        assert evidence.metrics.valid_outputs == evidence.metrics.total_examples
        assert evidence.metrics.accuracy == 1
        baseline = svc.get_acceptance_evidence_summary(ACTORS["bob"], first.release_id)
        assert baseline and baseline.gate_passed
        failures = svc.get_acceptance_failure_details(ACTORS["dana"], baseline.evidence_id)
        assert failures and all(f.predicted_sentiment != f.expected_sentiment for f in failures)

        edited = svc.update_draft(
            ACTORS["alice"],
            draft_id=original.draft_id,
            prompt_text=UPDATED_PROMPT,
            inference_config=original.inference_config,
        )
        assert edited.prompt_text == updated.prompt_text == UPDATED_PROMPT
        assert sqlite_cp.list_drafts(svc.cp_conn, tid) == [edited, updated]
        frozen = sqlite_cp.get_manifest(svc.cp_conn, first.release_id)
        assert frozen.prompt_text == INITIAL_PROMPT
        assert (
            frozen.prompt_version
            != sqlite_cp.get_manifest(svc.cp_conn, second.release_id).prompt_version
        )
        assert_invariants(svc.cp_conn, svc.dp_conn, CONTRACT)


def test_onboarding_changes_only_third_party_complaints_and_fills_gaps(tmp_path: Path) -> None:
    folder = tmp_path / "demo"
    run_milestone_a_demo(folder, enable_mlflow=False)
    dp = folder / "data_plane.duckdb"
    before_pipeline.run_pipeline(dp)
    old = {r["conversation_id"]: r["sentiment"] for r in before_pipeline.read_legacy_outputs(dp)}
    with closing(_open_demo(folder)) as svc:
        first, _ = duckdb_dp.list_publications(svc.dp_conn, CONTRACT.transformation_id)
        results = svc.dp_conn.table("results").project("release_id, input_record_id, result_json")
        assert len(old) == 20
        assert old == {
            key: json.loads(value)["sentiment"]
            for release, key, value in results.fetchall()
            if release == first.release_id
        }
        svc.seed_source_data(
            ACTORS["carol"],
            [
                {
                    "conversation_id": "conv_021",
                    "language": "cs",
                    "text": "Skvělý nákup, vše proběhlo na jedničku!",
                    "updated_at": "2026-12-02T08:00:00Z",
                },
                {
                    "conversation_id": "conv_022",
                    "language": None,
                    "text": "Everything worked smoothly, super helpful!",
                    "updated_at": "2026-12-02T08:05:00Z",
                },
            ],
        )
    new = {"conv_021", "conv_022"}
    pending = after_pipeline.read_published_outputs(dp)
    assert {r["input_record_id"] for r in pending if r["result_status"] == "PENDING"} == new
    assert after_pipeline.run_pipeline(dp) == 2
    rows = after_pipeline.read_published_outputs(dp)
    assert all(r["result_status"] == "READY" for r in rows)
    current = {r["input_record_id"]: r["sentiment"] for r in rows}
    changed = {key for key, label in old.items() if current[key] != label}
    assert changed == {f"conv_{i:03}" for i in range(1, 6)}
    assert all(old[key] == "negative" and current[key] == "neutral" for key in changed)
    assert current["conv_013"] == current["conv_014"] == "negative"
    assert all(current[key] == "positive" for key in new)
    with closing(_open_demo(folder)) as svc:
        assert_invariants(svc.cp_conn, svc.dp_conn, CONTRACT)
