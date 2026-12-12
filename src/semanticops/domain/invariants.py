"""Executable invariant assertions across control plane and data plane (Section 6)."""

from __future__ import annotations

import json
import sqlite3

import duckdb

from semanticops.domain.hashing import current_results_view_name
from semanticops.domain.models import AuthorisationKind, ManifestState, TransformationContract


def assert_invariants(
    cp_conn: sqlite3.Connection,
    dp_conn: duckdb.DuckDBPyConnection,
    contract: TransformationContract,
) -> None:
    """Assert core invariants against current control-plane and data-plane state."""
    tid = contract.transformation_id
    view_name = current_results_view_name(tid)

    # Fetch publication history ordered by generation.
    pubs = dp_conn.execute(
        """
        SELECT publication_id, generation, previous_generation, release_id,
               authorisation_id, authorisation_kind, execution_plan_id,
               execution_attempt_id, manifest_json
        FROM publication_history
        WHERE transformation_id = ?
        ORDER BY generation ASC
        """,
        [tid],
    ).fetchall()

    # Invariant 3: generation strictly increases from 1; publication_id unique.
    seen_pub_ids: set[str] = set()
    for idx, row in enumerate(pubs, start=1):
        pub_id, gen, prev_gen, *_ = row
        assert gen == idx, f"Invariant 3 violated: expected generation {idx}, got {gen}"
        assert prev_gen == idx - 1, (
            f"Invariant 3 violated: expected previous_generation {idx - 1}, got {prev_gen}"
        )
        assert pub_id not in seen_pub_ids, (
            f"Invariant 3 violated: duplicate publication_id {pub_id}"
        )
        seen_pub_ids.add(pub_id)

    # Check read model invariants when at least one publication exists.
    if pubs:
        current_release_id = pubs[-1][3]
        valid_attempt_ids = {
            r[0]
            for r in cp_conn.execute(
                "SELECT attempt_id FROM execution_attempts WHERE transformation_id = ?",
                (tid,),
            ).fetchall()
        }
        valid_prod_run_ids = {
            r[0]
            for r in dp_conn.execute(
                "SELECT run_id FROM production_runs WHERE transformation_id = ?",
                [tid],
            ).fetchall()
        }
        valid_producer_ids = valid_attempt_ids | valid_prod_run_ids

        view_rows = dp_conn.execute(
            f"""
            SELECT transformation_id, generation, release_id, input_record_id,
                   input_revision, result_json, execution_attempt_id, result_status
            FROM {view_name}
            """
        ).fetchall()

        # Invariant 1: published read model contains results of a single release only.
        for vrow in view_rows:
            assert vrow[2] == current_release_id, (
                f"Invariant 1 violated: mixed release {vrow[2]} != {current_release_id}"
            )
            if vrow[7] == "READY":
                assert vrow[5] is not None, "READY row missing result_json"
                # Invariant 9: every published result attributable to rev, release, attempt/run.
                assert vrow[4], "Invariant 9 violated: missing input_revision"
                assert vrow[2], "Invariant 9 violated: missing release_id"
                assert vrow[6] and vrow[6] in valid_producer_ids, (
                    f"Invariant 9 violated: unknown or missing producer id {vrow[6]!r}"
                )

        # Invariant 2: deleted / erased records never appear in published read model.
        erased_ids = {
            r[0] for r in dp_conn.execute("SELECT input_record_id FROM erased_records").fetchall()
        }
        view_ids = {vrow[3] for vrow in view_rows}
        assert erased_ids.isdisjoint(view_ids), (
            f"Invariant 2 violated: erased records present in view: {erased_ids & view_ids}"
        )

    # Invariants 4, 6, 7 across all publications and authorisations.
    for row in pubs:
        (
            pub_id,
            gen,
            prev_gen,
            release_id,
            auth_id,
            auth_kind,
            plan_id,
            attempt_id,
            manifest_json,
        ) = row

        manifest_row = cp_conn.execute(
            "SELECT state, submitted_by FROM manifests WHERE release_id = ?",
            (release_id,),
        ).fetchone()
        assert manifest_row is not None, f"Missing manifest {release_id} for publication {pub_id}"
        manifest_state, submitted_by = manifest_row

        auth_row = cp_conn.execute(
            """
            SELECT kind, actor_id, release_id, execution_plan_id, expected_generation
            FROM authorisations
            WHERE authorisation_id = ?
            """,
            (auth_id,),
        ).fetchone()
        assert auth_row is not None, f"Invariant 6 violated: missing authorisation {auth_id}"
        db_kind, approver_id, auth_release_id, auth_plan_id, expected_gen = auth_row
        assert db_kind == auth_kind, "Authorisation kind mismatch"
        assert auth_release_id == release_id, "Authorisation release mismatch"
        assert expected_gen == prev_gen, (
            f"Invariant 6 violated: expected_generation={expected_gen} != prev_gen={prev_gen}"
        )

        if auth_kind == AuthorisationKind.PUBLISH_NEW_RELEASE.value:
            # Invariant 4: rejected/withdrawn/superseded/unapproved/failed never published.
            assert manifest_state == ManifestState.APPROVED.value, (
                f"Invariant 4 violated: forward publication of {manifest_state} "
                f"manifest {release_id}"
            )
            assert attempt_id is not None, "Forward publication missing execution_attempt_id"
            att_row = cp_conn.execute(
                "SELECT state FROM execution_attempts WHERE attempt_id = ?",
                (attempt_id,),
            ).fetchone()
            assert att_row is not None and att_row[0] == "SUCCEEDED", (
                f"Invariant 4 violated: attempt {attempt_id} state is {att_row}"
            )
            # Invariant 7: non-self-approval when policy forbids it.
            if contract.approval_policy.forbid_self_approval:
                assert approver_id != submitted_by, (
                    f"Invariant 7 violated: self-approval by {approver_id}"
                )
        elif auth_kind == AuthorisationKind.ROLLBACK.value:
            assert gen > 1, "Rollback cannot be generation 1"

        # Verify embedded manifest_json matches release_id.
        embedded = json.loads(manifest_json)
        assert embedded["release_id"] == release_id

    # Invariant 8: cumulative recorded spend + reserved budget never exceeds plan budget.
    plans = cp_conn.execute(
        "SELECT plan_id, authorised_budget_usd FROM execution_plans WHERE transformation_id = ?",
        (tid,),
    ).fetchall()
    for plan_id, authorised_budget in plans:
        extra_budget_row = cp_conn.execute(
            """
            SELECT COALESCE(SUM(budget_amount_usd), 0.0)
            FROM authorisations
            WHERE execution_plan_id = ? AND kind = ?
            """,
            (plan_id, AuthorisationKind.CONTINUE_AFTER_BUDGET_EXHAUSTION.value),
        ).fetchone()
        total_authorised = float(authorised_budget) + float(extra_budget_row[0])
        spend_row = cp_conn.execute(
            """
            SELECT COALESCE(SUM(recorded_spend_usd + reserved_budget_usd), 0.0)
            FROM execution_attempts
            WHERE execution_plan_id = ?
            """,
            (plan_id,),
        ).fetchone()
        used = float(spend_row[0])
        assert used <= total_authorised + 1e-9, (
            f"Invariant 8 violated for plan {plan_id}: {used} > {total_authorised}"
        )

    # Invariant 5: committed results must be unique per logical key and parseable.
    dup_count = dp_conn.execute(
        """
        SELECT COUNT(*) FROM (
            SELECT transformation_id, input_record_id, input_revision, release_id
            FROM results
            GROUP BY 1, 2, 3, 4
            HAVING COUNT(*) > 1
        )
        """
    ).fetchone()
    assert dup_count is not None and dup_count[0] == 0, "Invariant 5 violated: duplicate result key"
