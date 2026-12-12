"""Executable invariants across the local control and data planes."""

from __future__ import annotations

import sqlite3

import duckdb

from semanticops.domain.hashing import current_results_view_name
from semanticops.domain.models import TransformationContract
from semanticops.domain.money import usd_to_micros_floor


def assert_invariants(
    cp_conn: sqlite3.Connection,
    dp_conn: duckdb.DuckDBPyConnection,
    contract: TransformationContract,
) -> None:
    """Return only counterexamples from each store. Cross the boundary with IDs and metadata."""
    tid = contract.transformation_id
    bad_history = dp_conn.execute(
        """
        SELECT publication_id FROM publication_history WHERE transformation_id = ?
        QUALIFY generation <> row_number() OVER (ORDER BY generation)
             OR previous_generation <> generation - 1
             OR count(*) OVER (PARTITION BY publication_id) <> 1
             OR json_extract_string(manifest_json, '$.release_id') IS DISTINCT FROM release_id
        LIMIT 1
        """,
        [tid],
    ).fetchone()
    assert not bad_history, f"Invariant 3 violated: invalid publication history {bad_history}"

    history = dp_conn.execute(
        """
        SELECT to_json(list(p)) FROM (
            SELECT publication_id, previous_generation, release_id,
                   authorisation_id, authorisation_kind, execution_plan_id, execution_attempt_id
            FROM publication_history WHERE transformation_id = ?
        ) p
        """,
        [tid],
    ).fetchone()
    if history and history[0]:
        bad_approval = cp_conn.execute(
            """
            WITH pubs AS (
                SELECT value ->> '$.publication_id' AS pub_id, value ->> '$.release_id' AS release,
                       value ->> '$.authorisation_id' AS auth,
                       value ->> '$.authorisation_kind' AS kind,
                       value ->> '$.execution_plan_id' AS plan,
                       value ->> '$.execution_attempt_id' AS attempt,
                       value ->> '$.previous_generation' AS prev
                FROM json_each(?)
            )
            SELECT p.pub_id FROM pubs p
            LEFT JOIN manifests m ON m.release_id = p.release
            LEFT JOIN authorisations a ON a.authorisation_id = p.auth
            LEFT JOIN execution_attempts x ON x.attempt_id = p.attempt
            WHERE m.release_id IS NULL OR a.authorisation_id IS NULL
               OR a.kind <> p.kind OR a.release_id <> p.release
               OR a.expected_generation IS NOT p.prev
               OR (p.kind = 'ROLLBACK' AND p.prev = 0)
               OR (p.kind = 'PUBLISH_NEW_RELEASE' AND (
                    m.state <> 'APPROVED' OR x.state IS NOT 'SUCCEEDED'
                    OR x.release_id <> p.release OR x.execution_plan_id IS NOT p.plan
                    OR a.execution_plan_id IS NOT p.plan OR (? AND a.actor_id = m.submitted_by)
               ))
            LIMIT 1
            """,
            (history[0], contract.approval_policy.forbid_self_approval),
        ).fetchone()
        assert not bad_approval, f"Invariants 4/6/7 violated: invalid approval {bad_approval}"

        attempts = cp_conn.execute(
            "SELECT attempt_id FROM execution_attempts WHERE transformation_id = ?", (tid,)
        )
        bad_result = dp_conn.execute(
            f"""
            WITH producers AS (
                SELECT run_id AS id FROM production_runs WHERE transformation_id = ?
                UNION ALL SELECT unnest(?::VARCHAR[])
            )
            SELECT v.input_record_id FROM {current_results_view_name(tid)} v
            LEFT JOIN erased_records e USING (input_record_id)
            LEFT JOIN producers p ON p.id = v.execution_attempt_id
            WHERE e.input_record_id IS NOT NULL
               OR v.release_id IS DISTINCT FROM (
                   SELECT release_id FROM publication_history
                   WHERE transformation_id = ? ORDER BY generation DESC LIMIT 1
               )
               OR (v.result_status = 'READY' AND (
                   v.result_json IS NULL OR coalesce(v.input_revision, '') = ''
                   OR v.release_id = '' OR coalesce(p.id, '') = ''
               ))
            LIMIT 1
            """,
            [tid, [row[0] for row in attempts], tid],
        ).fetchone()
        assert not bad_result, f"Invariants 1/2/9 violated: invalid published row {bad_result}"

    duplicate = dp_conn.execute(
        """
        SELECT input_record_id FROM results
        GROUP BY transformation_id, input_record_id, input_revision, release_id
        HAVING count(*) > 1 OR NOT bool_and(json_valid(result_json)) LIMIT 1
        """
    ).fetchone()
    assert not duplicate, f"Invariant 5 violated: duplicate or invalid result {duplicate}"

    # Floor each individual grant with the same decimal conversion used at reservation time.
    cp_conn.create_function("usd_to_micros_floor", 1, usd_to_micros_floor, deterministic=True)
    over_budget = cp_conn.execute(
        """
        WITH extensions AS (
            SELECT execution_plan_id, sum(usd_to_micros_floor(budget_amount_usd)) AS extra,
                   max(created_at) AS granted
            FROM authorisations WHERE kind = 'CONTINUE_AFTER_BUDGET_EXHAUSTION'
              AND budget_amount_usd IS NOT NULL GROUP BY execution_plan_id
        ), spend AS (
            SELECT execution_plan_id, sum(reserved_budget_micros) AS reserved,
                   sum(confirmed_spend_micros + uncertain_spend_micros
                       + reserved_budget_micros) AS used,
                   max(cost_bound_violated) AS violated, max(cost_bound_violated_at) AS violation,
                   max(started_at) AS latest_start
            FROM execution_attempts GROUP BY execution_plan_id
        )
        SELECT plan_id FROM execution_plans p
        JOIN spend s ON s.execution_plan_id = p.plan_id
        LEFT JOIN extensions e ON e.execution_plan_id = p.plan_id
        WHERE p.transformation_id = ?
          AND used > usd_to_micros_floor(authorised_budget_usd) + coalesce(extra, 0)
          AND (NOT violated OR (violation IS NOT NULL AND coalesce(granted, '') <= violation
               AND (reserved > 0 OR latest_start > violation)))
        LIMIT 1
        """,
        (tid,),
    ).fetchone()
    assert not over_budget, f"Invariant 8 violated: plan budget or overrun halt {over_budget}"

    over_daily = dp_conn.execute(
        """
        WITH runs AS (
            SELECT *,
                   confirmed_spend_micros + uncertain_spend_micros + reserved_budget_micros AS used
            FROM production_runs WHERE transformation_id = ?
        )
        SELECT spend_date FROM runs GROUP BY spend_date
        HAVING sum(used) > ? AND (
            NOT bool_or(cost_bound_violated) OR sum(reserved_budget_micros) > 0
            OR max(started_at) FILTER (WHERE used > 0) > max(cost_bound_violated_at)
        ) LIMIT 1
        """,
        [tid, usd_to_micros_floor(contract.production_execution_policy.max_daily_cost)],
    ).fetchone()
    assert not over_daily, f"Invariant 8 violated: daily budget or overrun halt {over_daily}"
