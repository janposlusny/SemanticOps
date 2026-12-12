"""Phase 2 Verification 2: Delta Serializable concurrency for publication & production tables."""

from __future__ import annotations

import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from databricks.sdk import WorkspaceClient

from scripts.phase2_verify._sql import execute_sql, execute_sql_with_meta


def _run_concurrent(callables: list) -> tuple[list[tuple[str, str]], bool]:
    """Execute callables concurrently behind a threading.Barrier and report overlap."""
    barrier = threading.Barrier(len(callables))
    starts: list[int] = [0] * len(callables)
    ends: list[int] = [0] * len(callables)
    results: list[tuple[str, str]] = [("", "")] * len(callables)

    def _runner(idx: int, fn) -> None:
        barrier.wait(timeout=30)
        starts[idx] = time.monotonic_ns()
        try:
            results[idx] = fn()
        finally:
            ends[idx] = time.monotonic_ns()

    with ThreadPoolExecutor(max_workers=len(callables)) as pool:
        futs = [pool.submit(_runner, i, fn) for i, fn in enumerate(callables)]
        for f in futs:
            f.result()

    overlapped = max(starts) < min(ends)
    return results, overlapped


def _short_err(exc: Exception) -> tuple[str, str]:
    msg = str(exc).splitlines()[0]
    stmt_id = "unknown"
    if "statement_id=" in msg:
        after = msg.split("statement_id=", 1)[1]
        stmt_id = after.split(")", 1)[0].split(":", 1)[0]
    return f"CONFLICT: {msg[:140]}", stmt_id


def main() -> int:  # noqa: C901, PLR0915
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True)
    parser.add_argument("--warehouse-id", required=True)
    parser.add_argument("--catalog", default="workspace")
    parser.add_argument("--schema", default="semanticops_phase2_verify")
    args = parser.parse_args()

    print(f"[{datetime.now(UTC).isoformat()}] Starting Delta concurrency stress tests")
    print(f"Target schema: {args.catalog}.{args.schema}")

    w = WorkspaceClient(profile=args.profile)
    fq_schema = f"{args.catalog}.{args.schema}"
    pub_serial = f"{fq_schema}.pub_history_serializable"
    pub_default = f"{fq_schema}.pub_history_default_control"
    prod_serial = f"{fq_schema}.prod_runs_serializable"

    execute_sql(w, args.warehouse_id, f"CREATE SCHEMA IF NOT EXISTS {fq_schema}")
    try:
        # ------------------------------------------------------------------
        # 2A: publication_history (Serializable, DVs=false) - 25 rounds x 4 writers
        # ------------------------------------------------------------------
        execute_sql(w, args.warehouse_id, f"DROP TABLE IF EXISTS {pub_serial}")
        _, c2a_stmt = execute_sql_with_meta(
            w,
            args.warehouse_id,
            f"""
            CREATE TABLE {pub_serial} (
                transformation_id STRING NOT NULL,
                generation INT NOT NULL,
                previous_generation INT NOT NULL,
                publication_id STRING NOT NULL,
                release_id STRING NOT NULL
            ) USING DELTA
            TBLPROPERTIES (
                'delta.isolationLevel' = 'Serializable',
                'delta.enableDeletionVectors' = 'false'
            )
            """,
        )
        execute_sql(
            w,
            args.warehouse_id,
            f"ALTER TABLE {pub_serial} ADD CONSTRAINT chk_gen CHECK (generation >= 1)",
        )
        execute_sql(
            w,
            args.warehouse_id,
            f"ALTER TABLE {pub_serial} ADD CONSTRAINT chk_prev "
            "CHECK (previous_generation = generation - 1)",
        )
        execute_sql(
            w,
            args.warehouse_id,
            f"INSERT INTO {pub_serial} VALUES ('t1', 1, 0, 'pub_1', 'rel_1')",
        )

        print(
            f"\n=== Experiment 2A: publication_history (Serializable, DVs=false) "
            f"[create_stmt={c2a_stmt}] ==="
        )
        overlap_2a = 0
        conflicts_2a = 0
        commits_2a = 0
        rounds_2a = 25
        writers = ("A", "B", "C", "D")

        for rnd in range(1, rounds_2a + 1):
            curr_rows = execute_sql(
                w,
                args.warehouse_id,
                f"SELECT COALESCE(MAX(generation), 0) FROM {pub_serial} "
                "WHERE transformation_id = 't1'",
            )
            expected_gen = int(curr_rows[0][0])
            next_gen = expected_gen + 1

            def _make_pub_writer(
                tag: str, r: int = rnd, exp_g: int = expected_gen, nxt_g: int = next_gen
            ):
                def _attempt() -> tuple[str, str]:
                    sql = f"""
                    MERGE INTO {pub_serial} AS t
                    USING (
                        SELECT
                            't1' AS transformation_id,
                            {nxt_g} AS generation,
                            {exp_g} AS previous_generation,
                            'pub_{r}_{tag}' AS publication_id,
                            'rel_{r}_{tag}' AS release_id
                        FROM (
                            SELECT COALESCE(MAX(generation), 0) AS max_g
                            FROM {pub_serial}
                            WHERE transformation_id = 't1'
                        ) cur
                        WHERE cur.max_g = {exp_g}
                    ) AS s
                    ON t.transformation_id = s.transformation_id AND t.generation = s.generation
                    WHEN NOT MATCHED THEN INSERT *
                    """
                    try:
                        _, sid = execute_sql_with_meta(w, args.warehouse_id, sql)
                        return "COMMITTED_OK", sid
                    except RuntimeError as exc:
                        return _short_err(exc)

                return _attempt

            res_list, overlapped = _run_concurrent([_make_pub_writer(t) for t in writers])
            if overlapped:
                overlap_2a += 1
            after_rows = execute_sql(
                w,
                args.warehouse_id,
                f"SELECT COUNT(*), MAX(generation) FROM {pub_serial} "
                "WHERE transformation_id = 't1'",
            )
            row_cnt, max_after = int(after_rows[0][0]), int(after_rows[0][1])
            round_conflicts = sum(1 for st, _ in res_list if st.startswith("CONFLICT"))
            conflicts_2a += round_conflicts
            commits_2a += len(writers) - round_conflicts
            summary = " | ".join(
                f"{tag}={st}({sid})" for tag, (st, sid) in zip(writers, res_list, strict=True)
            )
            print(
                f"Round {rnd:02d} (exp={expected_gen}->{next_gen}, overlap={overlapped}, "
                f"rows={row_cnt}, max_gen={max_after}): {summary}"
            )
            assert max_after == next_gen and row_cnt == next_gen, (
                f"2A integrity failure after round {rnd}: count={row_cnt}, max_gen={max_after}"
            )

        rows_2a = execute_sql(
            w,
            args.warehouse_id,
            f"SELECT generation, publication_id FROM {pub_serial} ORDER BY generation",
        )
        gens_2a = [int(r[0]) for r in rows_2a]
        print(
            f"2A Summary: rounds={rounds_2a}, writers_per_round={len(writers)}, "
            f"overlapping_rounds={overlap_2a}/{rounds_2a}, sql_conflicts={conflicts_2a}, "
            f"sql_succeeded={commits_2a} (including 0-row guarded no-ops), "
            f"final_generations=1..{gens_2a[-1]} (count={len(gens_2a)})"
        )
        assert gens_2a == list(range(1, rounds_2a + 2)), f"Duplicate/gap in 2A: {rows_2a}"

        # ------------------------------------------------------------------
        # 2A-bis: MERGE vs blind INSERT under Serializable + DVs=false (3 rounds)
        # ------------------------------------------------------------------
        print("\n=== Experiment 2A-bis: MERGE vs Blind INSERT on Serializable table (3 rounds) ===")
        for rnd in range(1, 4):
            curr_rows = execute_sql(
                w,
                args.warehouse_id,
                f"SELECT COALESCE(MAX(generation), 0) FROM {pub_serial} "
                "WHERE transformation_id = 't1'",
            )
            expected_gen = int(curr_rows[0][0])
            next_gen = expected_gen + 1

            def _ser_merge(
                r: int = rnd, exp_g: int = expected_gen, nxt_g: int = next_gen
            ) -> tuple[str, str]:
                sql = f"""
                MERGE INTO {pub_serial} AS t
                USING (
                    SELECT 't1' AS transformation_id, {nxt_g} AS generation,
                           {exp_g} AS previous_generation,
                           'pub_smerge_{r}' AS publication_id, 'rel_smerge_{r}' AS release_id
                    FROM (
                        SELECT COALESCE(MAX(generation), 0) AS max_g
                        FROM {pub_serial} WHERE transformation_id = 't1'
                    ) cur
                    WHERE cur.max_g = {exp_g}
                ) AS s
                ON t.transformation_id = s.transformation_id AND t.generation = s.generation
                WHEN NOT MATCHED THEN INSERT *
                """
                try:
                    _, sid = execute_sql_with_meta(w, args.warehouse_id, sql)
                    return "COMMITTED_OK", sid
                except RuntimeError as exc:
                    return _short_err(exc)

            def _ser_blind_insert(
                r: int = rnd, exp_g: int = expected_gen, nxt_g: int = next_gen
            ) -> tuple[str, str]:
                sql = (
                    f"INSERT INTO {pub_serial} VALUES "
                    f"('t1', {nxt_g}, {exp_g}, 'pub_sins_{r}', 'rel_sins_{r}')"
                )
                try:
                    _, sid = execute_sql_with_meta(w, args.warehouse_id, sql)
                    return "COMMITTED_OK", sid
                except RuntimeError as exc:
                    return _short_err(exc)

            res_bi, ov_bi = _run_concurrent([_ser_merge, _ser_blind_insert])
            after_rows = execute_sql(
                w,
                args.warehouse_id,
                f"SELECT COUNT(*), MAX(generation) FROM {pub_serial} "
                "WHERE transformation_id = 't1'",
            )
            print(
                f"Serializable MERGE vs Blind INSERT Round {rnd} (exp={expected_gen}->{next_gen}, "
                f"overlap={ov_bi}, rows={after_rows[0][0]}, max_gen={after_rows[0][1]}): "
                f"MERGE={res_bi[0][0]}({res_bi[0][1]}) | BLIND_INS={res_bi[1][0]}({res_bi[1][1]})"
            )
            assert int(after_rows[0][0]) == int(after_rows[0][1]), (
                f"Serializable failed to prevent duplicate generation on MERGE vs blind INSERT! "
                f"rows={after_rows[0]}"
            )

        # ------------------------------------------------------------------
        # 2A-ter: Blind INSERT vs Blind INSERT under Serializable + DVs=false (2 rounds)
        # Demonstrates Databricks conflict matrix ("Cannot conflict"): UC MODIFY ACLs are needed.
        # ------------------------------------------------------------------
        print(
            "\n=== Experiment 2A-ter: Blind INSERT vs Blind INSERT on Serializable (2 rounds) ==="
        )
        for rnd in range(1, 3):
            curr_rows = execute_sql(
                w,
                args.warehouse_id,
                f"SELECT COALESCE(MAX(generation), 0) FROM {pub_serial} "
                "WHERE transformation_id = 't1'",
            )
            expected_gen = int(curr_rows[0][0])
            next_gen = expected_gen + 1

            def _make_blind_ins(
                tag: str, r: int = rnd, exp_g: int = expected_gen, nxt_g: int = next_gen
            ):
                def _ins() -> tuple[str, str]:
                    sql = (
                        f"INSERT INTO {pub_serial} VALUES "
                        f"('t1', {nxt_g}, {exp_g}, 'pub_ii_{r}_{tag}', 'rel_ii_{r}_{tag}')"
                    )
                    try:
                        _, sid = execute_sql_with_meta(w, args.warehouse_id, sql)
                        return "COMMITTED_OK", sid
                    except RuntimeError as exc:
                        return _short_err(exc)

                return _ins

            res_ii, ov_ii = _run_concurrent([_make_blind_ins("A"), _make_blind_ins("B")])
            after_rows = execute_sql(
                w,
                args.warehouse_id,
                f"SELECT COUNT(*), MAX(generation) FROM {pub_serial} "
                "WHERE transformation_id = 't1'",
            )
            print(
                f"Serializable Blind INSERT vs Blind INSERT Round {rnd} "
                f"(exp={expected_gen}->{next_gen}, overlap={ov_ii}, "
                f"rows={after_rows[0][0]}, max_gen={after_rows[0][1]}): "
                f"A={res_ii[0][0]}({res_ii[0][1]}) | B={res_ii[1][0]}({res_ii[1][1]})"
            )

        # ------------------------------------------------------------------
        # 2B: Control (WriteSerializable + DVs=true): 5 MERGE rounds + 3 MERGE-vs-Blind-INSERT
        # ------------------------------------------------------------------
        execute_sql(w, args.warehouse_id, f"DROP TABLE IF EXISTS {pub_default}")
        _, c2b_stmt = execute_sql_with_meta(
            w,
            args.warehouse_id,
            f"""
            CREATE TABLE {pub_default} (
                transformation_id STRING NOT NULL,
                generation INT NOT NULL,
                previous_generation INT NOT NULL,
                publication_id STRING NOT NULL,
                release_id STRING NOT NULL
            ) USING DELTA
            TBLPROPERTIES (
                'delta.isolationLevel' = 'WriteSerializable',
                'delta.enableDeletionVectors' = 'true'
            )
            """,
        )
        execute_sql(
            w,
            args.warehouse_id,
            f"INSERT INTO {pub_default} VALUES ('t1', 1, 0, 'pub_1', 'rel_1')",
        )
        print(
            f"\n=== Experiment 2B: Control (WriteSerializable, DVs=true) "
            f"[create_stmt={c2b_stmt}] ==="
        )
        for rnd in range(1, 6):
            curr_rows = execute_sql(
                w,
                args.warehouse_id,
                f"SELECT COALESCE(MAX(generation), 0) FROM {pub_default} "
                "WHERE transformation_id = 't1'",
            )
            expected_gen = int(curr_rows[0][0])
            next_gen = expected_gen + 1

            def _make_def_writer(
                tag: str, r: int = rnd, exp_g: int = expected_gen, nxt_g: int = next_gen
            ):
                def _attempt() -> tuple[str, str]:
                    sql = f"""
                    MERGE INTO {pub_default} AS t
                    USING (
                        SELECT
                            't1' AS transformation_id,
                            {nxt_g} AS generation,
                            {exp_g} AS previous_generation,
                            'pub_{r}_{tag}' AS publication_id,
                            'rel_{r}_{tag}' AS release_id
                        FROM (
                            SELECT COALESCE(MAX(generation), 0) AS max_g
                            FROM {pub_default}
                            WHERE transformation_id = 't1'
                        ) cur
                        WHERE cur.max_g = {exp_g}
                    ) AS s
                    ON t.transformation_id = s.transformation_id AND t.generation = s.generation
                    WHEN NOT MATCHED THEN INSERT *
                    """
                    try:
                        _, sid = execute_sql_with_meta(w, args.warehouse_id, sql)
                        return "COMMITTED_OK", sid
                    except RuntimeError as exc:
                        return _short_err(exc)

                return _attempt

            res_b1, ov_b1 = _run_concurrent([_make_def_writer(t) for t in writers])
            summary = " | ".join(
                f"{tag}={st}({sid})" for tag, (st, sid) in zip(writers, res_b1, strict=True)
            )
            print(
                f"2B-MERGE Round {rnd} (exp={expected_gen}->{next_gen}, overlap={ov_b1}): {summary}"
            )

        print("\n--- 2B Part 2: Concurrent MERGE vs Blind INSERT (WriteSerializable, DVs=true) ---")
        for rnd in range(1, 4):
            curr_rows = execute_sql(
                w,
                args.warehouse_id,
                f"SELECT COALESCE(MAX(generation), 0) FROM {pub_default} "
                "WHERE transformation_id = 't1'",
            )
            expected_gen = int(curr_rows[0][0])
            next_gen = expected_gen + 1

            def _def_merge(
                r: int = rnd, exp_g: int = expected_gen, nxt_g: int = next_gen
            ) -> tuple[str, str]:
                sql = f"""
                MERGE INTO {pub_default} AS t
                USING (
                    SELECT 't1' AS transformation_id, {nxt_g} AS generation,
                           {exp_g} AS previous_generation,
                           'pub_dmerge_{r}' AS publication_id, 'rel_dmerge_{r}' AS release_id
                    FROM (
                        SELECT COALESCE(MAX(generation), 0) AS max_g
                        FROM {pub_default} WHERE transformation_id = 't1'
                    ) cur
                    WHERE cur.max_g = {exp_g}
                ) AS s
                ON t.transformation_id = s.transformation_id AND t.generation = s.generation
                WHEN NOT MATCHED THEN INSERT *
                """
                try:
                    _, sid = execute_sql_with_meta(w, args.warehouse_id, sql)
                    return "COMMITTED_OK", sid
                except RuntimeError as exc:
                    return _short_err(exc)

            def _def_blind_insert(
                r: int = rnd, exp_g: int = expected_gen, nxt_g: int = next_gen
            ) -> tuple[str, str]:
                sql = (
                    f"INSERT INTO {pub_default} VALUES "
                    f"('t1', {nxt_g}, {exp_g}, 'pub_dins_{r}', 'rel_dins_{r}')"
                )
                try:
                    _, sid = execute_sql_with_meta(w, args.warehouse_id, sql)
                    return "COMMITTED_OK", sid
                except RuntimeError as exc:
                    return _short_err(exc)

            res_b2, ov_b2 = _run_concurrent([_def_merge, _def_blind_insert])
            after_rows = execute_sql(
                w,
                args.warehouse_id,
                f"SELECT COUNT(*), MAX(generation) FROM {pub_default} "
                "WHERE transformation_id = 't1'",
            )
            print(
                f"WriteSerializable MERGE vs Blind INSERT Round {rnd} "
                f"(exp={expected_gen}->{next_gen}, overlap={ov_b2}, "
                f"rows={after_rows[0][0]}, max_gen={after_rows[0][1]}): "
                f"MERGE={res_b2[0][0]}({res_b2[0][1]}) | BLIND_INS={res_b2[1][0]}({res_b2[1][1]})"
            )

        rows_2b = execute_sql(
            w,
            args.warehouse_id,
            f"SELECT generation, publication_id FROM {pub_default} ORDER BY generation",
        )
        print(f"2B final rows: {rows_2b}")

        # ------------------------------------------------------------------
        # 2C: production_runs daily cap race (Serializable, DVs=false)
        #     15 rounds x 4 writers, FRESH spend_date per round!
        # ------------------------------------------------------------------
        execute_sql(w, args.warehouse_id, f"DROP TABLE IF EXISTS {prod_serial}")
        _, c2c_stmt = execute_sql_with_meta(
            w,
            args.warehouse_id,
            f"""
            CREATE TABLE {prod_serial} (
                run_id STRING NOT NULL,
                transformation_id STRING NOT NULL,
                spend_date STRING NOT NULL,
                reserved_budget_usd DOUBLE NOT NULL,
                recorded_spend_usd DOUBLE NOT NULL
            ) USING DELTA
            TBLPROPERTIES (
                'delta.isolationLevel' = 'Serializable',
                'delta.enableDeletionVectors' = 'false'
            )
            """,
        )
        print(
            f"\n=== Experiment 2C: production_runs daily cap (Serializable, DVs=false) "
            f"[create_stmt={c2c_stmt}] ==="
        )
        daily_cap = 0.015
        chunk_req = 0.010
        overlap_2c = 0
        conflicts_2c = 0
        rounds_2c = 15

        for rnd in range(1, rounds_2c + 1):
            spend_date = f"2026-12-{rnd:02d}"

            def _make_reserve_writer(tag: str, r: int = rnd, sdate: str = spend_date):
                def _attempt() -> tuple[str, str]:
                    sql = f"""
                    MERGE INTO {prod_serial} AS t
                    USING (
                        SELECT
                            'run_{r}_{tag}' AS run_id,
                            't1' AS transformation_id,
                            '{sdate}' AS spend_date,
                            {chunk_req} AS reserved_budget_usd,
                            0.0 AS recorded_spend_usd
                        FROM (
                            SELECT COALESCE(SUM(reserved_budget_usd + recorded_spend_usd), 0.0)
                                   AS used
                            FROM {prod_serial}
                            WHERE transformation_id = 't1' AND spend_date = '{sdate}'
                        ) cur
                        WHERE cur.used + {chunk_req} <= {daily_cap} + 1e-9
                    ) AS s
                    ON t.run_id = s.run_id
                    WHEN NOT MATCHED THEN INSERT *
                    """
                    try:
                        _, sid = execute_sql_with_meta(w, args.warehouse_id, sql)
                        return "COMMITTED_OK", sid
                    except RuntimeError as exc:
                        return _short_err(exc)

                return _attempt

            res_2c, ov_2c = _run_concurrent([_make_reserve_writer(t) for t in writers])
            if ov_2c:
                overlap_2c += 1
            conflicts_2c += sum(1 for st, _ in res_2c if st.startswith("CONFLICT"))
            summary = " | ".join(
                f"{tag}={st}({sid})" for tag, (st, sid) in zip(writers, res_2c, strict=True)
            )
            print(f"Round {rnd:02d} (spend_date={spend_date}, overlap={ov_2c}): {summary}")

        per_date = execute_sql(
            w,
            args.warehouse_id,
            "SELECT spend_date, COUNT(*), "
            "COALESCE(SUM(reserved_budget_usd + recorded_spend_usd), 0.0) "
            f"FROM {prod_serial} GROUP BY spend_date ORDER BY spend_date",
        )
        print(
            f"2C Summary: rounds={rounds_2c}, writers_per_round={len(writers)}, "
            f"overlapping_rounds={overlap_2c}/{rounds_2c}, sql_conflicts={conflicts_2c}, "
            f"distinct_dates_committed={len(per_date)}"
        )
        assert len(per_date) == rounds_2c, f"Expected {rounds_2c} spend dates, got {per_date}"
        for sdate, cnt_raw, used_raw in per_date:
            cnt_i, used_f = int(cnt_raw), float(used_raw)
            assert cnt_i == 1, f"Multiple runs committed on {sdate}: count={cnt_i}"
            assert used_f <= daily_cap + 1e-9, f"Cap overrun on {sdate}: {used_f} > {daily_cap}"

        print(f"\n[{datetime.now(UTC).isoformat()}] DELTA CONCURRENCY VERIFICATION PASSED.")
        return 0
    finally:
        execute_sql(w, args.warehouse_id, f"DROP SCHEMA IF EXISTS {fq_schema} CASCADE")


if __name__ == "__main__":
    raise SystemExit(main())
