"""Streamlit-independent durable execution worker and single-process DuckDB runtime."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import duckdb

from semanticops.domain.models import (
    ActorContext,
    AttemptState,
    ExecutionIntent,
    InferenceConfig,
    ManifestState,
    PublicationRecord,
    Role,
    StaleOwnershipError,
    StateTransitionError,
    TransformationManifest,
    local_identities,
)
from semanticops.inference.fake import InferenceResult
from semanticops.persistence import duckdb_dp, sqlite_cp
from semanticops.persistence.duckdb_dp import PublicationConflictError
from semanticops.services.workflow import FaultInjector, SemanticOpsService, SimulatedCrashError


@dataclass(frozen=True)
class WorkerResult:
    """Outcome of a single worker claim-and-execute cycle."""

    claimed: bool
    intent_id: str | None = None
    release_id: str | None = None
    claim_generation: int | None = None
    attempt_id: str | None = None
    attempt_state: AttemptState | None = None
    published_generation: int | None = None
    publication_id: str | None = None
    reconciled_existing_publication: bool = False
    stale_ownership_lost: bool = False
    error_message: str | None = None


class ExecutionWorker:
    """Stateless worker driving durable execution_intents through materialise -> publish."""

    def __init__(
        self,
        svc: SemanticOpsService,
        *,
        worker_id: str | None = None,
        actor: ActorContext | None = None,
        lease_seconds: float = 60.0,
    ) -> None:
        self.svc = svc
        self.worker_id = worker_id or f"wrk_{uuid.uuid4().hex[:10]}"
        self.actor = actor or local_identities()["exec"]
        if Role.EXECUTION not in self.actor.roles and Role.OPERATOR not in self.actor.roles:
            raise ValueError("Worker actor must hold execution or operator role")
        self.lease_seconds = lease_seconds

    def reconcile_pending_publications(self, transformation_id: str | None = None) -> int:
        """Reconcile any crashed/uncertain publication_intents against publication_history."""
        pending = sqlite_cp.list_pending_publication_intents(
            self.svc.cp_conn, transformation_id=transformation_id
        )
        for pi in pending:
            self.svc.reconcile_publication_intent(self.actor, publication_id=pi.publication_id)
        return len(pending)

    def _finish_claim(
        self,
        claim: ExecutionIntent,
        result: WorkerResult,
        publication: PublicationRecord | None,
        *,
        reconciled: bool = False,
    ) -> WorkerResult:
        """Only report completion after the fenced status update succeeds."""
        try:
            sqlite_cp.update_execution_intent_status(
                self.svc.cp_conn,
                claim.intent_id,
                "COMPLETED" if publication is not None else "FAILED",
                expected_worker_id=self.worker_id,
                expected_claim_generation=claim.claim_generation,
            )
        except StaleOwnershipError as exc:
            return replace(result, stale_ownership_lost=True, error_message=str(exc))
        if publication is None:
            return result
        return replace(
            result,
            published_generation=publication.generation,
            publication_id=publication.publication_id,
            reconciled_existing_publication=reconciled,
        )

    def process_once(
        self,
        *,
        transformation_id: str | None = None,
        intent_id: str | None = None,
        chunk_size: int = 5,
        faults: FaultInjector | None = None,
        classify_fn: Callable[[str, str, str, InferenceConfig], InferenceResult] | None = None,
        now: datetime | None = None,
    ) -> WorkerResult:
        """Reconcile uncertain publications, atomically claim next intent, and execute+publish."""
        self.reconcile_pending_publications(transformation_id=transformation_id)

        claimed = sqlite_cp.claim_next_execution_intent(
            self.svc.cp_conn,
            worker_id=self.worker_id,
            lease_seconds=self.lease_seconds,
            transformation_id=transformation_id,
            intent_id=intent_id,
            now=now,
        )
        if claimed is None:
            return WorkerResult(claimed=False)

        result = WorkerResult(
            claimed=True,
            intent_id=claimed.intent_id,
            release_id=claimed.release_id,
            claim_generation=claimed.claim_generation,
        )
        plan = sqlite_cp.get_execution_plan(self.svc.cp_conn, claimed.execution_plan_id)
        manifest = sqlite_cp.get_manifest(self.svc.cp_conn, claimed.release_id)
        if manifest.state != ManifestState.APPROVED:
            error = f"Manifest {claimed.release_id} in state {manifest.state.value}"
            return self._finish_claim(claimed, replace(result, error_message=error), None)

        def committed_publication() -> PublicationRecord | None:
            return duckdb_dp.lookup_plan_publication(
                self.svc.dp_conn,
                transformation_id=claimed.transformation_id,
                execution_plan_id=claimed.execution_plan_id,
                release_id=claimed.release_id,
                expected_generation=plan.expected_publication_generation,
            )

        # A previous worker may have committed the publication before losing its lease.
        existing = committed_publication()
        if existing is not None:
            duckdb_dp.ensure_current_results_view(self.svc.dp_conn, manifest)
            result = replace(
                result,
                attempt_id=existing.execution_attempt_id,
                attempt_state=AttemptState.SUCCEEDED,
            )
            return self._finish_claim(claimed, result, existing, reconciled=True)

        try:
            attempt = self.svc.run_materialisation_for_intent(
                self.actor,
                intent_id=claimed.intent_id,
                chunk_size=chunk_size,
                faults=faults,
                classify_fn=classify_fn,
                worker_id=self.worker_id,
                claim_generation=claimed.claim_generation,
                lease_seconds=self.lease_seconds,
            )
        except Exception as exc:
            return replace(
                result,
                stale_ownership_lost=isinstance(exc, StaleOwnershipError),
                error_message=str(exc),
            )

        result = replace(result, attempt_id=attempt.attempt_id, attempt_state=attempt.state)
        if attempt.state != AttemptState.SUCCEEDED:
            return replace(result, error_message=attempt.error_message)

        try:
            pub = self.svc.publish_attempt(
                self.actor,
                attempt_id=attempt.attempt_id,
                faults=faults,
                worker_id=self.worker_id,
                claim_generation=claimed.claim_generation,
            )
        except SimulatedCrashError as exc:
            # Leave the claim dispatched so the next worker can reconcile after expiry.
            return replace(result, error_message=str(exc))
        except StaleOwnershipError as exc:
            return replace(result, stale_ownership_lost=True, error_message=str(exc))
        except (PublicationConflictError, StateTransitionError) as exc:
            existing = committed_publication()
            if existing is None:
                return self._finish_claim(claimed, replace(result, error_message=str(exc)), None)
            return self._finish_claim(claimed, result, existing, reconciled=True)
        return self._finish_claim(claimed, result, pub)

    def drain(self, *, transformation_id: str | None = None, max_items: int = 100) -> int:
        """Process claimable intents sequentially until queue is empty or max_items reached."""
        processed = 0
        for _ in range(max_items):
            res = self.process_once(transformation_id=transformation_id)
            if not res.claimed:
                break
            processed += 1
        return processed

    def run_forever(
        self,
        *,
        poll_interval: float = 0.5,
        stop_event: threading.Event | None = None,
        wake_event: threading.Event | None = None,
    ) -> None:
        """Run polling loop cleanly until stop_event is set (headless CLI worker)."""
        stop = stop_event or threading.Event()
        while not stop.is_set():
            try:
                self.drain()
            except Exception:
                # Worker stays alive across transient errors; failed intents stay recorded.
                pass
            if wake_event is not None:
                wake_event.wait(timeout=poll_interval)
                wake_event.clear()
            else:
                stop.wait(timeout=poll_interval)


class SharedLocalRuntime:
    """Single-process owner of DuckDB + singleton background worker thread (Amendments §2).

    Embedded DuckDB allows concurrent threads in ONE process (one cursor per thread),
    not separate writer OS processes. Streamlit reruns & multiple browser sessions share
    this single runtime so approval automatically triggers background materialisation &
    publication without duplicate workers.
    """

    def __init__(
        self,
        *,
        cp_db_path: Path,
        dp_db_path: Path,
        datasets_dir: Path,
        mlflow_dir: Path | None = None,
        poll_interval: float = 0.25,
        lease_seconds: float = 60.0,
    ) -> None:
        self.cp_db_path = cp_db_path.resolve()
        self.dp_db_path = dp_db_path.resolve()
        self.datasets_dir = datasets_dir
        self.mlflow_dir = mlflow_dir
        self.poll_interval = poll_interval
        self.lease_seconds = lease_seconds

        # Initialize schemas & own the single shared DuckDB parent connection.
        init_cp = sqlite_cp.connect_cp(self.cp_db_path)
        sqlite_cp.init_cp_schema(init_cp)
        init_cp.close()

        self._dp_conn: duckdb.DuckDBPyConnection = duckdb_dp.connect_dp(self.dp_db_path)
        duckdb_dp.init_dp_schema(self._dp_conn)

        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self.worker_id = f"rt_{uuid.uuid4().hex[:8]}"
        self._thread = threading.Thread(
            target=self._run_worker,
            name=f"semanticops-worker-{self.worker_id}",
            daemon=True,
        )
        self._thread.start()

    def open_request_service(self) -> SemanticOpsService:
        """Create a thread-scoped service sharing the process DuckDB via its own cursor."""
        return SemanticOpsService(
            cp_db_path=self.cp_db_path,
            dp_db_path=self.dp_db_path,
            datasets_dir=self.datasets_dir,
            mlflow_dir=self.mlflow_dir,
            dp_conn=self._dp_conn.cursor(),
            owns_dp_conn=True,
        )

    def notify_work(self) -> None:
        """Wake background worker immediately after approval or retry queuing."""
        self._wake_event.set()

    def _run_worker(self) -> None:
        svc = self.open_request_service()
        worker = ExecutionWorker(
            svc,
            worker_id=self.worker_id,
            lease_seconds=self.lease_seconds,
        )
        try:
            worker.run_forever(
                poll_interval=self.poll_interval,
                stop_event=self._stop_event,
                wake_event=self._wake_event,
            )
        finally:
            svc.close()

    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def stop(self, timeout: float = 5.0) -> None:
        """Stop background worker thread and release shared DuckDB parent handle."""
        self._stop_event.set()
        self._wake_event.set()
        self._thread.join(timeout=timeout)
        with _RUNTIMES_LOCK:
            key = (self.cp_db_path, self.dp_db_path)
            if _RUNTIMES.get(key) is self:
                _RUNTIMES.pop(key, None)
        self._dp_conn.close()


_RUNTIMES_LOCK = threading.Lock()
_RUNTIMES: dict[tuple[Path, Path], SharedLocalRuntime] = {}


def get_shared_local_runtime(
    *,
    cp_db_path: Path,
    dp_db_path: Path,
    datasets_dir: Path,
    mlflow_dir: Path | None = None,
    poll_interval: float = 0.25,
    lease_seconds: float = 60.0,
) -> SharedLocalRuntime:
    """Return process-wide singleton SharedLocalRuntime for (cp_db_path, dp_db_path)."""
    key = (cp_db_path.resolve(), dp_db_path.resolve())
    with _RUNTIMES_LOCK:
        existing = _RUNTIMES.get(key)
        if existing is not None and existing.is_alive():
            return existing
        runtime = SharedLocalRuntime(
            cp_db_path=cp_db_path,
            dp_db_path=dp_db_path,
            datasets_dir=datasets_dir,
            mlflow_dir=mlflow_dir,
            poll_interval=poll_interval,
            lease_seconds=lease_seconds,
        )
        _RUNTIMES[key] = runtime
        return runtime


def get_latest_manifest_for_view(pub: PublicationRecord) -> TransformationManifest:
    """Parse frozen manifest from publication record (utility for callers)."""
    return TransformationManifest.model_validate_json(pub.manifest_json)
