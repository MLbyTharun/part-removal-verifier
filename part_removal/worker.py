"""Background VLM execution so live capture never waits on HTTP latency."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass

from .models import (
    AttemptArtifacts,
    PendingVerification,
    VerificationJob,
    VLMResult,
)
from .vlm_verifier import BaseVLMVerifier


@dataclass(frozen=True)
class CompletedVerification:
    pending: PendingVerification
    result: VLMResult


class VerificationWorker:
    """A small thread pool around a VLM verifier.

    The capture thread submits jobs, continues processing frames, and polls
    completed futures once per frame. For file mode the pipeline calls
    ``wait_all`` before finishing so no final event is lost.
    """

    def __init__(
        self,
        verifier: BaseVLMVerifier,
        *,
        max_workers: int = 2,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1.")
        self._verifier = verifier
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="vlm-verify",
        )
        self._pending: list[PendingVerification] = []
        self._closed = False

    def submit(
        self,
        job: VerificationJob,
        artifacts: AttemptArtifacts,
    ) -> PendingVerification:
        if self._closed:
            raise RuntimeError("VerificationWorker is already closed.")
        future: Future[VLMResult] = self._executor.submit(
            self._run_verification, job
        )
        pending = PendingVerification(
            job=job,
            artifacts=artifacts,
            future=future,
        )
        self._pending.append(pending)
        return pending

    def _run_verification(self, job: VerificationJob) -> VLMResult:
        try:
            return self._verifier.verify(
                job.before_image,
                job.after_image,
                part_name=job.part_name,
                anchor_class=job.anchor_class,
            )
        except Exception as exc:  # noqa: BLE001 - one bad request must not kill thread
            return VLMResult.uncertain(
                f"VLM worker raised an unexpected error: {exc}",
                error=str(exc),
            )

    def poll(self) -> list[CompletedVerification]:
        """Return all jobs that have finished without blocking."""

        completed: list[CompletedVerification] = []
        remaining: list[PendingVerification] = []
        for pending in self._pending:
            future = pending.future
            assert isinstance(future, Future)
            if not future.done():
                remaining.append(pending)
                continue
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001 - defensive
                result = VLMResult.uncertain(
                    f"VLM future failed: {exc}", error=str(exc)
                )
            if not isinstance(result, VLMResult):
                result = VLMResult.uncertain(
                    "VLM verifier returned an invalid result object.",
                    error="invalid_vlm_result",
                )
            completed.append(
                CompletedVerification(pending=pending, result=result)
            )
        self._pending = remaining
        return completed

    def wait_all(self) -> list[CompletedVerification]:
        """Block until every in-flight job is done, then return all results."""

        if self._pending:
            futures = [pending.future for pending in self._pending]
            wait([future for future in futures if isinstance(future, Future)])
        return self.poll()

    @property
    def in_flight(self) -> int:
        return len(self._pending)

    def close(self) -> None:
        """Shut down the executor. Call only after results have been drained."""

        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=True, cancel_futures=False)
