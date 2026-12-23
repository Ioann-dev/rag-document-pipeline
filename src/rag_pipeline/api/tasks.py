"""A bounded background-task manager for ingestion.

A fixed number of workers consume a fixed-size queue. Submitting to a full queue fails fast
(the API answers 503) rather than buffering without bound. Every job has a deadline. On
shutdown new work is refused, queued jobs are cancelled, running jobs get a grace period and are
then cancelled; their ``finally`` blocks (temporary-file cleanup) always run.
"""

import asyncio
import logging
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from rag_pipeline.api.models import ErrorBody, TaskResult, TaskView
from rag_pipeline.domain import ErrorCode, PipelineError, PipelineException, PipelineStage

logger = logging.getLogger("rag_pipeline.api.tasks")

Job = Callable[[], Awaitable[TaskResult | PipelineError]]


class QueueFullError(Exception):
    """Raised when the bounded queue cannot accept another task."""


class ShuttingDownError(Exception):
    """Raised when a task is submitted during shutdown."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class _Record:
    __slots__ = ("created", "error", "finished", "job", "result", "started", "status", "task_id")

    def __init__(self, task_id: str, job: Job) -> None:
        self.task_id = task_id
        self.job: Job | None = job
        self.status = "queued"
        self.created = _now()
        self.started: str | None = None
        self.finished: str | None = None
        self.result: TaskResult | None = None
        self.error: PipelineError | None = None


class TaskManager:
    """Bounded queue + worker pool + retention-limited task registry."""

    def __init__(
        self,
        *,
        queue_size: int,
        workers: int,
        job_timeout_seconds: float,
        retention: int,
        request_id: Callable[[], str] = lambda: "task",
    ) -> None:
        if min(queue_size, workers, retention) < 1 or job_timeout_seconds <= 0:
            msg = "queue_size, workers and retention must be positive; timeout > 0"
            raise ValueError(msg)
        self._queue: asyncio.Queue[_Record] = asyncio.Queue(maxsize=queue_size)
        self._workers_wanted = workers
        self._timeout = job_timeout_seconds
        self._retention = retention
        self._records: OrderedDict[str, _Record] = OrderedDict()
        self._workers: list[asyncio.Task[None]] = []
        self._closing = False
        self._request_id = request_id

    @property
    def running(self) -> bool:
        """Whether the workers are alive and the manager accepts work."""
        return (
            not self._closing and bool(self._workers) and not any(w.done() for w in self._workers)
        )

    @property
    def queue_depth(self) -> int:
        """Tasks waiting in the queue."""
        return self._queue.qsize()

    @property
    def active(self) -> int:
        """Tasks currently running."""
        return sum(1 for r in self._records.values() if r.status == "running")

    def start(self) -> None:
        """Start the workers (idempotent)."""
        if not self._workers:
            self._workers = [
                asyncio.create_task(self._work(), name=f"rag-api-worker-{i}")
                for i in range(self._workers_wanted)
            ]

    def submit(self, job: Job) -> str:
        """Queue ``job`` and return its task id, or raise if full or shutting down."""
        if self._closing:
            raise ShuttingDownError
        record = _Record(uuid.uuid4().hex, job)
        try:
            self._queue.put_nowait(record)
        except asyncio.QueueFull:
            raise QueueFullError from None
        self._records[record.task_id] = record
        self._evict()
        return record.task_id

    def get(self, task_id: str) -> TaskView | None:
        """A snapshot of the task, or ``None`` if unknown or evicted."""
        record = self._records.get(task_id)
        if record is None:
            return None
        error = record.error
        return TaskView(
            task_id=record.task_id,
            kind="ingest",
            status=record.status,  # type: ignore[arg-type]
            created_at=record.created,
            started_at=record.started,
            finished_at=record.finished,
            result=record.result,
            error=(
                ErrorBody(
                    code=error.code.value,
                    message=error.message,
                    request_id=record.task_id,
                    retryable=error.retryable,
                )
                if error
                else None
            ),
        )

    def _evict(self) -> None:
        """Drop the oldest *finished* records beyond the retention limit."""
        if len(self._records) <= self._retention:
            return
        for task_id in [t for t, r in self._records.items() if r.status in _FINAL]:
            if len(self._records) <= self._retention:
                break
            del self._records[task_id]

    async def _work(self) -> None:
        while True:
            record = await self._queue.get()
            try:
                if record.status == "cancelled":
                    continue
                await self._run(record)
            finally:
                self._queue.task_done()

    async def _run(self, record: _Record) -> None:
        job, record.job = record.job, None
        if job is None:  # already started or cancelled: nothing to run
            return
        record.status, record.started = "running", _now()
        try:
            outcome = await asyncio.wait_for(job(), self._timeout)
        except asyncio.CancelledError:
            record.status, record.finished = "cancelled", _now()
            raise
        except TimeoutError:
            record.error = PipelineError(
                code=ErrorCode.TIMEOUT,
                stage=PipelineStage.PIPELINE,
                message="the task exceeded its deadline",
                retryable=True,
            )
            record.status = "failed"
        except PipelineException as exc:
            record.error, record.status = exc.error, "failed"
        except Exception as exc:
            logger.warning("task failed with %s", type(exc).__name__)
            record.error = PipelineError(
                code=ErrorCode.INTERNAL,
                stage=PipelineStage.PIPELINE,
                message="the task failed unexpectedly",
            )
            record.status = "failed"
        else:
            if isinstance(outcome, PipelineError):
                record.error, record.status = outcome, "failed"
            else:
                record.result, record.status = outcome, "succeeded"
        record.finished = _now()

    async def shutdown(self, grace_seconds: float) -> None:
        """Refuse new work, cancel queued tasks, give running ones ``grace_seconds``, then stop."""
        self._closing = True
        while True:
            try:
                queued = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            queued.status, queued.finished, queued.job = "cancelled", _now(), None
            self._queue.task_done()
        busy = [r for r in self._records.values() if r.status == "running"]
        if busy:
            deadline = asyncio.get_running_loop().time() + grace_seconds
            while any(r.status == "running" for r in busy):
                if asyncio.get_running_loop().time() >= deadline:
                    break
                await asyncio.sleep(0.02)
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers = []


_FINAL = frozenset({"succeeded", "failed", "cancelled"})
