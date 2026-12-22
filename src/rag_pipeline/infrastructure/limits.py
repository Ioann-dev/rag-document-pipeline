"""Explicit execution limits: bounded concurrency and timeouts."""

import asyncio
from collections.abc import Awaitable, Callable, Sequence

from rag_pipeline.domain import ErrorCode, PipelineException, PipelineStage


async def gather_bounded[T](
    factories: Sequence[Callable[[], Awaitable[T]]], *, limit: int
) -> list[T]:
    """Run awaitable factories with at most ``limit`` in flight, preserving order.

    If any task fails the others are cancelled and the first failure is re-raised
    unwrapped, so callers can keep catching ``PipelineException``.
    """
    if limit < 1:
        msg = "limit must be positive"
        raise ValueError(msg)
    semaphore = asyncio.Semaphore(limit)

    async def run(factory: Callable[[], Awaitable[T]]) -> T:
        async with semaphore:
            return await factory()

    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(run(factory)) for factory in factories]
    except ExceptionGroup as failure:
        raise failure.exceptions[0] from None
    return [task.result() for task in tasks]


async def with_timeout[T](awaitable: Awaitable[T], *, seconds: float, stage: PipelineStage) -> T:
    """Await ``awaitable`` or raise a retryable ``TIMEOUT`` error after ``seconds``."""
    try:
        async with asyncio.timeout(seconds):
            return await awaitable
    except TimeoutError:
        raise PipelineException.of(
            ErrorCode.TIMEOUT,
            stage,
            f"operation exceeded {seconds:g}s",
            retryable=True,
        ) from None
