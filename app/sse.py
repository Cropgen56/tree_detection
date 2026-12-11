"""Shared Server-Sent Events (SSE) streaming helper for background worker threads."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Callable

from fastapi.responses import StreamingResponse


def format_sse_event(event: str, data: dict[str, Any]) -> str:
    """Serialize one SSE frame."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def stream_worker_response(
    worker_fn: Callable[[Callable[[dict[str, Any]], None]], dict[str, Any]],
    heartbeat_s: float = 4.0,
) -> StreamingResponse:
    """Run blocking work in a thread while streaming progress, keepalive, result, and error SSE frames."""

    async def event_generator():
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

        def push(event_name: str, payload: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, (event_name, payload))

        def runner() -> None:
            try:
                result_payload = worker_fn(lambda evt: push("progress", evt))
                push("result", result_payload)
            except ValueError as exc:
                push("error", {"status_code": 400, "detail": str(exc)})
            except RuntimeError as exc:
                push("error", {"status_code": 502, "detail": str(exc)})
            except Exception as exc:
                push("error", {"status_code": 500, "detail": str(exc)})
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        task = asyncio.create_task(asyncio.to_thread(runner))
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=heartbeat_s)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if item is None:
                    break
                event_name, data = item
                yield format_sse_event(event_name, data)
        finally:
            await task

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
