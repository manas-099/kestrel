"""Async iterator bridge for synchronous streaming iterators."""
from __future__ import annotations

import asyncio
import threading
from typing import AsyncIterator, Callable, Iterator

_DONE = object()


async def aiter_from_sync(make_iter: Callable[[], Iterator[str]]) -> AsyncIterator[str]:
    """Run a blocking iterator in a worker thread and yield its items asynchronously.
    Stops the thread's loop early if the consumer is cancelled/stops iterating."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    stop = threading.Event()

    def worker() -> None:
        def _put(val: object) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, val)
            except RuntimeError:
                pass  # event loop already closed

        try:
            for item in make_iter():
                if stop.is_set():
                    break
                _put(item)
        except BaseException as exc:  # forwarded to the consumer
            _put(exc)
        finally:
            _put(_DONE)

    thread = threading.Thread(target=worker, daemon=True, name="llm-stream")
    thread.start()
    try:
        while True:
            item = await queue.get()
            if item is _DONE:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
