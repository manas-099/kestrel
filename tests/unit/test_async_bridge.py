"""Unit tests for the async iterator bridge."""

from __future__ import annotations

import contextlib
import threading

import pytest

from kestrel.application.async_bridge import aiter_from_sync


async def test_bridge_yields_items_in_order():
    got = [x async for x in aiter_from_sync(lambda: iter(["a", "b", "c"]))]
    assert got == ["a", "b", "c"]


async def test_bridge_propagates_exception_from_sync_iterator():
    def bad():
        yield "a"
        raise ValueError("boom")

    got = []
    with pytest.raises(ValueError, match="boom"):
        async for item in aiter_from_sync(bad):
            got.append(item)
    assert got == ["a"]


async def test_bridge_stops_worker_on_early_break():
    yielded: list[str] = []
    done = threading.Event()
    gate = threading.Event()

    def infinite():
        try:
            for i in range(1000):
                yielded.append(str(i))
                yield str(i)
                gate.wait(0.01)
        finally:
            done.set()

    async with contextlib.aclosing(aiter_from_sync(infinite)) as stream:
        async for item in stream:
            assert item == "0"
            break

    assert done.wait(timeout=1.0)
    assert len(yielded) < 1000
