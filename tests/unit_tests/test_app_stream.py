"""Tests for the SSE streaming endpoint's failure handling."""

import asyncio
from types import SimpleNamespace

from react_agent import app


def test_message_generator_always_sends_close_on_stream_error(monkeypatch):
    """A stream error must not leave the frontend waiting forever."""

    async def raising_stream(thread_id, run_id, **kwargs):
        yield SimpleNamespace(
            event="messages",
            data=[{"content": "部分回答", "type": "ai"}],
        )
        raise RuntimeError("simulated stream failure")

    monkeypatch.setattr(app.langgraph_client.runs, "join_stream", raising_stream)

    async def collect() -> list[str]:
        return [line async for line in app.message_generator("thread-1", "run-1")]

    events = asyncio.run(collect())
    joined = "\n".join(events)
    assert "event: message" in joined
    assert "event: apperror" in joined
    assert joined.endswith("event: close\ndata:\n\n")
