from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic import BaseModel

from mv_law.llm import (
    LLMProviderCallError,
    LLMProviderConfigurationError,
    ProviderStructuredLLM,
    load_provider_profile,
)
from mv_law.llm.provider import LLMStreamingProgressConfig


class Answer(BaseModel):
    value: int


def _runner(completion):
    profile = load_provider_profile(
        "local_qwen36_fp8_bounded_tokens",
        path=Path(__file__).resolve().parents[1] / "configs" / "local_endpoint.yaml",
        environ={},
    ).model_copy(
        update={
            "max_transport_retries": 0,
            "streaming_progress": LLMStreamingProgressConfig(
                progress_interval_seconds=0.01, stale_after_seconds=0.02
            ),
        }
    )
    return ProviderStructuredLLM(
        profile=profile,
        completion_callable=completion,
        environ={profile.api_key_env: "in-memory-test"},
    )


async def _ask(runner):
    return await runner.run_structured_messages(
        role="step",
        extractor_name=None,
        step_name="step1_plan",
        prompt_name="test",
        prompt_version="1",
        messages=[{"role": "user", "content": "test"}],
        output_type=Answer,
    )


def test_repetition_abort_closes_only_the_underlying_http_response(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    from litellm import acompletion

    class Repeated(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            for _ in range(160):
                yield (
                    b'data: {"id":"fixture","object":"chat.completion.chunk",'
                    b'"created":1,"model":"fixture","choices":[{"index":0,'
                    b'"delta":{"content":"repeat"}}]}\n\n'
                )
            pytest.fail("the repetition guard did not stop the stream")

        async def aclose(self):
            self.closed = True

    async def check():
        body = Repeated()
        transport = httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=body,
            )
        )
        async with httpx.AsyncClient(transport=transport) as http:
            client = AsyncOpenAI(
                http_client=http,
                api_key="in-memory-test",
                base_url="https://fixture.invalid/v1",
            )
            streams = []

            async def completion(**kwargs):
                stream = await acompletion(**kwargs, client=client)
                streams.append(stream)  # Keep the stream alive to exclude GC cleanup.
                return stream

            with pytest.raises(LLMProviderCallError) as error:
                await _ask(_runner(completion))
            assert "repeating" in str(error.value.__cause__).lower()
            assert len(streams) == 1
            assert body.closed
            assert not http.is_closed

    asyncio.run(check())


def test_stream_cleanup_failure_preserves_the_original_usage_error():
    class Stream:
        async def __aiter__(self):
            for total in (3, 2):
                yield {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": total - 1,
                        "total_tokens": total,
                    },
                }

        async def aclose(self):
            raise RuntimeError("test cleanup failure")

    async def completion(**kwargs):
        return Stream()

    with pytest.raises(LLMProviderConfigurationError, match="usage regressed") as error:
        asyncio.run(_ask(_runner(completion)))
    assert error.value.__notes__ == ["Stream cleanup also failed: RuntimeError"]


def test_stalled_stream_reports_progress_and_releases_its_reader_on_cancel():
    async def check():
        stalled = asyncio.Event()
        closed = asyncio.Event()

        async def chunks():
            try:
                yield {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 0,
                        "total_tokens": 1,
                    },
                }
                await asyncio.Event().wait()
            finally:
                closed.set()

        async def completion(**kwargs):
            return chunks()

        runner = _runner(completion)
        observations = []

        def record(**event):
            if event["event"] == "progress":
                progress = event["stream_progress"]
                observations.append(progress)
                if progress["classification"] == "stale":
                    stalled.set()

        runner._emit_request_telemetry = record
        task = asyncio.create_task(_ask(runner))
        try:
            await asyncio.wait_for(stalled.wait(), timeout=3)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert closed.is_set()
        assert observations[0]["classification"] == "fresh"
        assert observations[-1]["observed_chunk_count"] == 1
        assert observations[-1]["last_progress_timestamp_utc"]

    asyncio.run(check())


def test_buffered_chunks_share_one_reader_and_preserve_the_answer():
    async def check():
        readers = set()

        async def chunks():
            for _ in range(512):
                readers.add(asyncio.current_task())
                yield {"choices": [{"delta": {"content": " "}}]}
            yield {
                "choices": [
                    {"delta": {"content": '{"value":7}'}, "finish_reason": "stop"}
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 513,
                    "total_tokens": 514,
                },
            }

        async def completion(**kwargs):
            return chunks()

        assert (await _ask(_runner(completion))).value == 7
        assert len(readers) == 1

    asyncio.run(check())
