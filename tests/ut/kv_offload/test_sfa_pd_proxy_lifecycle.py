# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Proxy cancellation joins P dispatch and leaves other request batches intact."""

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from starlette.requests import ClientDisconnect


@pytest.fixture(scope="module")
def proxy():
    script = (
        Path(__file__).resolve().parents[3]
        / "examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py"
    )
    spec = importlib.util.spec_from_file_location("sfa_pd_proxy_lifecycle", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cleanup_joins_cancelled_prefill_and_preserves_other_batches(proxy):
    async def exercise():
        state = proxy.ProxyState([], [])
        state.register_request_batch("cancel", ["cmpl-cancel-0"], {}, 1, "/completions")
        state.register_request_batch("survivor", ["cmpl-survivor-0"], {}, 1, "/completions")
        entered, joined = asyncio.Event(), asyncio.Event()

        async def prefill():
            entered.set()
            try:
                await asyncio.Future()
            finally:
                joined.set()

        task = asyncio.create_task(prefill())
        state.metaserver_dispatch_tasks["cancel"] = task
        ready = state.metaserver_ready_events["cancel"]
        await entered.wait()
        await state.cleanup_request_batch("cancel")
        assert task.cancelled() and joined.is_set() and ready.is_set()
        assert set(state.req_data_dict) == {"cmpl-survivor-0"}
        assert set(state.metaserver_expected_ids) == {"survivor"}
        await state.cleanup_request_batch("cancel")  # Repeated abort is harmless.
        await state.cleanup_request_batch("survivor")
        assert not state.req_data_dict and not state.metaserver_dispatch_tasks

    asyncio.run(exercise())


def test_cancelled_partial_prompt_list_wakes_its_rendezvous(proxy):
    async def exercise():
        state = proxy.ProxyState([], [])
        state.register_request_batch("batch", ["cmpl-batch-0", "cmpl-batch-1"], {}, 1, "/completions")

        async def body():
            return {"request_id": "cmpl-batch-0"}

        with patch.object(proxy, "proxy_state", state):
            waiting = asyncio.create_task(proxy.metaserver(SimpleNamespace(json=body)))
            await asyncio.sleep(0)  # First child reaches the rendezvous wait.
            assert not waiting.done()
            await state.cleanup_request_batch("batch")
            with pytest.raises(proxy.HTTPException) as caught:
                await asyncio.wait_for(waiting, timeout=1)
            assert caught.value.status_code == 404

    asyncio.run(exercise())


def test_cancellation_wrapper_joins_both_child_tasks_when_parent_is_cancelled(proxy):
    async def exercise():
        started, handler_joined, listener_joined = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def receive():
            try:
                await asyncio.Future()
            finally:
                listener_joined.set()

        @proxy.with_cancellation
        async def handler(request):
            started.set()
            try:
                await asyncio.Future()
            finally:
                handler_joined.set()

        parent = asyncio.create_task(handler(request=SimpleNamespace(receive=receive)))
        await started.wait()
        parent.cancel()
        with pytest.raises(asyncio.CancelledError):
            await parent
        assert handler_joined.is_set() and listener_joined.is_set()

    asyncio.run(exercise())


def test_stream_error_after_first_chunk_does_not_retry_published_tokens(proxy):
    class Interrupted(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"data: first token\n\n"
            raise httpx.ReadError("connection interrupted after first token")

    async def exercise():
        requests = []

        def respond(request):
            requests.append(request)
            return httpx.Response(200, stream=Interrupted())

        chunks = []
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond), base_url="http://decode") as client:
            with pytest.raises(httpx.ReadError):
                async for chunk in proxy.stream_service_response_with_retry(
                    client, "/completions", {}, "request", max_retries=3, base_delay=0
                ):
                    chunks.append(chunk)
        assert len(requests) == 1
        assert chunks == [b"data: first token\n\n"]

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "disconnect", ["send-error", "receive-disconnect", "read-disconnect", "task-cancel", "before-iteration", "normal"]
)
def test_actual_asgi_stream_closes_http_and_joins_prefill_before_releasing_batch(proxy, disconnect):
    async def exercise():
        http_closed, body_sent, prefill_entered, prefill_joined = (
            asyncio.Event(),
            asyncio.Event(),
            asyncio.Event(),
            asyncio.Event(),
        )
        reading = asyncio.Event()
        opened = []

        class Upstream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: {"choices":[{"text":"first"}]}\n\n'
                if disconnect != "normal":
                    reading.set()
                    await asyncio.Future()
                yield b"data: [DONE]\n\n"

            async def aclose(self):
                await asyncio.sleep(0)  # Cleanup must survive a cancelled scope.
                http_closed.set()

        def respond(request):
            opened.append(request)
            return httpx.Response(200, stream=Upstream())

        async def prefill():
            prefill_entered.set()
            try:
                if disconnect != "normal":
                    await asyncio.Future()
            finally:
                await asyncio.sleep(0.01)  # Verify a real join, not just cancel().
                prefill_joined.set()

        async def request_json():
            return {"model": "test", "prompt": [1, 2, 3], "stream": True, "max_tokens": 2}

        async def request_body():
            return b"request"

        async def send(message):
            if disconnect == "before-iteration":
                raise OSError("client disconnected before response start")
            if message["type"] == "http.response.body" and message.get("more_body"):
                body_sent.set()
                if disconnect == "send-error":
                    raise OSError("client disconnected while sending a chunk")
                if disconnect in ("receive-disconnect", "task-cancel"):
                    await asyncio.Future()

        async def receive():
            await (reading if disconnect == "read-disconnect" else body_sent).wait()
            return {"type": "http.disconnect"}

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond), base_url="http://decode") as client:
            state = proxy.ProxyState([], [])
            decoder = SimpleNamespace(client=client, url="http://decode", active_tokens=0)
            state.decoders = [decoder]
            state.decoder_heap = [(0, 0, decoder)]
            args = SimpleNamespace(host="localhost", port=8000, max_retries=1, retry_delay=0)
            request = SimpleNamespace(json=request_json, body=request_body)
            with (
                patch.object(proxy, "proxy_state", state),
                patch.object(proxy, "global_args", args, create=True),
                patch.object(state, "release_decoder", wraps=state.release_decoder) as release,
            ):
                response = await proxy._handle_completions("/completions", request)
                assert decoder.active_tokens > 0
                parent_id = next(iter(state.metaserver_expected_ids))
                dispatch = asyncio.create_task(prefill())
                state.metaserver_dispatch_tasks[parent_id] = dispatch
                await prefill_entered.wait()
                if disconnect == "normal":
                    await dispatch
                version = "2.3" if disconnect in ("receive-disconnect", "read-disconnect") else "2.4"
                scope = {"asgi": {"spec_version": version}}
                if disconnect == "task-cancel":
                    task = asyncio.create_task(response(scope, receive, send))
                    await body_sent.wait()
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                elif disconnect in ("send-error", "before-iteration"):
                    with pytest.raises(ClientDisconnect):
                        await response(scope, receive, send)
                else:
                    await response(scope, receive, send)
                assert prefill_joined.is_set() and dispatch.done()
                assert dispatch.cancelled() is (disconnect != "normal")
                assert decoder.active_tokens == 0 and release.call_count == 1
                assert not state.req_data_dict and not state.metaserver_expected_ids
                assert not state.metaserver_params and not state.metaserver_ready_events
                assert not state.metaserver_dispatch_tasks
                if disconnect == "before-iteration":
                    assert not opened
                else:
                    assert len(opened) == 1 and http_closed.is_set()

    asyncio.run(exercise())
