"""Contracts added after the security review of the remote port."""
from __future__ import annotations

import asyncio
import importlib.util
import io
import re
import tempfile
import unittest
import wave
from pathlib import Path

from fastapi import HTTPException

ROOT = Path(__file__).parents[3]
SUPERVISOR = Path(__file__).parents[1] / "supervisor.py"
SPEC = importlib.util.spec_from_file_location("candidate_supervisor_remote_hardening_test", SUPERVISOR)
assert SPEC and SPEC.loader
supervisor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(supervisor)
ts = supervisor.take_selection


class _Inner:
    """Stands in for the app; records what it saw and can be told to read the body or wait."""

    def __init__(self) -> None:
        self.remote_flags: list[bool] = []
        self.bodies: list[list[dict]] = []
        self.hold: asyncio.Event | None = None

    async def __call__(self, scope, receive, send) -> None:
        self.remote_flags.append(supervisor.REMOTE_REQUEST.get())
        messages = []
        while True:
            message = await receive()
            messages.append(message)
            if message["type"] != "http.request" or not message.get("more_body"):
                break
        self.bodies.append(messages)
        if self.hold is not None:
            await self.hold.wait()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})


async def call(gate, method, path, key, *, headers=(), chunks=(b"",)):
    sent: list[dict] = []
    pending = list(chunks)
    scope = {"type": "http", "method": method, "path": path, "query_string": b"",
             "headers": [(b"authorization", f"Bearer {key}".encode()), *headers]}

    async def receive():
        body = pending.pop(0) if pending else b""
        return {"type": "http.request", "body": body, "more_body": bool(pending)}

    async def send(message):
        sent.append(message)

    await gate(scope, receive, send)
    start = next(message for message in sent if message["type"] == "http.response.start")
    return start["status"], {name.decode().lower(): value.decode() for name, value in start["headers"]}


class RemoteHardeningContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.originals = {name: getattr(supervisor, name) for name in (
            "REMOTE_ACCESS_SETTINGS_PATH", "VOICE_LIBRARY_DIR", "REMOTE_ACCESS_ENV_KEY", "_record_event",
            "REMOTE_MAX_BODY_BYTES", "switch_model", "remote_synthesis_in_flight",
        )}
        self.original_settings = dict(supervisor.remote_access_settings)
        self.original_state = dict(supervisor.state)
        supervisor.VOICE_LIBRARY_DIR = Path(self.folder.name)
        supervisor.REMOTE_ACCESS_SETTINGS_PATH = Path(self.folder.name) / "remote_access.json"
        supervisor.REMOTE_ACCESS_ENV_KEY = ""
        supervisor.remote_access_settings.clear()
        supervisor.remote_access_settings.update(supervisor._default_remote_access_settings())
        supervisor._record_event = lambda *_args, **_kwargs: None
        supervisor.remote_synthesis_in_flight = 0
        self.inner = _Inner()
        self.gate = supervisor.RemoteAccessGate(self.inner)
        self.key = supervisor._update_remote_access({"enabled": True})["key"]

    def tearDown(self) -> None:
        for name, value in self.originals.items():
            setattr(supervisor, name, value)
        supervisor.remote_access_settings.clear()
        supervisor.remote_access_settings.update(self.original_settings)
        supervisor.state.clear()
        supervisor.state.update(self.original_state)
        self.folder.cleanup()

    # -- what the gate adds -------------------------------------------------------

    def test_requests_are_marked_remote_only_while_they_run(self) -> None:
        self.assertEqual(asyncio.run(call(self.gate, "GET", "/health", self.key))[0], 200)
        self.assertEqual(self.inner.remote_flags, [True])
        self.assertFalse(supervisor.REMOTE_REQUEST.get())

    def test_a_declared_oversized_body_is_refused_before_the_app(self) -> None:
        supervisor.REMOTE_MAX_BODY_BYTES = 100
        status, _headers = asyncio.run(call(self.gate, "POST", "/v1/audio/speech", self.key,
                                            headers=[(b"content-length", b"101")]))
        self.assertEqual(status, 413)
        self.assertEqual(self.inner.remote_flags, [])

    def test_an_undeclared_oversized_body_is_cut_off(self) -> None:
        supervisor.REMOTE_MAX_BODY_BYTES = 100
        asyncio.run(call(self.gate, "POST", "/v1/audio/speech", self.key, chunks=(b"x" * 60, b"x" * 60, b"x" * 60)))
        seen = self.inner.bodies[0]
        self.assertEqual(seen[-1]["type"], "http.disconnect")
        self.assertLessEqual(sum(len(message.get("body") or b"") for message in seen if message["type"] == "http.request"), 100)

    def test_remote_synthesis_beyond_the_limit_gets_429_and_the_count_recovers(self) -> None:
        async def scenario():
            self.inner.hold = asyncio.Event()
            running = [asyncio.create_task(call(self.gate, "POST", "/v1/audio/speech", self.key))
                       for _ in range(supervisor.REMOTE_MAX_SYNTHESIS)]
            await asyncio.sleep(0.05)
            extra = await call(self.gate, "POST", "/v1/audio/speech", self.key)
            other = asyncio.create_task(call(self.gate, "GET", "/health", self.key))
            await asyncio.sleep(0.05)
            self.inner.hold.set()
            return extra, [await task for task in running], await other

        extra, running, other = asyncio.run(scenario())
        self.assertEqual(extra[0], 429)
        self.assertEqual(extra[1]["retry-after"], "1")
        self.assertEqual([status for status, _headers in running], [200] * supervisor.REMOTE_MAX_SYNTHESIS)
        self.assertEqual(other[0], 200)  # only synthesis is counted
        self.assertEqual(supervisor.remote_synthesis_in_flight, 0)

    def test_the_voice_inventory_with_transcripts_is_not_reachable_remotely(self) -> None:
        self.assertEqual(asyncio.run(call(self.gate, "GET", "/v1/voices/profiles", self.key))[0], 403)
        self.assertEqual(asyncio.run(call(self.gate, "GET", "/v1/voices", self.key))[0], 200)

    # -- handlers that behave differently for a remote caller ----------------------

    def test_remote_callers_do_not_see_the_owner_s_events(self) -> None:
        supervisor.EVENTS.append({"action": "generation-complete", "cloneId": "private"})
        try:
            self.assertTrue(supervisor._visible_events())
            marker = supervisor.REMOTE_REQUEST.set(True)
            try:
                self.assertEqual(supervisor._visible_events(), [])
            finally:
                supervisor.REMOTE_REQUEST.reset(marker)
        finally:
            supervisor.EVENTS.pop()
        source = SUPERVISOR.read_text(encoding="utf-8")
        for handler in ("async def health", "async def control_status", "async def backend_models"):
            body = source[source.index(handler):source.index(handler) + 2600]
            self.assertIn("_visible_events()", body, handler)

    def test_a_remote_caller_may_load_but_not_swap_the_model_in_use(self) -> None:
        asked: list[str] = []

        async def switch(model_id: str):
            asked.append(model_id)
            return {"state": "loaded"}

        supervisor.switch_model = switch
        supervisor.state.update(activeModel="model-a", state="loaded")
        marker = supervisor.REMOTE_REQUEST.set(True)
        try:
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(supervisor.backend_switch({"model_key": "model-b"}))
            self.assertEqual(raised.exception.status_code, 409)
            asyncio.run(supervisor.backend_switch({"model_key": "model-a"}))
            supervisor.state.update(state="unloaded")
            asyncio.run(supervisor.backend_switch({"model_key": "model-b"}))
        finally:
            supervisor.REMOTE_REQUEST.reset(marker)
        supervisor.state.update(activeModel="model-a", state="loaded")
        asyncio.run(supervisor.backend_switch({"model_key": "model-b"}))  # local callers are not restricted
        self.assertEqual(asked, ["model-a", "model-b", "model-b"])

    def test_engine_only_fields_from_a_caller_are_dropped(self) -> None:
        payload = {"input": "hi", "voice_ref": "/voices/profiles/x/ref_audio.wav", "reference_text": "x",
                   "max_tokens": 99999, "options": {"kept": "1"}}
        supervisor._drop_engine_only_fields(payload)
        self.assertEqual(payload, {"input": "hi", "options": {"kept": "1"}})
        source = SUPERVISOR.read_text(encoding="utf-8")
        speech = source[source.index("async def speech(request: Request)"):]
        self.assertLess(speech.index("_drop_engine_only_fields(payload)"), speech.index("_resolve_request_tuning(payload)"))

    def test_remote_access_settings_require_json(self) -> None:
        class _Request:
            def __init__(self, content_type):
                self.headers = {"content-type": content_type} if content_type else {}

            async def json(self):
                return {"enabled": False}

        for content_type in (None, "text/plain", "application/x-www-form-urlencoded"):
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(supervisor.control_remote_access_update(_Request(content_type)))
            self.assertEqual(raised.exception.status_code, 415)
        response = asyncio.run(supervisor.control_remote_access_update(_Request("application/json; charset=utf-8")))
        self.assertEqual(response.status_code, 200)

    # -- listeners and deployment ---------------------------------------------------

    def test_listener_settings(self) -> None:
        source = SUPERVISOR.read_text(encoding="utf-8")
        serve = source[source.index("async def _serve"):]
        self.assertIn("TrustedHostMiddleware(app, allowed_hosts=LOCAL_ALLOWED_HOSTS)", serve)
        for setting in ('http="h11"', "h11_max_incomplete_event_size=16384", "limit_concurrency=32", "access_log=False",
                        'lifespan="off"'):
            self.assertIn(setting, serve)
        self.assertIn("host.docker.internal", supervisor.LOCAL_ALLOWED_HOSTS)  # other containers on this machine
        self.assertIn("127.0.0.1", supervisor.LOCAL_ALLOWED_HOSTS)
        studio = (ROOT / "web/hf-realtime-voice/server.py").read_text(encoding="utf-8")
        self.assertIn("app.add_middleware(TrustedHostMiddleware", studio)

    def test_container_logs_are_bounded(self) -> None:
        for name in ("compose.yml", "integrations/audio-cpp/compose.candidate.yml"):
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertRegex(text, r'logging:\s+driver: json-file\s+options:\s+max-size: "10m"\s+max-file: "3"')

    # -- references ----------------------------------------------------------------

    def test_a_reference_claiming_a_tiny_sample_rate_is_refused(self) -> None:
        def wav(rate: int, frames: int) -> bytes:
            output = io.BytesIO()
            with wave.open(output, "wb") as writer:
                writer.setnchannels(1)
                writer.setsampwidth(2)
                writer.setframerate(rate)
                writer.writeframes(b"\x01\x00" * frames)
            return output.getvalue()

        self.assertEqual(len(ts.wav_to_float_24k(wav(24000, 24000))), 24000)
        for rate, frames in ((1, 1000), (4000, 4000), (24000, 24000 * (ts.MAX_REFERENCE_SECONDS + 1))):
            with self.assertRaises(ValueError):
                ts.wav_to_float_24k(wav(rate, frames))

    def test_only_one_voice_is_measured_at_a_time_and_only_its_first_half_minute(self) -> None:
        source = SUPERVISOR.read_text(encoding="utf-8")
        self.assertIn("if task is None and TAKE_CALIBRATION_TASKS and not wait:", source)
        self.assertIn("samples[: TAKE_CALIBRATION_MAX_SECONDS * take_selection.SAMPLE_RATE]", source)
        self.assertEqual(supervisor.TAKE_CALIBRATION_MAX_SECONDS, 30)


if __name__ == "__main__":
    unittest.main()
