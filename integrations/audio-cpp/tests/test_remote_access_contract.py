"""Contracts for the gated remote port: off by default, one API key, speech routes only."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import re
import tempfile
import unittest
from pathlib import Path

from fastapi import HTTPException

ROOT = Path(__file__).parents[3]
SUPERVISOR = Path(__file__).parents[1] / "supervisor.py"
SPEC = importlib.util.spec_from_file_location("candidate_supervisor_remote_access_test", SUPERVISOR)
assert SPEC and SPEC.loader
supervisor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(supervisor)


class _Inner:
    """Stands in for the app: records what the gate let through."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, scope, receive, send) -> None:
        self.calls.append((scope["method"], scope["path"]))
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/plain")]})
        await send({"type": "http.response.body", "body": b"inner"})


def call(gate, method: str, path: str, key: str | None = None, *, scheme: str = "Bearer", kind: str = "http"):
    sent: list[dict] = []
    headers = [(b"authorization", f"{scheme} {key}".encode("latin-1"))] if key is not None else []
    scope = {"type": kind, "method": method, "path": path, "headers": headers, "query_string": b""}

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(gate(scope, receive, send))
    if kind != "http":
        return None, {}, sent
    start = next(message for message in sent if message["type"] == "http.response.start")
    body = b"".join(message.get("body", b"") for message in sent if message["type"] == "http.response.body")
    return start["status"], {name.decode().lower(): value.decode() for name, value in start["headers"]}, body


class RemoteAccessContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.originals = {name: getattr(supervisor, name) for name in (
            "REMOTE_ACCESS_SETTINGS_PATH", "VOICE_LIBRARY_DIR", "REMOTE_ACCESS_ENV_KEY",
            "remote_access_failed_attempts", "_record_event",
        )}
        self.original_settings = dict(supervisor.remote_access_settings)
        supervisor.VOICE_LIBRARY_DIR = Path(self.folder.name)
        supervisor.REMOTE_ACCESS_SETTINGS_PATH = Path(self.folder.name) / "remote_access.json"
        supervisor.REMOTE_ACCESS_ENV_KEY = ""
        supervisor.remote_access_failed_attempts = 0
        supervisor.remote_access_settings.clear()
        supervisor.remote_access_settings.update(supervisor._default_remote_access_settings())
        self.events: list[tuple[str, dict]] = []
        supervisor._record_event = lambda name, **fields: self.events.append((name, fields))
        self.inner = _Inner()
        self.gate = supervisor.RemoteAccessGate(self.inner)

    def tearDown(self) -> None:
        for name, value in self.originals.items():
            setattr(supervisor, name, value)
        supervisor.remote_access_settings.clear()
        supervisor.remote_access_settings.update(self.original_settings)
        self.folder.cleanup()

    def enable(self) -> str:
        return supervisor._update_remote_access({"enabled": True})["key"]

    # -- off by default, fail closed ----------------------------------------------

    def test_remote_access_is_off_by_default_and_refuses_everything(self) -> None:
        self.assertEqual(supervisor._default_remote_access_settings()["enabled"], False)
        status, _headers, _body = call(self.gate, "POST", "/v1/audio/speech", "anything")
        self.assertEqual(status, 503)
        self.assertEqual(self.inner.calls, [])

    def test_a_key_alone_does_not_open_the_port(self) -> None:
        key = supervisor._update_remote_access({"generate_key": True})["key"]
        self.assertFalse(supervisor._remote_access_status()["active"])
        self.assertEqual(call(self.gate, "GET", "/health", key)[0], 503)

    def test_switching_on_without_a_key_creates_one_and_returns_it_once(self) -> None:
        first = supervisor._update_remote_access({"enabled": True})
        self.assertRegex(first["key"], r"^acpp_[A-Za-z0-9_-]{40,}$")
        again = supervisor._update_remote_access({"enabled": True})
        self.assertNotIn("key", again)
        self.assertTrue(again["remote_access"]["active"])

    def test_a_damaged_settings_file_loads_as_off(self) -> None:
        supervisor.REMOTE_ACCESS_SETTINGS_PATH.write_text('{"enabled": "yes", "key_sha256": "short"}', encoding="utf-8")
        loaded = supervisor._load_remote_access_settings()
        self.assertEqual(loaded, {"enabled": False, "key_sha256": None, "key_created_at": None})

    # -- the key ------------------------------------------------------------------

    def test_only_the_hash_of_the_key_is_stored_or_reported(self) -> None:
        key = self.enable()
        stored = supervisor.REMOTE_ACCESS_SETTINGS_PATH.read_text(encoding="utf-8")
        self.assertNotIn(key, stored)
        self.assertRegex(json.loads(stored)["key_sha256"], r"^[0-9a-f]{64}$")
        self.assertNotIn(key, json.dumps(supervisor._remote_access_status()))
        self.assertNotIn(key, json.dumps(self.events))

    def test_missing_wrong_or_malformed_keys_are_refused_and_counted(self) -> None:
        key = self.enable()
        for attempt in (None, "wrong", key + "x", ""):
            status, headers, _body = call(self.gate, "POST", "/v1/audio/speech", attempt)
            self.assertEqual(status, 401)
            self.assertEqual(headers["www-authenticate"], "Bearer")
        self.assertEqual(call(self.gate, "POST", "/v1/audio/speech", key, scheme="Basic")[0], 401)
        self.assertEqual(self.inner.calls, [])
        self.assertEqual(supervisor._remote_access_status()["failedAttempts"], 5)

    def test_a_replaced_key_stops_working_and_a_revoked_key_closes_the_port(self) -> None:
        old = self.enable()
        new = supervisor._update_remote_access({"generate_key": True})["key"]
        self.assertEqual(call(self.gate, "GET", "/health", old)[0], 401)
        self.assertEqual(call(self.gate, "GET", "/health", new)[0], 200)
        supervisor._update_remote_access({"revoke_key": True})
        self.assertEqual(call(self.gate, "GET", "/health", new)[0], 503)

    def test_an_environment_key_works_only_once_switched_on(self) -> None:
        supervisor.REMOTE_ACCESS_ENV_KEY = "from-the-environment"
        self.assertEqual(call(self.gate, "GET", "/health", "from-the-environment")[0], 503)
        result = supervisor._update_remote_access({"enabled": True})
        self.assertNotIn("key", result)
        self.assertEqual(result["remote_access"]["keySource"], "environment")
        self.assertEqual(call(self.gate, "GET", "/health", "from-the-environment")[0], 200)

    def test_settings_reject_values_that_are_not_true_or_false(self) -> None:
        for payload in ({"enabled": "true"}, {"generate_key": 1}, {"generate_key": True, "revoke_key": True}):
            with self.assertRaises(HTTPException) as raised:
                supervisor._update_remote_access(payload)
            self.assertEqual(raised.exception.status_code, 422)

    # -- what is reachable --------------------------------------------------------

    def test_speech_routes_pass_with_the_key(self) -> None:
        key = self.enable()
        allowed = [
            ("POST", "/v1/audio/speech"), ("POST", "/v1/audio/voice-clone"),
            ("GET", "/v1/audio/outcomes/" + "a" * 32), ("GET", "/health"), ("GET", "/control/status"),
            ("GET", "/v1/models"), ("GET", "/v1/backend/models"), ("GET", "/v1/voices"),
            ("GET", "/v1/voices/profiles"), ("GET", "/v1/tuning/profiles"),
            ("POST", "/v1/tuning/resolve"), ("POST", "/v1/backend/models/switch"),
        ]
        for method, path in allowed:
            self.assertEqual(call(self.gate, method, path, key)[0], 200, (method, path))
        self.assertEqual(self.inner.calls, allowed)

    def test_everything_else_is_refused_even_with_the_key(self) -> None:
        key = self.enable()
        blocked = [
            ("POST", "/v1/voices/profiles"), ("POST", "/v1/voices/profiles/abc"), ("PATCH", "/v1/voices/profiles/abc"),
            ("DELETE", "/v1/voices/profiles/abc"), ("GET", "/v1/voices/profiles/abc"),
            ("POST", "/v1/voices/profiles/abc/select"), ("POST", "/v1/backend/models/unload"),
            ("POST", "/control/switch"), ("GET", "/control/gpu-guard"), ("POST", "/control/gpu-guard"),
            ("GET", "/control/remote-access"), ("POST", "/control/remote-access"),
            ("POST", "/v1/tuning/profiles"), ("PUT", "/v1/tuning/selection"), ("PUT", "/v1/voice-studio/settings"),
            ("GET", "/v1/audio/speech"), ("POST", "/v1/audio/speech/"), ("POST", "/v1/audio/speech/../../control/switch"),
            ("OPTIONS", "/v1/audio/speech"), ("GET", "/"), ("GET", "/docs"), ("GET", "/openapi.json"),
        ]
        for method, path in blocked:
            self.assertEqual(call(self.gate, method, path, key)[0], 403, (method, path))
        self.assertEqual(self.inner.calls, [])

    def test_every_remote_route_exists_in_the_app_and_none_changes_voices_or_settings(self) -> None:
        declared = {(method, route.path) for route in supervisor.app.routes
                    for method in getattr(route, "methods", None) or ()}
        for method, pattern in supervisor.REMOTE_ALLOWED_ROUTES:
            sample = re.sub(r"\[0-9a-f\]\{32\}", "{request_id}", pattern.pattern)
            self.assertIn((method, sample), declared)
            self.assertNotRegex(pattern.pattern, r"select|unload|settings|gpu-guard|remote-access|import|export")
        writes = {pattern.pattern for method, pattern in supervisor.REMOTE_ALLOWED_ROUTES if method != "GET"}
        self.assertEqual(writes, {"/v1/audio/speech", "/v1/audio/voice-clone", "/v1/tuning/resolve",
                                  "/v1/backend/models/switch"})

    def test_websockets_are_closed(self) -> None:
        self.enable()
        _status, _headers, sent = call(self.gate, "GET", "/v1/audio/speech", "x", kind="websocket")
        self.assertEqual(sent, [{"type": "websocket.close", "code": 1008}])
        self.assertEqual(self.inner.calls, [])

    # -- the local port and what is published --------------------------------------

    def test_the_local_app_has_no_key_check_and_status_reports_remote_access(self) -> None:
        self.assertEqual(supervisor.app.user_middleware, [])
        originals = supervisor._models, supervisor._reconcile_engine
        supervisor._models = lambda: {}
        supervisor._reconcile_engine = lambda: None
        try:
            status = asyncio.run(supervisor.control_status())
        finally:
            supervisor._models, supervisor._reconcile_engine = originals
        self.assertEqual(status["remoteAccess"]["enabled"], False)
        self.assertEqual(status["remoteAccess"]["containerPort"], 8082)

    def test_compose_publishes_every_port_on_loopback_by_default(self) -> None:
        for name in ("compose.yml", "integrations/audio-cpp/compose.candidate.yml"):
            text = (ROOT / name).read_text(encoding="utf-8")
            ports = re.findall(r'^\s*- "([^"]+:\d+)"\s*$', text, flags=re.M)
            self.assertEqual(len(ports), 3, name)
            for port in ports:
                self.assertTrue(
                    port.startswith("127.0.0.1:") or port.startswith("${AUDIO_CPP_REMOTE_BIND:-127.0.0.1}:"), port)
            self.assertIn('"${AUDIO_CPP_REMOTE_BIND:-127.0.0.1}:${AUDIO_CPP_REMOTE_PORT:-8894}:8082"', text)

    def test_the_remote_listener_shares_the_app_without_running_its_startup_twice(self) -> None:
        source = SUPERVISOR.read_text(encoding="utf-8")
        self.assertIn('RemoteAccessGate(app), host="0.0.0.0", port=REMOTE_ACCESS_PORT, lifespan="off"', source)
        self.assertIn("asyncio.run(_serve())", source)


if __name__ == "__main__":
    unittest.main()
