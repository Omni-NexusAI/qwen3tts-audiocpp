"""Contracts for alternating clone voices: kept prepared references and the prepare call."""
from __future__ import annotations

import asyncio
import base64
import copy
import importlib.util
import io
import json
import tempfile
import unittest
import wave
from pathlib import Path

from fastapi import HTTPException

SUPERVISOR = Path(__file__).parents[1] / "supervisor.py"
SPEC = importlib.util.spec_from_file_location("candidate_supervisor_translation_readiness_test", SUPERVISOR)
assert SPEC and SPEC.loader
supervisor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(supervisor)

MODEL = "qwen3-tts-1.7b-base-bf16"


def wav_bytes(seconds: int = 1) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(24000)
        writer.writeframes(b"\x01\x00" * seconds * 24000)
    return output.getvalue()


class _JsonRequest:
    def __init__(self, payload) -> None:
        self.payload = payload

    async def json(self):
        return copy.deepcopy(self.payload)

    async def is_disconnected(self) -> bool:
        return False


class _FakeNativeResponse:
    def __init__(self, chunks: list[bytes], headers: dict[str, str]) -> None:
        self.headers = headers
        self.cleanups = 0
        self._chunks = chunks
        self.body_iterator = self._iterate()

    async def _iterate(self):
        for chunk in self._chunks:
            yield chunk

    async def _cleanup(self) -> None:
        self.cleanups += 1


class TranslationReadinessContractTests(unittest.TestCase):
    PATCHED = (
        "_read_tuning_profiles", "_assert_synthesis_ready", "_voice_clone_response",
        "_native_clone_pcm_response", "_revalidate_generation_admission", "_record_event",
        "_write_candidate_profile", "_candidate_profile_response", "_models", "_template",
        "NATIVE_INCREMENTAL_PCM_ENABLED", "ACTIVE_CONFIG", "engine",
    )

    def setUp(self) -> None:
        self.originals = {name: getattr(supervisor, name) for name in self.PATCHED}
        self.original_popen = supervisor.subprocess.Popen
        self.original_state = dict(supervisor.state)
        self.document = supervisor._default_tuning_profiles()
        supervisor._read_tuning_profiles = lambda: self.document
        supervisor.state.update(activeModel=MODEL, state="loaded")
        self.events: list[tuple[str, dict]] = []
        supervisor._record_event = lambda name, **fields: self.events.append((name, fields))
        supervisor._revalidate_generation_admission = lambda *_args, **_kwargs: None

        async def ready(_payload: dict) -> str:
            return MODEL

        supervisor._assert_synthesis_ready = ready
        self.reference = base64.b64encode(wav_bytes()).decode("ascii")

    def tearDown(self) -> None:
        for name, value in self.originals.items():
            setattr(supervisor, name, value)
        supervisor.subprocess.Popen = self.original_popen
        supervisor.state.clear()
        supervisor.state.update(self.original_state)
        supervisor.REQUEST_OUTCOMES.clear()

    def reference_body(self, **extra) -> dict:
        return {"task_type": "Base", "ref_audio": self.reference, "ref_text": "Exact reference transcript.",
                "language": "English", **extra}

    # -- kept prepared references -------------------------------------------------

    def test_default_keeps_four_prepared_references(self) -> None:
        self.assertEqual(supervisor.VOICE_PROMPT_CACHE_SLOTS, 4)

    def test_engine_start_configuration_carries_the_slot_count(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            supervisor.ACTIVE_CONFIG = Path(folder) / "active.json"
            supervisor._models = lambda: {MODEL: {"id": MODEL, "session_options": {"kept": "yes"}}}
            supervisor._template = lambda: {"models": []}
            supervisor.subprocess.Popen = lambda *_args, **_kwargs: object()
            supervisor._start_engine(MODEL)
            config = json.loads(supervisor.ACTIVE_CONFIG.read_text(encoding="utf-8"))
        options = config["models"][0]["session_options"]
        self.assertEqual(options["qwen3_tts.voice_prompt_cache_slots"], "4")
        self.assertEqual(options["kept"], "yes")
        started = [fields for name, fields in self.events if name == "child-start"]
        self.assertEqual(started[0]["voicePromptCacheSlots"], 4)

    # -- voice creation returns its id --------------------------------------------

    def test_creating_a_voice_returns_its_id(self) -> None:
        written: list[str] = []
        supervisor._write_candidate_profile = lambda profile_id, _payload: written.append(profile_id)
        supervisor._candidate_profile_response = lambda: {"voices": [], "selectedVoice": None}
        result = asyncio.run(supervisor.create_voice_profile(self.reference_body(name="Speaker A")))
        self.assertEqual([result["id"]], written)
        self.assertRegex(result["id"], r"^[0-9a-f]{12}$")
        self.assertEqual(result["voice"], f"clone:{result['id']}")
        self.assertIn("voices", result)

    # -- prepare ------------------------------------------------------------------

    def _buffered(self, *, status: int = 200, content: bytes = b"\x01\x00" * 2400, prompt_ms=2200.3):
        captured: dict = {}

        async def respond(payload: dict, *, request=None):
            captured.update(payload)
            request_id = "a" * 32
            supervisor.REQUEST_OUTCOMES[request_id] = {"state": "completed", "promptMs": prompt_ms}
            return supervisor.Response(content=content, status_code=status, headers={
                "X-TTS-Request-Id": request_id, "X-TTS-Reference-Used-Seconds": "1.0"})

        supervisor.NATIVE_INCREMENTAL_PCM_ENABLED = False
        supervisor._voice_clone_response = respond
        return captured

    def test_prepare_runs_one_short_private_utterance_and_returns_no_audio(self) -> None:
        captured = self._buffered()
        response = asyncio.run(supervisor.prepare_voice(_JsonRequest(self.reference_body(
            input="This text must not be spoken.", seed=99, response_format="wav",
            tuning={"profile_id": "low-latency"}))))
        result = json.loads(response.body)
        self.assertEqual(response.media_type, "application/json")
        self.assertTrue(result["prepared"])
        self.assertEqual(result["promptMs"], 2200.3)
        self.assertEqual(result["voicePromptCacheSlots"], 4)
        self.assertEqual(result["model"], MODEL)
        self.assertGreaterEqual(result["elapsedMs"], 0)
        self.assertEqual(captured["input"], supervisor.PREPARE_VOICE_TEXT)
        self.assertEqual(captured["response_format"], "pcm")
        self.assertFalse(captured["stream"])
        self.assertNotIn("seed", captured)
        self.assertEqual(captured["ref_audio"], self.reference)
        self.assertEqual(captured["ref_text"], "Exact reference transcript.")
        self.assertEqual(captured["_tuning_snapshot"]["id"], "low-latency")
        self.assertEqual([name for name, _fields in self.events], ["voice-prepared"])
        # The event is a diagnostic: timings only, never the reference or its words.
        self.assertEqual(set(self.events[0][1]), {"model_id", "promptMs", "elapsedMs", "voicePromptCacheSlots"})

    def test_prepare_uses_the_native_path_when_enabled_and_always_cleans_up(self) -> None:
        captured: dict = {}
        native = _FakeNativeResponse([b"\x01\x00" * 480, b"", b"\x01\x00" * 480], {"X-TTS-Request-Id": "b" * 32})

        async def respond(payload: dict, model_id: str, *, request=None):
            captured.update(payload, _model=model_id)
            return native

        supervisor.NATIVE_INCREMENTAL_PCM_ENABLED = True
        supervisor._native_clone_pcm_response = respond
        response = asyncio.run(supervisor.prepare_voice(_JsonRequest(self.reference_body())))
        self.assertTrue(json.loads(response.body)["prepared"])
        self.assertTrue(captured["stream"])
        self.assertEqual(captured["_model"], MODEL)
        self.assertEqual(native.cleanups, 1)

    def test_prepare_without_a_reference_is_refused(self) -> None:
        self._buffered()
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(supervisor.prepare_voice(_JsonRequest({"language": "English"})))
        self.assertEqual(raised.exception.status_code, 422)

    def test_prepare_refuses_a_non_object_body(self) -> None:
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(supervisor.prepare_voice(_JsonRequest(["not", "an", "object"])))
        self.assertEqual(raised.exception.status_code, 422)

    def test_prepare_passes_an_engine_failure_through(self) -> None:
        self._buffered(status=502, content=b'{"detail":"engine failed"}')
        response = asyncio.run(supervisor.prepare_voice(_JsonRequest(self.reference_body())))
        self.assertEqual(response.status_code, 502)
        self.assertEqual(self.events, [])

    def test_prepare_that_produced_no_audio_is_not_reported_as_prepared(self) -> None:
        self._buffered(content=b"")
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(supervisor.prepare_voice(_JsonRequest(self.reference_body())))
        self.assertEqual(raised.exception.status_code, 502)


if __name__ == "__main__":
    unittest.main()
