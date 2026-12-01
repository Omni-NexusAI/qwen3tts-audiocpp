"""Contracts for opt-in take selection on short clone requests."""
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
SPEC = importlib.util.spec_from_file_location("candidate_supervisor_take_selection_test", SUPERVISOR)
assert SPEC and SPEC.loader
supervisor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(supervisor)
ts = supervisor.take_selection

MODEL = "qwen3-tts-1.7b-base-bf16"
STEP = supervisor.TAKE_SEED_STEP


def wav_bytes() -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(24000)
        writer.writeframes(b"\x01\x00" * 24000)
    return output.getvalue()


def take_pcm(seed: int) -> bytes:
    return int(seed).to_bytes(4, "little") * 1200


def score(passed: bool, *, similarity: float = 0.95, in_band: bool | None = True) -> "ts.TakeScore":
    return ts.TakeScore(0.5, similarity, 0.9, 120.0, in_band, passed)


class _JsonRequest:
    def __init__(self, payload: dict, headers: dict | None = None) -> None:
        self.payload = payload
        self.headers = headers or {}

    async def json(self) -> dict:
        return copy.deepcopy(self.payload)

    async def is_disconnected(self) -> bool:
        return False


class TakeSelectionContractTests(unittest.TestCase):
    PATCHED = (
        "_read_tuning_profiles", "_assert_synthesis_ready", "_voice_clone_response",
        "_revalidate_generation_admission", "_record_event", "_take_calibration",
        "NATIVE_INCREMENTAL_PCM_ENABLED", "TAKE_SELECTION_SETTINGS_PATH", "VOICE_LIBRARY_DIR",
    )

    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.originals = {name: getattr(supervisor, name) for name in self.PATCHED}
        self.original_score = ts.score_take
        self.original_state = dict(supervisor.state)
        self.original_settings = dict(supervisor.take_selection_settings)
        supervisor.VOICE_LIBRARY_DIR = Path(self.folder.name)
        supervisor.TAKE_SELECTION_SETTINGS_PATH = Path(self.folder.name) / "take_selection_settings.json"
        supervisor.take_selection_settings.clear()
        supervisor.take_selection_settings.update(supervisor._default_take_selection_settings())
        document = supervisor._default_tuning_profiles()
        supervisor._read_tuning_profiles = lambda: document
        supervisor.state.update(activeModel=MODEL, state="loaded")
        supervisor.NATIVE_INCREMENTAL_PCM_ENABLED = False
        supervisor._revalidate_generation_admission = lambda *_args, **_kwargs: None
        self.events: list[tuple[str, dict]] = []
        supervisor._record_event = lambda name, **fields: self.events.append((name, fields))
        self.pinned = False

        async def ready(payload: dict) -> str:
            payload["_lifecycle_pair_supplied"] = self.pinned
            return MODEL

        supervisor._assert_synthesis_ready = ready
        self.calls: list[dict] = []
        self.fail_from_call: int | None = None

        async def respond(payload: dict, *, request=None):
            self.assert_engine_payload_is_clean(payload)
            call = len(self.calls)
            seed = payload["_tuning_snapshot"]["engine_fields"].get("seed")
            self.calls.append({"seed": seed, "format": payload["response_format"], "stream": payload["stream"]})
            if self.fail_from_call is not None and call >= self.fail_from_call:
                return supervisor.Response(content=b'{"detail":"engine failed"}', status_code=502)
            request_id = f"{call:032x}"
            supervisor.REQUEST_OUTCOMES[request_id] = {"state": "completed"}
            body = take_pcm(seed) if seed is not None else b"\x07\x00" * 2400
            return supervisor.Response(content=body, media_type="audio/pcm", headers={
                "X-TTS-Request-Id": request_id, "X-TTS-Model": MODEL,
                "X-TTS-Native-Engine-Chunk-Proof": "stale-if-forwarded", "X-AudioCPP-Termination": "eos",
            })

        supervisor._voice_clone_response = respond
        self.calibrating = False

        async def calibration(_payload: dict, _model: str, *, wait: bool):
            return None if self.calibrating and not wait else ("encoder", "calibration")

        supervisor._take_calibration = calibration
        self.scores: list = []
        ts.score_take = lambda *_args, **_kwargs: self.scores.pop(0)
        self.reference = base64.b64encode(wav_bytes()).decode("ascii")

    def tearDown(self) -> None:
        for name, value in self.originals.items():
            setattr(supervisor, name, value)
        ts.score_take = self.original_score
        supervisor.state.clear()
        supervisor.state.update(self.original_state)
        supervisor.take_selection_settings.clear()
        supervisor.take_selection_settings.update(self.original_settings)
        supervisor.REQUEST_OUTCOMES.clear()
        self.folder.cleanup()

    def assert_engine_payload_is_clean(self, payload: dict) -> None:
        self.assertNotIn("take_selection", payload)

    def body(self, text: str = "Okay, done.", **extra) -> dict:
        return {
            "input": text, "task_type": "Base", "ref_audio": self.reference, "ref_text": "Exact reference transcript.",
            "response_format": "pcm", "stream": False,
            "tuning": {"provider": supervisor.TUNING_PROVIDER, "scope": "realtime", "profile_id": "low-latency",
                       "overrides": {"seed": 7}},
            **extra,
        }

    def speak(self, body: dict, headers: dict | None = None):
        return asyncio.run(supervisor.speech(_JsonRequest(body, headers)))

    # -- off unless asked for -----------------------------------------------------

    def test_default_request_is_untouched(self) -> None:
        self.assertFalse(supervisor._default_take_selection_settings()["apply_to_all"])
        response = self.speak(self.body())
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(response.body, take_pcm(7))
        self.assertNotIn("x-tts-take-selection", response.headers)
        self.assertEqual(response.headers["x-tts-native-engine-chunk-proof"], "stale-if-forwarded")
        self.assertEqual([name for name, _fields in self.events], ["generation-start"])

    def test_an_explicit_false_opts_out_of_the_server_wide_switch(self) -> None:
        supervisor._update_take_selection({"apply_to_all": True})
        response = self.speak(self.body(take_selection=False))
        self.assertEqual(len(self.calls), 1)
        self.assertNotIn("x-tts-take-selection", response.headers)
        response = self.speak(self.body(), {"x-tts-take-selection": "off"})
        self.assertNotIn("x-tts-take-selection", response.headers)

    # -- selection ----------------------------------------------------------------

    def test_a_first_take_that_passes_is_the_request_s_own_audio(self) -> None:
        self.scores = [score(True)]
        response = self.speak(self.body(take_selection=True))
        self.assertEqual(self.calls, [{"seed": 7, "format": "pcm", "stream": False}])
        self.assertEqual(response.body, take_pcm(7))
        self.assertEqual(response.media_type, "audio/pcm")
        headers = response.headers
        self.assertEqual(headers["x-tts-take-selection"], "applied")
        self.assertEqual(headers["x-tts-take-selection-takes"], "1")
        self.assertEqual(headers["x-tts-take-selection-picked"], "1")
        self.assertEqual(headers["x-tts-take-selection-passed"], "true")
        self.assertEqual(headers["x-tts-seed"], "7")
        self.assertEqual(headers["x-tts-streaming-mode"], supervisor.TAKE_SELECTION_MODE)
        self.assertEqual(headers["x-tts-model"], MODEL)
        self.assertEqual(headers["x-audiocpp-termination"], "eos")
        # Whole takes were generated first, so nothing may claim incremental delivery.
        self.assertFalse([name for name in headers if name.startswith("x-tts-native-")])

    def test_a_failed_take_is_retried_with_a_derived_seed(self) -> None:
        self.scores = [score(False), score(True)]
        response = self.speak(self.body(take_selection=True))
        second = (7 + STEP) & 0xFFFFFFFF
        self.assertEqual([call["seed"] for call in self.calls], [7, second])
        self.assertEqual(response.body, take_pcm(second))
        self.assertEqual(response.headers["x-tts-take-selection-picked"], "2")
        self.assertEqual(response.headers["x-tts-seed"], str(second))
        # Same request, same seed: the same takes in the same order.
        self.calls.clear()
        self.scores = [score(False), score(True)]
        self.speak(self.body(take_selection=True))
        self.assertEqual([call["seed"] for call in self.calls], [7, second])

    def test_when_nothing_passes_the_best_take_is_sent(self) -> None:
        self.scores = [score(False, similarity=0.99, in_band=False), score(False, similarity=0.91),
                       score(False, similarity=0.93)]
        response = self.speak(self.body(take_selection=True))
        self.assertEqual(len(self.calls), 3)
        # In the pitch band beats a higher similarity outside it; then similarity decides.
        self.assertEqual(response.headers["x-tts-take-selection-picked"], "3")
        self.assertEqual(response.headers["x-tts-take-selection-passed"], "false")
        self.assertEqual(response.body, take_pcm((7 + 2 * STEP) & 0xFFFFFFFF))

    def test_the_request_can_cap_the_number_of_takes(self) -> None:
        self.scores = [score(False), score(False)]
        response = self.speak(self.body(take_selection={"max_takes": 2}))
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(response.headers["x-tts-take-selection-takes"], "2")
        for bad in ({"max_takes": 0}, {"max_takes": 9}, {"max_takes": True}, {"other": 1}, "yes", 3):
            with self.assertRaises(HTTPException) as raised:
                self.speak(self.body(take_selection=bad))
            self.assertEqual(raised.exception.status_code, 422)

    def test_the_added_time_limit_stops_retries(self) -> None:
        supervisor._update_take_selection({"max_added_seconds": 0})
        self.scores = [score(False)]
        response = self.speak(self.body(take_selection=True))
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(response.headers["x-tts-take-selection-passed"], "false")

    def test_a_request_without_a_seed_gets_one_and_reports_it(self) -> None:
        body = self.body(take_selection=True)
        body["tuning"]["overrides"] = {}
        self.scores = [score(True)]
        response = self.speak(body)
        seed = self.calls[0]["seed"]
        self.assertIsInstance(seed, int)
        self.assertEqual(response.headers["x-tts-seed"], str(seed))

    def test_the_header_and_the_server_wide_switch_also_select(self) -> None:
        self.scores = [score(True)]
        self.assertEqual(self.speak(self.body(), {"x-tts-take-selection": "on"}).headers["x-tts-take-selection"], "applied")
        supervisor._update_take_selection({"apply_to_all": True})
        self.scores = [score(True)]
        self.assertEqual(self.speak(self.body()).headers["x-tts-take-selection"], "applied")
        with self.assertRaises(HTTPException):
            self.speak(self.body(), {"x-tts-take-selection": "maybe"})

    def test_what_was_tried_is_recorded_without_content(self) -> None:
        self.scores = [score(False), score(True)]
        response = self.speak(self.body(take_selection=True))
        record = supervisor.REQUEST_OUTCOMES[response.headers["x-tts-request-id"]]
        self.assertEqual(record["takeSelection"]["picked"], 2)
        self.assertEqual(len(record["takeSelection"]["takes"]), 2)
        name, fields = self.events[-1]
        self.assertEqual(name, "take-selection")
        self.assertEqual(set(fields), {"model_id", "takes", "picked", "passed", "elapsedMs"})
        self.assertNotIn(self.reference, json.dumps(fields))

    # -- errors -------------------------------------------------------------------

    def test_a_failed_first_take_is_the_answer(self) -> None:
        self.fail_from_call = 0
        response = self.speak(self.body(take_selection=True))
        self.assertEqual(response.status_code, 502)
        self.assertEqual(len(self.calls), 1)

    def test_a_failed_later_take_does_not_lose_the_first(self) -> None:
        self.fail_from_call = 1
        self.scores = [score(False)]
        response = self.speak(self.body(take_selection=True))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.body, take_pcm(7))
        self.assertEqual(response.headers["x-tts-take-selection-takes"], "1")

    # -- requests it leaves alone -------------------------------------------------

    def assert_skipped(self, response, reason: str) -> None:
        self.assertEqual(response.headers["x-tts-take-selection"], f"skipped-{reason}")
        self.assertEqual(len(self.calls), 1)
        self.calls.clear()

    def test_ineligible_requests_are_delivered_the_normal_way_and_say_why(self) -> None:
        self.assert_skipped(self.speak(self.body("This sentence is far longer than a short acknowledgement would be.", take_selection=True)), "long-text")
        self.assert_skipped(self.speak(self.body(take_selection=True, response_format="wav")), "format")
        self.pinned = True
        self.assert_skipped(self.speak(self.body(take_selection=True)), "pinned-engine")
        self.pinned = False
        self.calibrating = True
        self.assert_skipped(self.speak(self.body(take_selection=True)), "calibrating")

    def test_a_missing_scorer_is_reported_not_fatal(self) -> None:
        original = supervisor.take_selection
        supervisor.take_selection = None
        try:
            self.assert_skipped(self.speak(self.body(take_selection=True)), "unavailable")
            self.assertFalse(supervisor._take_selection_status()["available"])
        finally:
            supervisor.take_selection = original

    # -- settings -----------------------------------------------------------------

    def test_settings_are_validated_and_persisted(self) -> None:
        result = supervisor._update_take_selection({"apply_to_all": True, "max_takes": 2, "max_chars": 60})
        self.assertEqual(result["take_selection"]["max_takes"], 2)
        saved = json.loads(supervisor.TAKE_SELECTION_SETTINGS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(saved, {"apply_to_all": True, "max_takes": 2, "max_chars": 60, "max_added_seconds": 2.0})
        self.assertEqual(supervisor._load_take_selection_settings(), saved)
        for bad in ({"apply_to_all": "yes"}, {"max_takes": 0}, {"max_takes": 6}, {"max_chars": 0},
                    {"max_added_seconds": 11}, {"unknown": 1}):
            with self.assertRaises(HTTPException) as raised:
                supervisor._update_take_selection(bad)
            self.assertEqual(raised.exception.status_code, 422)
        supervisor.TAKE_SELECTION_SETTINGS_PATH.write_text('{"max_takes": "many"}', encoding="utf-8")
        self.assertEqual(supervisor._load_take_selection_settings(), supervisor._default_take_selection_settings())

    def test_the_route_is_local_only(self) -> None:
        patterns = {pattern.pattern for _method, pattern in supervisor.REMOTE_ALLOWED_ROUTES}
        self.assertFalse([pattern for pattern in patterns if "take-selection" in pattern])


if __name__ == "__main__":
    unittest.main()
