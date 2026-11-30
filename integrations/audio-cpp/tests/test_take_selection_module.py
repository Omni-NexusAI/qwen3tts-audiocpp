"""Unit tests for the take-selection scorer (numpy only)."""
from __future__ import annotations

import importlib.util
import io
import json
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

MODULE = Path(__file__).parents[1] / "take_selection.py"
SPEC = importlib.util.spec_from_file_location("take_selection_module_test", MODULE)
assert SPEC and SPEC.loader
ts = importlib.util.module_from_spec(SPEC)
import sys
sys.modules[SPEC.name] = ts
SPEC.loader.exec_module(ts)


def write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    header, blobs, offset = {}, [], 0
    for name, (dtype, array) in tensors.items():
        if dtype == "F32":
            raw = array.astype("<f4").tobytes()
        elif dtype == "F16":
            raw = array.astype("<f2").tobytes()
        else:  # BF16: the upper half of each float32
            raw = (array.astype("<f4").view(np.uint32) >> 16).astype("<u2").tobytes()
        header[name] = {"dtype": dtype, "shape": list(array.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    encoded = json.dumps({"__metadata__": {"format": "pt"}, **header}).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(blobs))


def tiny_weights(seed: int = 3) -> dict[str, np.ndarray]:
    """A miniature network with the checkpoint's layer names and layout."""
    rng = np.random.default_rng(seed)
    channels, part, squeeze, merged, attention, dims = 16, 2, 4, 24, 8, 10
    weights: dict[str, np.ndarray] = {}

    def conv(name: str, out: int, inp: int, kernel: int) -> None:
        weights[name + ".weight"] = (rng.standard_normal((out, inp, kernel)) * 0.2).astype(np.float32)
        weights[name + ".bias"] = (rng.standard_normal(out) * 0.05).astype(np.float32)

    conv("blocks.0.conv", channels, ts.N_MELS, 5)
    for block in (1, 2, 3):
        conv(f"blocks.{block}.tdnn1.conv", channels, channels, 1)
        for index in range(channels // part - 1):
            conv(f"blocks.{block}.res2net_block.blocks.{index}.conv", part, part, 3)
        conv(f"blocks.{block}.tdnn2.conv", channels, channels, 1)
        conv(f"blocks.{block}.se_block.conv1", squeeze, channels, 1)
        conv(f"blocks.{block}.se_block.conv2", channels, squeeze, 1)
    conv("mfa.conv", merged, 3 * channels, 1)
    conv("asp.tdnn.conv", attention, 3 * merged, 1)
    conv("asp.conv", merged, attention, 1)
    conv("fc", dims, 2 * merged, 1)
    return weights


def tone(frequency: float, seconds: float, amplitude: float = 0.3) -> np.ndarray:
    time = np.arange(int(seconds * ts.SAMPLE_RATE)) / ts.SAMPLE_RATE
    # A few harmonics, like a voiced sound.
    return (amplitude * sum(np.sin(2 * np.pi * frequency * k * time) / k for k in (1, 2, 3))).astype(np.float32)


class TakeSelectionModuleTests(unittest.TestCase):
    def test_checkpoint_reader_handles_the_three_float_layouts_and_the_prefix(self) -> None:
        values = np.array([[0.5, -1.25], [3.0, 0.0078125]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.safetensors"
            write_safetensors(path, {
                "speaker_encoder.a": ("F32", values), "speaker_encoder.b": ("F16", values),
                "speaker_encoder.c": ("BF16", values), "talker.unrelated": ("F32", values),
            })
            loaded = ts.read_safetensors(path, ts.SPEAKER_ENCODER_PREFIX)
        self.assertEqual(sorted(loaded), ["a", "b", "c"])
        for name in "abc":
            self.assertEqual(loaded[name].dtype, np.float32)
            np.testing.assert_array_equal(loaded[name], values)

    def test_checkpoint_reader_rejects_other_files(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "not.safetensors"
            path.write_bytes(b"\xff" * 64)
            with self.assertRaises(ValueError):
                ts.read_safetensors(path)

    def test_mel_front_end_matches_the_engine_s_layout(self) -> None:
        bank = ts.mel_filterbank()
        self.assertEqual(bank.shape, (ts.N_FFT // 2 + 1, ts.N_MELS))
        self.assertTrue((bank >= 0).all() and (bank.sum(axis=0) > 0).all())
        samples = tone(200.0, 1.0)
        features = ts.log_mel(samples)
        self.assertEqual(features.shape, (ts.N_MELS, 1 + (len(samples) + 768 - ts.N_FFT) // ts.HOP))
        self.assertGreaterEqual(features.min(), math.log(ts.LOG_FLOOR) - 1e-6)

    def test_encoder_gives_a_unit_embedding_for_any_length_and_is_repeatable(self) -> None:
        encoder = ts.SpeakerEncoder(tiny_weights())
        self.assertEqual(encoder.dims, 10)
        first = encoder.embed(tone(120.0, 0.5))
        self.assertEqual(first.shape, (10,))
        self.assertAlmostEqual(float(np.linalg.norm(first)), 1.0, places=5)
        np.testing.assert_array_equal(first, encoder.embed(tone(120.0, 0.5)))
        self.assertAlmostEqual(float(np.linalg.norm(encoder.embed(tone(120.0, 2.0)))), 1.0, places=5)
        with self.assertRaises(ValueError):
            ts.SpeakerEncoder({"fc.weight": np.zeros((1, 1, 1), np.float32)})

    def test_median_pitch(self) -> None:
        self.assertAlmostEqual(ts.median_pitch(tone(120.0, 1.0)), 120.0, delta=2.0)
        self.assertAlmostEqual(ts.median_pitch(tone(240.0, 1.0)), 240.0, delta=4.0)
        self.assertIsNone(ts.median_pitch(np.zeros(ts.SAMPLE_RATE, np.float32)))
        self.assertIsNone(ts.median_pitch(tone(120.0, 0.02)))

    def test_wav_decoding_mixes_down_and_resamples(self) -> None:
        stereo = np.stack([tone(200.0, 0.5), tone(200.0, 0.5)], axis=1)
        output = io.BytesIO()
        with wave.open(output, "wb") as writer:
            writer.setnchannels(2)
            writer.setsampwidth(2)
            writer.setframerate(48000)
            writer.writeframes((np.repeat(stereo, 2, axis=0) * 32767).astype("<i2").tobytes())
        samples = ts.wav_to_float_24k(output.getvalue())
        self.assertEqual(samples.dtype, np.float32)
        self.assertAlmostEqual(len(samples) / ts.SAMPLE_RATE, 0.5, places=2)
        self.assertAlmostEqual(ts.median_pitch(samples), 200.0, delta=4.0)

    def test_calibration_and_the_pass_rule(self) -> None:
        encoder = ts.SpeakerEncoder(tiny_weights())
        reference = tone(120.0, 3.0)
        calibration = ts.calibrate(encoder, reference)
        self.assertAlmostEqual(calibration.pitch_hz, 120.0, delta=2.0)
        self.assertTrue(calibration.durations and len(calibration.durations) == len(calibration.floors))
        self.assertTrue(all(length < 3.0 for length in calibration.durations))
        restored = ts.VoiceCalibration.from_json(json.loads(json.dumps(calibration.to_json())))
        self.assertEqual(restored.durations, calibration.durations)

        same = ts.score_take(encoder, calibration, reference[: ts.SAMPLE_RATE], similarity_margin=1.0)
        self.assertTrue(same.passed and same.in_pitch_band)
        # An octave up is outside the band whatever the similarity.
        high = ts.score_take(encoder, calibration, tone(240.0, 1.0), similarity_margin=1.0)
        self.assertFalse(high.passed)
        self.assertIs(high.in_pitch_band, False)
        # Seven semitones down is the lower edge; a little further is out.
        edge = ts.score_take(encoder, calibration, tone(120.0 * 2 ** (-6.5 / 12), 1.0), similarity_margin=1.0)
        self.assertTrue(edge.in_pitch_band)
        low = ts.score_take(encoder, calibration, tone(120.0 * 2 ** (-8.5 / 12), 1.0), similarity_margin=1.0)
        self.assertIs(low.in_pitch_band, False)
        # A similarity far below what the reference's own excerpts reach fails.
        strict = ts.score_take(encoder, calibration, reference[: ts.SAMPLE_RATE], similarity_margin=-1.0)
        self.assertFalse(strict.passed)
        # Too short to measure: never passes, never crashes.
        tiny = ts.score_take(encoder, calibration, reference[:200])
        self.assertFalse(tiny.passed)
        self.assertIsNone(tiny.similarity)

    def test_ranking_prefers_the_pitch_band_then_similarity(self) -> None:
        outside = ts.TakeScore(1.0, 0.99, 0.9, 240.0, False, False)
        inside_low = ts.TakeScore(1.0, 0.91, 0.9, 120.0, True, False)
        inside_high = ts.TakeScore(1.0, 0.95, 0.9, 120.0, True, False)
        unmeasured = ts.TakeScore(0.3, 0.93, 0.9, None, None, False)
        ranked = sorted([outside, inside_low, inside_high, unmeasured], key=ts.rank_key, reverse=True)
        self.assertEqual(ranked, [inside_high, unmeasured, inside_low, outside])

    def test_defaults_are_the_replayed_ones(self) -> None:
        self.assertEqual((ts.DEFAULT_SIMILARITY_MARGIN, ts.DEFAULT_SEMITONES_DOWN, ts.DEFAULT_SEMITONES_UP),
                         (0.03, 7.0, 4.5))


if __name__ == "__main__":
    unittest.main()
