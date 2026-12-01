"""Take selection for short clone requests: does a finished take sound like the reference?

A very short phrase often comes out in a voice that is not the clone, whatever
the seed or sampling settings.  The supervisor can therefore finish a whole
short take, check it here, and try again with another seed when it fails.

Two measures, both relative to the voice's own reference so they hold for any
clone:

* speaker similarity: the model's own speaker encoder (ECAPA-TDNN, the
  ``speaker_encoder.*`` weights of the checkpoint), take against reference;
* median pitch against the reference's median pitch.

Everything is numpy and the standard library: the runtime image has no torch,
scipy or safetensors package.  The front end and the network mirror the
engine's ``speaker_encoder.cpp``.
"""
from __future__ import annotations

import io
import json
import math
import os
import struct
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# The matrices here are small.  Left alone, OpenBLAS starts one thread per core
# and the hand-offs cost far more than the arithmetic: on a 16-core host one
# short embedding took 76 ms with 16 threads and 8 ms with two.  The limit is
# read once when numpy loads, so it is removed again afterwards and the engine
# child process does not inherit it.
_blas_threads_before = os.environ.get("OPENBLAS_NUM_THREADS")
os.environ.setdefault("OPENBLAS_NUM_THREADS", os.environ.get("AUDIO_CPP_SCORER_THREADS", "2"))

import numpy as np  # noqa: E402

if _blas_threads_before is None:
    os.environ.pop("OPENBLAS_NUM_THREADS", None)

SAMPLE_RATE = 24000
N_FFT = 1024
HOP = 256
N_MELS = 128
MEL_F_MAX = 12000.0
LOG_FLOOR = 1e-5
SPEAKER_ENCODER_PREFIX = "speaker_encoder."


# --- checkpoint reader -------------------------------------------------------

def read_safetensors(path: str | Path, prefix: str = "") -> dict[str, np.ndarray]:
    """Read the tensors whose name starts with ``prefix`` as float32 arrays.

    The safetensors layout is an 8-byte little-endian header length, a JSON
    header (name -> dtype, shape, byte range), then the raw tensor bytes.
    """
    tensors: dict[str, np.ndarray] = {}
    with open(path, "rb") as handle:
        (header_size,) = struct.unpack("<Q", handle.read(8))
        if not 0 < header_size < 256 * 1024 * 1024:
            raise ValueError("not a safetensors file")
        header = json.loads(handle.read(header_size))
        base = 8 + header_size
        for name, meta in header.items():
            if name == "__metadata__" or not name.startswith(prefix):
                continue
            start, end = meta["data_offsets"]
            handle.seek(base + start)
            raw = handle.read(end - start)
            dtype = meta["dtype"]
            if dtype == "F32":
                values = np.frombuffer(raw, dtype="<f4").astype(np.float32)
            elif dtype == "F16":
                values = np.frombuffer(raw, dtype="<f2").astype(np.float32)
            elif dtype == "BF16":
                # bfloat16 is the upper half of a float32.
                values = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
            elif dtype == "F64":
                values = np.frombuffer(raw, dtype="<f8").astype(np.float32)
            else:
                raise ValueError(f"unsupported tensor type {dtype} for {name}")
            tensors[name[len(prefix):]] = values.reshape(meta["shape"])
    return tensors


# --- front end ---------------------------------------------------------------

def _hz_to_mel(frequency: np.ndarray) -> np.ndarray:
    frequency = np.asarray(frequency, dtype=np.float64)
    linear = frequency / (200.0 / 3.0)
    log_region = 15.0 + np.log(np.maximum(frequency, 1e-10) / 1000.0) / (math.log(6.4) / 27.0)
    return np.where(frequency >= 1000.0, log_region, linear)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    mel = np.asarray(mel, dtype=np.float64)
    linear = mel * (200.0 / 3.0)
    log_region = 1000.0 * np.exp((math.log(6.4) / 27.0) * (mel - 15.0))
    return np.where(mel >= 15.0, log_region, linear)


def mel_filterbank() -> np.ndarray:
    """Slaney-scale, slaney-normalised triangular filters, shape (bins, mels)."""
    bins = N_FFT // 2 + 1
    frequencies = np.linspace(0.0, SAMPLE_RATE / 2, bins)
    points = _mel_to_hz(np.linspace(_hz_to_mel(0.0), _hz_to_mel(MEL_F_MAX), N_MELS + 2))
    widths = points[1:] - points[:-1]
    slopes = points[None, :] - frequencies[:, None]
    down = -slopes[:, :-2] / widths[:-1]
    up = slopes[:, 2:] / widths[1:]
    bank = np.maximum(0.0, np.minimum(down, up))
    bank *= (2.0 / (points[2:N_MELS + 2] - points[:N_MELS]))[None, :]
    return bank.astype(np.float32)


_WINDOW = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)
_FILTERBANK = mel_filterbank()
MIN_SAMPLES = N_FFT  # shorter clips cannot be padded and framed
MAX_REFERENCE_SECONDS = 120


def log_mel(samples: np.ndarray) -> np.ndarray:
    """Log-mel spectrogram, shape (mels, frames), of 24 kHz mono float samples."""
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    pad = (N_FFT - HOP) // 2
    if len(samples) <= pad:
        raise ValueError("clip too short to score")
    padded = np.pad(samples, pad, mode="reflect")
    count = 1 + (len(padded) - N_FFT) // HOP
    frames = np.lib.stride_tricks.as_strided(
        padded, shape=(count, N_FFT), strides=(padded.strides[0] * HOP, padded.strides[0]), writeable=False,
    )
    magnitude = np.abs(np.fft.rfft(frames * _WINDOW, axis=1)).astype(np.float32)
    return np.log(np.maximum(magnitude @ _FILTERBANK, LOG_FLOOR)).T


# --- speaker encoder ---------------------------------------------------------

class SpeakerEncoder:
    """The checkpoint's ECAPA-TDNN speaker encoder, forward pass only."""

    def __init__(self, weights: dict[str, np.ndarray]) -> None:
        if "fc.weight" not in weights or "blocks.0.conv.weight" not in weights:
            raise ValueError("speaker encoder weights are missing from the checkpoint")
        self._weights = weights
        self._matrices: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
        self.dims = int(weights["fc.weight"].shape[0])
        self._chunk = int(weights["blocks.1.res2net_block.blocks.0.conv.weight"].shape[0])

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> "SpeakerEncoder":
        return cls(read_safetensors(path, SPEAKER_ENCODER_PREFIX))

    def _conv(self, x: np.ndarray, name: str, dilation: int = 1) -> np.ndarray:
        """1-D convolution with reflect padding; x is (channels, frames)."""
        cached = self._matrices.get(name)
        if cached is None:
            weight = self._weights[name + ".weight"]
            kernel = int(weight.shape[2])
            # Columns are stacked tap by tap, so the matrix is laid out the same way.
            matrix = np.ascontiguousarray(weight.transpose(0, 2, 1).reshape(weight.shape[0], -1))
            cached = (matrix, self._weights[name + ".bias"][:, None], kernel)
            self._matrices[name] = cached
        matrix, bias, kernel = cached
        if kernel == 1:
            return matrix @ x + bias
        pad = dilation * (kernel - 1) // 2
        if x.shape[1] <= pad:
            raise ValueError("clip too short to score")
        padded = np.pad(x, ((0, 0), (pad, pad)), mode="reflect")
        frames = x.shape[1]
        columns = np.concatenate([padded[:, tap * dilation: tap * dilation + frames] for tap in range(kernel)], axis=0)
        return matrix @ columns + bias

    def _tdnn(self, x: np.ndarray, name: str, dilation: int = 1) -> np.ndarray:
        return np.maximum(self._conv(x, name + ".conv", dilation), 0.0)

    def _block(self, x: np.ndarray, index: int) -> np.ndarray:
        prefix = f"blocks.{index}."
        y = self._tdnn(x, prefix + "tdnn1")
        outputs: list[np.ndarray] = []
        previous: np.ndarray | None = None
        for position, start in enumerate(range(0, y.shape[0], self._chunk)):
            chunk = y[start:start + self._chunk]
            if position == 0:
                out = chunk
            elif position == 1:
                out = self._tdnn(chunk, prefix + f"res2net_block.blocks.{position - 1}", index + 1)
            else:
                out = self._tdnn(chunk + previous, prefix + f"res2net_block.blocks.{position - 1}", index + 1)
            previous = out
            outputs.append(out)
        y = self._tdnn(np.concatenate(outputs, axis=0), prefix + "tdnn2")
        squeeze = y.mean(axis=1, keepdims=True)
        squeeze = self._conv(np.maximum(self._conv(squeeze, prefix + "se_block.conv1"), 0.0), prefix + "se_block.conv2")
        return y * (1.0 / (1.0 + np.exp(-squeeze))) + x

    def embed(self, samples: np.ndarray) -> np.ndarray:
        """Unit-length speaker embedding of 24 kHz mono float samples."""
        features = log_mel(samples).astype(np.float32)
        hidden0 = self._tdnn(features, "blocks.0")
        hidden1 = self._block(hidden0, 1)
        hidden2 = self._block(hidden1, 2)
        hidden3 = self._block(hidden2, 3)
        hidden = self._tdnn(np.concatenate([hidden1, hidden2, hidden3], axis=0), "mfa")
        mean = hidden.mean(axis=1, keepdims=True)
        std = np.sqrt(((hidden - mean) ** 2).mean(axis=1, keepdims=True) + 1e-12)
        frames = hidden.shape[1]
        attention = np.concatenate([hidden, np.repeat(mean, frames, axis=1), np.repeat(std, frames, axis=1)], axis=0)
        attention = self._conv(np.tanh(self._tdnn(attention, "asp.tdnn")), "asp.conv")
        attention = np.exp(attention - attention.max(axis=1, keepdims=True))
        attention /= attention.sum(axis=1, keepdims=True)
        centre = (hidden * attention).sum(axis=1, keepdims=True)
        spread = np.sqrt((((hidden - centre) ** 2) * attention).sum(axis=1, keepdims=True) + 1e-12)
        embedding = self._conv(np.concatenate([centre, spread], axis=0), "fc")[:, 0]
        return (embedding / np.linalg.norm(embedding)).astype(np.float32)


# --- pitch -------------------------------------------------------------------

def _frame_pitch(frame: np.ndarray, *, gate: float = 300.0 / 32768.0, low: float = 70.0,
                 high: float = 400.0, threshold: float = 0.45) -> float | None:
    frame = frame - frame.mean()
    if math.sqrt(float(np.mean(frame ** 2))) < gate:
        return None
    first, last = int(SAMPLE_RATE / high), int(SAMPLE_RATE / low)
    correlation = np.correlate(frame, frame, "full")[len(frame) - 1:]
    if correlation[0] <= 0 or last >= len(correlation):
        return None
    segment = correlation[first:last] / correlation[0]
    lag = int(np.argmax(segment)) + first
    return SAMPLE_RATE / lag if segment[lag - first] > threshold else None


def median_pitch(samples: np.ndarray, *, octave_guard: float = 0.6) -> float | None:
    """Median pitch in Hz over the voiced 40 ms frames, or None when nothing is voiced.

    Frames more than ``octave_guard`` octaves from the clip's median are dropped
    first: a raw autocorrelation peak sometimes lands an octave away.
    """
    samples = np.asarray(samples, dtype=np.float64).reshape(-1)
    size = int(SAMPLE_RATE * 0.04)
    pitches = [pitch for start in range(0, len(samples) - size + 1, size)
               if (pitch := _frame_pitch(samples[start:start + size])) is not None]
    if not pitches:
        return None
    centre = float(np.median(pitches))
    kept = [value for value in pitches if abs(math.log2(value / centre)) <= octave_guard]
    return float(np.median(kept or pitches))


# --- calibration and scoring -------------------------------------------------

DEFAULT_DURATIONS = (0.4, 0.6, 1.0, 1.5, 2.0)
# Defaults fixed from a replay of 96 saved short takes (six phrases, sixteen
# seeds) against takes a listener had approved: the pitch band is what
# separates good takes from bad ones; the similarity margin only catches a take
# that is far from the voice.  Both are relative to the voice's own reference.
DEFAULT_PERCENTILE = 10.0
DEFAULT_SIMILARITY_MARGIN = 0.03
DEFAULT_SEMITONES_DOWN = 7.0
DEFAULT_SEMITONES_UP = 4.5


@dataclass(frozen=True)
class VoiceCalibration:
    """What one voice's own reference says a matching take should look like."""

    embedding: np.ndarray
    pitch_hz: float | None
    durations: tuple[float, ...]
    floors: tuple[float, ...]  # similarity that real excerpts of that length reach

    def floor(self, seconds: float) -> float:
        return float(np.interp(seconds, self.durations, self.floors))

    def to_json(self) -> dict[str, Any]:
        return {"embedding": [float(value) for value in self.embedding], "pitch_hz": self.pitch_hz,
                "durations": list(self.durations), "floors": list(self.floors)}

    @classmethod
    def from_json(cls, document: dict[str, Any]) -> "VoiceCalibration":
        return cls(np.asarray(document["embedding"], dtype=np.float32), document.get("pitch_hz"),
                   tuple(float(value) for value in document["durations"]),
                   tuple(float(value) for value in document["floors"]))


def calibrate(encoder: SpeakerEncoder, reference: np.ndarray, *, percentile: float = DEFAULT_PERCENTILE,
              durations: tuple[float, ...] = DEFAULT_DURATIONS, excerpts: int = 16) -> VoiceCalibration:
    """Measure the reference against itself.

    For each length, evenly spaced excerpts of the real reference are scored
    against the whole reference; the given low percentile is the similarity a
    genuine clip of that length can be expected to reach.
    """
    reference = np.asarray(reference, dtype=np.float32).reshape(-1)
    embedding = encoder.embed(reference)
    kept_durations: list[float] = []
    floors: list[float] = []
    for seconds in durations:
        size = int(seconds * SAMPLE_RATE)
        if size >= len(reference) or size < MIN_SAMPLES:
            continue
        starts = np.linspace(0, len(reference) - size, excerpts).astype(int)
        scores = []
        for start in starts:
            clip = reference[start:start + size]
            if float(np.sqrt(np.mean(clip ** 2))) < 0.005:  # a pause says nothing about the voice
                continue
            scores.append(float(encoder.embed(clip) @ embedding))
        if scores:
            kept_durations.append(float(seconds))
            floors.append(float(np.percentile(scores, percentile)))
    if not floors:  # reference shorter than every excerpt length
        kept_durations, floors = [float(durations[0])], [0.0]
    return VoiceCalibration(embedding, median_pitch(reference), tuple(kept_durations), tuple(floors))


@dataclass(frozen=True)
class TakeScore:
    seconds: float
    similarity: float | None
    floor: float | None
    pitch_hz: float | None
    in_pitch_band: bool | None  # None when the clip is too short to give a pitch
    passed: bool

    def to_json(self) -> dict[str, Any]:
        return {"seconds": round(self.seconds, 3),
                "similarity": None if self.similarity is None else round(self.similarity, 4),
                "floor": None if self.floor is None else round(self.floor, 4),
                "pitchHz": None if self.pitch_hz is None else round(self.pitch_hz, 1),
                "inPitchBand": self.in_pitch_band, "passed": self.passed}


def score_take(encoder: SpeakerEncoder, calibration: VoiceCalibration, samples: np.ndarray, *,
               similarity_margin: float = DEFAULT_SIMILARITY_MARGIN,
               semitones_down: float = DEFAULT_SEMITONES_DOWN,
               semitones_up: float = DEFAULT_SEMITONES_UP) -> TakeScore:
    """Score one finished take against the voice's calibration."""
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    seconds = len(samples) / SAMPLE_RATE
    if len(samples) < MIN_SAMPLES:
        return TakeScore(seconds, None, None, None, None, False)
    similarity = float(encoder.embed(samples) @ calibration.embedding)
    floor = calibration.floor(seconds) - similarity_margin
    pitch = median_pitch(samples)
    in_band: bool | None = None
    if pitch is not None and calibration.pitch_hz:
        offset = 12.0 * math.log2(pitch / calibration.pitch_hz)
        in_band = -semitones_down <= offset <= semitones_up
    return TakeScore(seconds, similarity, floor, pitch, in_band, similarity >= floor and in_band is not False)


def rank_key(score: TakeScore) -> tuple[int, float]:
    """Higher is better: takes inside the pitch band first, then by similarity."""
    return (0 if score.in_pitch_band is False else 1, score.similarity if score.similarity is not None else -1.0)


def wav_to_float_24k(data: bytes) -> np.ndarray:
    """Decode an integer-PCM WAV to mono float samples at 24 kHz (linear resampling, as the engine does)."""
    with wave.open(io.BytesIO(data), "rb") as reader:
        channels, width, rate = reader.getnchannels(), reader.getsampwidth(), reader.getframerate()
        frames = reader.getnframes()
        # A header claiming a tiny sample rate would make the resampled clip
        # thousands of times longer than the file.
        if not 8000 <= rate <= 192000 or channels < 1 or frames / rate > MAX_REFERENCE_SECONDS:
            raise ValueError("reference WAV is outside the supported sample rate or length")
        raw = reader.readframes(frames)
    if width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        triples = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = triples[:, 0] | (triples[:, 1] << 8) | (triples[:, 2] << 16)
        samples = np.where(values >= 1 << 23, values - (1 << 24), values).astype(np.float32) / float(1 << 23)
    elif width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / float(1 << 31)
    else:
        raise ValueError("unsupported WAV sample width")
    if channels > 1:
        samples = samples[: len(samples) - len(samples) % channels].reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE and len(samples):
        target = max(1, int(round(len(samples) * SAMPLE_RATE / rate)))
        samples = np.interp(np.arange(target) * (rate / SAMPLE_RATE), np.arange(len(samples)), samples)
    return np.asarray(samples, dtype=np.float32)


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype="<i2").astype(np.float32) / 32768.0
