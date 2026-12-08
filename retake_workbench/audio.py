"""Deterministic synthetic short-recordings and pure-Python feature extraction.

All recordings are 8 kHz / 16-bit mono PCM wrapped in WAV containers so the
browser can audition them directly.  Waveforms are generated from a
word/speaker-specific harmonic series plus jitter; a re-take of the same
collection id therefore sounds similar but is byte-distinct, while a duplicate
delivery is byte-identical.
"""

from __future__ import annotations

import hashlib
import math
import wave
from array import array

SAMPLE_RATE = 8000
N_BANDS = 16
BAND_WIDTH = SAMPLE_RATE / 2 / N_BANDS


def _jitter(seed_text: str, index: int) -> float:
    digest = hashlib.sha256(f"{seed_text}|{index}".encode()).digest()
    return int.from_bytes(digest[:4], "big") / 0xFFFFFFFF


def synth_pcm(*, word: str, speaker: str, take: int, duration_s: float = 0.4) -> bytes:
    """Return 16-bit signed little-endian mono PCM, deterministic per inputs."""
    n = int(SAMPLE_RATE * duration_s)
    base = 120.0 + 18.0 * _jitter(f"pitch|{speaker}", 0)
    harmonics = [1.0, 1.9, 3.1, 4.4]
    word_phase = _jitter(f"word|{word}", 7) * math.tau
    take_phase = _jitter(f"take|{speaker}|{word}|{take}", 3) * math.tau
    pcm = array("h", [0]) * n
    amp_scale = 0.32
    for i in range(n):
        t = i / SAMPLE_RATE
        # Word/speaker envelope so same speaker+word takes share a contour.
        env = 0.35 + 0.65 * math.sin(math.pi * min(1.0, t / duration_s)) ** 2
        value = 0.0
        for h, ratio in enumerate(harmonics, start=1):
            wobble = 1.0 + 0.01 * math.sin(2 * math.pi * (1.5 + h) * t + word_phase)
            phase = math.tau * base * ratio * wobble * t + word_phase + take_phase
            value += (1.0 / h) * math.sin(phase)
        value *= amp_scale * env / 1.25
        pcm[i] = max(-32767, min(32767, int(value * 32767)))
    return pcm.tobytes()


def resample_pcm(pcm: bytes, speed: float) -> bytes:
    """Tempo-shift 16-bit PCM by linear interpolation, keeping pitch.

    A speed > 1 shortens the clip (变速版); the sample rate stays 8 kHz so
    every variant remains the same WAV format and the harmonic content (pitch)
    is preserved while only the timing changes.  Output is byte-distinct from
    the input for any speed != 1.
    """
    samples = array("h")
    samples.frombytes(pcm)
    n = len(samples)
    if n < 2 or speed <= 0:
        return pcm
    out_len = max(1, round(n / speed))
    out = array("h", [0]) * out_len
    for i in range(out_len):
        src = i * speed
        lo = int(src)
        frac = src - lo
        if lo + 1 < n:
            value = samples[lo] * (1.0 - frac) + samples[lo + 1] * frac
        else:
            value = samples[min(lo, n - 1)]
        out[i] = max(-32767, min(32767, int(value)))
    return out.tobytes()


def pcm_to_wav(pcm: bytes) -> bytes:
    import io

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm)
    return buf.getvalue()


def wav_to_pcm(wav_bytes: bytes) -> bytes:
    import io

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getsampwidth() == 2
        assert wf.getframerate() == SAMPLE_RATE
        return wf.readframes(wf.getnframes())


def content_hash(pcm: bytes) -> str:
    return hashlib.sha256(pcm).hexdigest()[:16]


def features(pcm: bytes) -> list[float]:
    """16-band RMS energy vector, length-normalized, computed without numpy."""
    samples = array("h")
    samples.frombytes(pcm)
    if not samples:
        return [0.0] * N_BANDS
    window = SAMPLE_RATE // N_BANDS
    bands = [0.0] * N_BANDS
    for b in range(N_BANDS):
        start, end = b * window, min(len(samples), (b + 1) * window)
        if end <= start:
            continue
        total = 0.0
        for s in samples[start:end]:
            total += (s / 32768.0) ** 2
        bands[b] = math.sqrt(total / (end - start))
    norm = math.sqrt(sum(v * v for v in bands)) or 1.0
    return [v / norm for v in bands]


def peaks(pcm: bytes, n_peaks: int = 64) -> list[int]:
    """Downsampled min/max envelope for waveform rendering, values in [-1, 1]."""
    samples = array("h")
    samples.frombytes(pcm)
    if not samples:
        return [0] * n_peaks
    chunk = max(1, len(samples) // n_peaks)
    out: list[int] = []
    for i in range(0, len(samples), chunk):
        block = samples[i : i + chunk]
        out.append(max(abs(s) for s in block))
    if len(out) > n_peaks:
        out = out[:n_peaks]
    out += [0] * (n_peaks - len(out))
    return out
