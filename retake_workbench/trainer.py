"""Deterministic multiclass softmax trainer and live training processes.

The offline comparison path (``train_and_score``) is fully deterministic:
the hold-out split is a stable hash of the accepted record's identity and the
training pass walks records sorted by identity.  Two inboxes that de-duplicate
to the same accepted set therefore produce byte-identical holdout scores.

The live path runs inside a subprocess (``train_worker``), performs one online
SGD pass per dispatched batch, and reports exactly which recordings changed
the weights so the waveform panel can reconcile participation.
"""

from __future__ import annotations

import hashlib
import math
import multiprocessing as mp
import time
from dataclasses import dataclass

from . import audio
from .corpus import Recording

HOLDOUT_FRACTION = 0.2
EPOCHS = 8
LR = 0.2


def stable_holdout(rec: Recording) -> bool:
    digest = hashlib.sha256(
        f"holdout|{rec.collection_id}|{rec.sha}".encode()
    ).digest()
    value = int.from_bytes(digest[:8], "big") / 0xFFFFFFFFFFFFFFFF
    return value < HOLDOUT_FRACTION


@dataclass
class Sample:
    key: tuple[str, str]
    collection_id: str
    rec_id: str
    x: list[float]
    label: str
    label_idx: int = -1


def build_samples(records: list[Recording], labels: list[str]) -> list[Sample]:
    label_index = {w: i for i, w in enumerate(labels)}
    samples = []
    for rec in records:
        samples.append(Sample(
            key=(rec.collection_id, rec.sha),
            collection_id=rec.collection_id,
            rec_id=rec.rec_id,
            x=audio.features(rec.pcm),
            label=rec.word,
            label_idx=label_index[rec.word],
        ))
    # Deterministic order regardless of arrival timing.
    samples.sort(key=lambda s: s.key)
    return samples


class Softmax:
    def __init__(self, n_features: int, n_classes: int, seed: int = 1729) -> None:
        # Deterministic weight init via a simple LCG so no RNG global state.
        state = seed
        self.w = [[0.0] * n_features for _ in range(n_classes)]
        self.b = [0.0] * n_classes
        for c in range(n_classes):
            for j in range(n_features):
                state = (1103515245 * state + 12345) & 0x7FFFFFFF
                self.w[c][j] = (state / 0x7FFFFFFF - 0.5) * 0.01

    def logits(self, x: list[float]) -> list[float]:
        return [self.b[c] + sum(wj * xj for wj, xj in zip(self.w[c], x))
                for c in range(len(self.b))]

    def probs(self, x: list[float]) -> list[float]:
        z = self.logits(x)
        m = max(z)
        exp = [math.exp(v - m) for v in z]
        total = sum(exp)
        return [v / total for v in exp]

    def step(self, x: list[float], y: int, lr: float) -> None:
        p = self.probs(x)
        for c in range(len(self.b)):
            err = p[c] - (1.0 if c == y else 0.0)
            self.b[c] -= lr * err
            row = self.w[c]
            for j in range(len(x)):
                row[j] -= lr * err * x[j]

    def nll(self, samples: list[Sample]) -> float:
        total = 0.0
        for s in samples:
            p = self.probs(s.x)
            total -= math.log(max(1e-12, p[s.label_idx]))  # type: ignore[attr-defined]
        return total / len(samples)


def train_and_score(records: list[Recording], labels: list[str]) -> dict:
    """Full deterministic pass; returns holdout NLL and sample accounting."""
    samples = build_samples(records, labels)
    rec_by_key = {(r.collection_id, r.sha): r for r in records}
    train, holdout = [], []
    for s in samples:
        (holdout if stable_holdout(rec_by_key[s.key]) else train).append(s)
    model = Softmax(audio.N_BANDS, len(labels))
    for _ in range(EPOCHS):
        for s in train:
            model.step(s.x, s.label_idx, LR)
    score = model.nll(holdout)
    return {
        "holdout_score": score,
        "holdout_size": len(holdout),
        "train_size": len(train),
        "accepted_count": len(samples),
    }


# ---------------------------------------------------------------- live process

@dataclass
class BatchResult:
    process_id: int
    round_no: int
    applied_rec_ids: list[str]
    skipped_duplicates: list[str]
    applied_count: int
    holdout_score: float
    round_seconds: float


def train_worker(process_id: int, in_q: mp.Queue, out_q: mp.Queue,
                 labels: list[str]) -> None:
    """Long-lived training process: one online update pass per batch."""
    model = Softmax(audio.N_BANDS, len(labels))
    label_index = {w: i for i, w in enumerate(labels)}
    seen: set[tuple[str, str]] = set()
    round_no = 0
    while True:
        batch = in_q.get()
        if batch is None:
            out_q.put(("stopped", process_id))
            return
        started = time.perf_counter()
        round_no += 1
        applied, skipped, holdout = [], [], []
        # Stable order keeps the two processes reproducible.
        batch.sort(key=lambda r: (r.collection_id, r.sha, r.rec_id))
        for rec in batch:
            key = (rec.collection_id, rec.sha)
            if key in seen:
                skipped.append(rec.rec_id)
                continue
            seen.add(key)
            x = audio.features(rec.pcm)
            y = label_index[rec.word]
            # Every unique accepted recording participates in the update;
            # holdout membership additionally contributes a held score.
            model.step(x, y, LR)
            applied.append(rec.rec_id)
            if stable_holdout(rec):
                holdout.append((x, y))
        if holdout:
            score = sum(
                -math.log(max(1e-12, model.probs(x)[y])) for x, y in holdout
            ) / len(holdout)
        else:
            score = None
        out_q.put(("round", BatchResult(
            process_id=process_id,
            round_no=round_no,
            applied_rec_ids=applied,
            skipped_duplicates=skipped,
            applied_count=len(applied),
            holdout_score=score,
            round_seconds=time.perf_counter() - started,
        )))


class TrainProcess:
    """Handle to one background training process."""

    def __init__(self, process_id: int, labels: list[str]) -> None:
        self.process_id = process_id
        ctx = mp.get_context("fork")
        self._in: mp.Queue = ctx.Queue()
        self._out: mp.Queue = ctx.Queue()
        self.proc = ctx.Process(
            target=train_worker,
            args=(process_id, self._in, self._out, labels),
            daemon=True,
        )
        self.proc.start()
        self.total_applied = 0
        self.total_skipped = 0
        self.last_score: float | None = None

    def send(self, batch: list[Recording]) -> None:
        self._in.put(batch)

    def poll(self, timeout: float = 0.0) -> BatchResult | None:
        if timeout <= 0 and self._out.empty():
            return None
        try:
            kind, payload = self._out.get(timeout=timeout if timeout > 0 else 0.01)
        except Exception:
            return None
        if kind != "round":
            return None
        result: BatchResult = payload
        self.total_applied += result.applied_count
        self.total_skipped += len(result.skipped_duplicates)
        self.last_score = result.holdout_score
        return result

    def stop(self) -> None:
        self._in.put(None)
        self.proc.join(timeout=5)
        if self.proc.is_alive():
            self.proc.terminate()
