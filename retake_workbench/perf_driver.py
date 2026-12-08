"""Throughput / latency driver for the two live training processes.

Each process is fed 30 short recordings per second for DURATION seconds
(default 360 s = 6 minutes), split into one 15-recording round per second per
process.  A dedicated drainer thread polls results continuously and records
the true ack wait (dispatch -> result) for every round; the worst wait must
stay below 1 second.

Usage:
    python -m retake_workbench.perf_driver [duration_s] [rate_per_sec]
Env:
    WORKBENCH_DURATION_S, WORKBENCH_RATE
"""

from __future__ import annotations

import os
import sys
import threading
import time

from . import audio
from .corpus import Recording, WORDS
from .trainer import TrainProcess


def _make_rec(seq: int) -> Recording:
    speaker = f"s{(seq % 6) + 1:02d}"
    word = WORDS[seq % len(WORDS)]
    take = 1 + seq // 100  # fresh content for every record; no dedup collisions
    pcm = audio.synth_pcm(word=word, speaker=speaker, take=take,
                          duration_s=0.15)
    return Recording(
        rec_id=f"p{seq:07d}",
        collection_id=f"{speaker}/{word}/{seq}",
        speaker=speaker,
        word=word,
        take_no=take,
        wav=audio.pcm_to_wav(pcm),
        sha=audio.content_hash(pcm),
        kind="base",
    )


class _Tracker:
    def __init__(self) -> None:
        self.dispatched: dict[tuple[int, int], float] = {}
        self.waits: dict[tuple[int, int], float] = {}
        self.round_seconds: dict[tuple[int, int], float] = {}
        self.lock = threading.Lock()


def _feeder(proc: TrainProcess, pid: int, duration: int, batch: int,
            seq_start: int, tracker: _Tracker, stop: threading.Event) -> None:
    seq = seq_start
    start = time.perf_counter()
    next_tick = start
    for round_no in range(1, duration + 1):
        records = [_make_rec(seq + i) for i in range(batch)]
        seq += batch
        now = time.perf_counter()
        with tracker.lock:
            tracker.dispatched[(pid, round_no)] = now
        proc.send(records)
        next_tick += 1.0
        drift = next_tick - time.perf_counter()
        if drift > 0:
            stop.wait(drift)
        if stop.is_set():
            return


def _drainer(procs: list[TrainProcess], tracker: _Tracker,
             expected_rounds: int, stop: threading.Event) -> None:
    received = 0
    while received < expected_rounds and not stop.is_set():
        for proc in procs:
            result = proc.poll(timeout=0.02)
            if result is None:
                continue
            key = (result.process_id, result.round_no)
            with tracker.lock:
                sent_at = tracker.dispatched.get(key)
                if sent_at is not None:
                    tracker.waits[key] = time.perf_counter() - sent_at
                tracker.round_seconds[key] = result.round_seconds
            received += 1


def run(duration_s: int, rate: int = 30) -> dict:
    half = rate // 2  # split evenly across the two processes
    procs = [TrainProcess(0, list(WORDS)), TrainProcess(1, list(WORDS))]
    tracker = _Tracker()
    stop = threading.Event()
    total = duration_s * rate
    start = time.perf_counter()
    try:
        feeders = [
            threading.Thread(target=_feeder,
                             args=(procs[0], 0, duration_s, half, 0,
                                   tracker, stop), daemon=True),
            threading.Thread(target=_feeder,
                             args=(procs[1], 1, duration_s, half,
                                   duration_s * half, tracker, stop),
                             daemon=True),
        ]
        drainer = threading.Thread(
            target=_drainer,
            args=(procs, tracker, duration_s * 2, stop), daemon=True)
        for t in feeders:
            t.start()
        drainer.start()
        for t in feeders:
            t.join()
        drainer.join(timeout=30)
        stop.set()
        elapsed = time.perf_counter() - start
    finally:
        for proc in procs:
            proc.stop()

    return _summarize(tracker, total, elapsed)


def _summarize(tracker: _Tracker, total_sent: int, elapsed: float) -> dict:
    with tracker.lock:
        waits = dict(tracker.waits)
        rsecs = dict(tracker.round_seconds)
    per_proc: dict[str, dict] = {}
    for pid in (0, 1):
        w = [v for (p, _), v in waits.items() if p == pid]
        r = [v for (p, _), v in rsecs.items() if p == pid]
        per_proc[f"process_{pid}"] = {
            "rounds": len(w),
            "max_ack_wait_s": max(w),
            "mean_ack_wait_s": sum(w) / len(w),
            "max_round_s": max(r),
            "mean_round_s": sum(r) / len(r),
        }
    all_waits = list(waits.values())
    all_rounds = list(rsecs.values())
    return {
        "duration_s": elapsed,
        "total_recordings": total_sent,
        "effective_rate_per_s": total_sent / elapsed,
        "target_rate_per_s": 30,
        "rounds_total": len(all_waits),
        "max_ack_wait_s": max(all_waits),
        "mean_ack_wait_s": sum(all_waits) / len(all_waits),
        "max_round_s": max(all_rounds),
        "per_process": per_proc,
        "meets_wait_budget": max(all_waits) < 1.0,
    }


def main() -> int:
    duration = int(sys.argv[1] if len(sys.argv) > 1
                   else os.environ.get("WORKBENCH_DURATION_S", 360))
    rate = int(sys.argv[2] if len(sys.argv) > 2
               else os.environ.get("WORKBENCH_RATE", 30))
    stats = run(duration, rate)
    import json
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0 if stats["meets_wait_budget"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
