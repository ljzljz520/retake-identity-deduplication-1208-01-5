"""Workbench state: intake ledger, dual training processes, participation map.

The two training processes receive alternating batches.  Every batch result is
reconciled into a participation map keyed by rec_id so the waveform panel can
show, per recording, whether it actually updated a model.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from . import audio
from .corpus import Recording, example_records, late_resend_inbox, normal_inbox
from .ingestion import Intake
from .trainer import TrainProcess, train_and_score


@dataclass
class Participation:
    rec_id: str
    process_id: int | None = None
    round_no: int | None = None
    applied: bool = False          # actually changed model weights
    duplicate: bool = False        # rejected by intake or by the worker
    duplicate_of: str | None = None


@dataclass
class RoundStat:
    process_id: int
    round_no: int
    applied_count: int
    skipped: int
    holdout_score: float
    round_seconds: float
    ack_wait_seconds: float
    dispatched_at: float


class Workbench:
    def __init__(self, labels: list[str]) -> None:
        self.labels = labels
        self.lock = threading.RLock()
        self.intake = Intake()
        self.records: dict[str, Recording] = {}
        self.peaks: dict[str, list[int]] = {}
        self.participation: dict[str, Participation] = {}
        self.rounds: list[RoundStat] = []
        self.processes: dict[int, TrainProcess] = {}
        self._next_process = 0
        self._pending: dict[tuple[int, int], float] = {}
        self._next_round: dict[int, int] = {}
        self._poll_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._generation = 0
        self.scenario_loaded: str | None = None

    # ------------------------------------------------------------- lifecycle
    def start_processes(self) -> None:
        with self.lock:
            if self.processes:
                return
            self._spawn_processes_locked()

    def _spawn_processes_locked(self) -> None:
        for pid in (0, 1):
            self.processes[pid] = TrainProcess(pid, self.labels)
            self._next_round[pid] = 1
        self._stop = threading.Event()
        generation = self._generation
        self._poll_thread = threading.Thread(
            target=self._poll_loop, args=(generation,),
            daemon=True, name="workbench-poll"
        )
        self._poll_thread.start()

    def shutdown(self) -> None:
        with self.lock:
            procs = self._teardown_processes_locked()
        for p in procs:
            p.stop()

    def _teardown_processes_locked(self) -> list[TrainProcess]:
        """Detach workers and stop the poller; stop the OS processes later."""
        procs = list(self.processes.values())
        self.processes.clear()
        self._generation += 1  # any in-flight stale results become invalid
        self._stop.set()
        thread = self._poll_thread
        self._poll_thread = None
        if thread is not None and thread.is_alive() and \
                thread is not threading.current_thread():
            thread.join(timeout=5)
        return procs

    def _reset_processes_locked(self) -> list[TrainProcess]:
        old = self._teardown_processes_locked()
        self._spawn_processes_locked()
        return old

    def _poll_loop(self, generation: int) -> None:
        while not self._stop.is_set():
            with self.lock:
                procs = list(self.processes.values())
                current = self._generation
            if generation != current:
                return  # a newer scenario replaced us; drop stale results
            for proc in procs:
                if self._stop.is_set():
                    return
                result = proc.poll(timeout=0.02)
                if result is not None:
                    self._reconcile(result, generation)
            if not procs:
                time.sleep(0.01)

    def _reconcile(self, result, generation: int) -> None:
        with self.lock:
            if generation != self._generation:
                return  # stale result from a previous scenario
            for rid in result.applied_rec_ids:
                part = self.participation.setdefault(rid, Participation(rid))
                if part.duplicate:
                    continue  # intake decision is authoritative
                part.applied = True
                part.process_id = result.process_id
                part.round_no = result.round_no
            for rid in result.skipped_duplicates:
                part = self.participation.setdefault(rid, Participation(rid))
                part.duplicate = True
            key = (result.process_id, result.round_no)
            dispatched_at = self._pending.pop(key, 0.0)
            ack_wait = time.perf_counter() - dispatched_at if dispatched_at else 0.0
            self.rounds.append(RoundStat(
                process_id=result.process_id,
                round_no=result.round_no,
                applied_count=result.applied_count,
                skipped=len(result.skipped_duplicates),
                holdout_score=result.holdout_score,
                round_seconds=result.round_seconds,
                ack_wait_seconds=ack_wait,
                dispatched_at=dispatched_at,
            ))

    # ---------------------------------------------------------------- intake
    def load_scenario(self, name: str) -> dict:
        with self.lock:
            inbox = normal_inbox() if name == "normal" else late_resend_inbox()
            # A new scenario starts from a clean training state: old processes
            # still remember prior recordings and would wrongly skip them.
            old_procs = self._reset_processes_locked()
            self.intake = Intake()
            self.records.clear()
            self.peaks.clear()
            self.participation.clear()
            self.rounds.clear()
            self._pending.clear()
            self._next_round = {0: 1, 1: 1}
            self._next_process = 0
            self.scenario_loaded = name
            for rec in inbox:
                result = self.intake.add(rec)
                self.records[rec.rec_id] = rec
                self.peaks[rec.rec_id] = audio.peaks(rec.pcm)
                self.participation[rec.rec_id] = Participation(
                    rec_id=rec.rec_id,
                    duplicate=not result.accepted,
                    duplicate_of=result.duplicate_of,
                )
            summary = self.scenario_summary()
        for p in old_procs:
            p.stop()  # outside the lock; these are already detached
        return summary

    def add_recording(self, rec: Recording) -> dict:
        with self.lock:
            result = self.intake.add(rec)
            self.records[rec.rec_id] = rec
            self.peaks[rec.rec_id] = audio.peaks(rec.pcm)
            self.participation[rec.rec_id] = Participation(
                rec_id=rec.rec_id,
                duplicate=not result.accepted,
                duplicate_of=result.duplicate_of,
            )
            return {
                "rec_id": rec.rec_id,
                "accepted": result.accepted,
                "reason": result.reason,
                "duplicate_of": result.duplicate_of,
            }

    # ------------------------------------------------------------- dispatch
    def dispatch_batch(self, rec_ids: list[str]) -> dict:
        """Send one batch to the next training process (round-robin)."""
        self.start_processes()
        with self.lock:
            missing = [r for r in rec_ids if r not in self.records]
            if missing:
                raise KeyError(f"unknown rec_ids: {missing}")
            batch = [self.records[r] for r in rec_ids]
            pid = self._next_process
            self._next_process = (self._next_process + 1) % 2
            proc = self.processes[pid]
            round_no = self._next_round[pid]
            self._next_round[pid] += 1
            dispatched_at = time.perf_counter()
            self._pending[(pid, round_no)] = dispatched_at
            proc.send(batch)
        return {
            "process_id": pid,
            "round_no": round_no,
            "size": len(batch),
            "rec_ids": rec_ids,
            "dispatched_at": dispatched_at,
        }

    def dispatch_accepted(self, batch_size: int = 30) -> list[dict]:
        """Convenience: send all currently accepted recordings in batches."""
        with self.lock:
            accepted = [r.rec_id for r in self.intake.accepted]
        receipts = []
        for i in range(0, len(accepted), batch_size):
            receipts.append(self.dispatch_batch(accepted[i : i + batch_size]))
        return receipts

    # ------------------------------------------------------------- views
    def scenario_summary(self) -> dict:
        with self.lock:
            retake_ids = [r.rec_id for r in self.records.values()
                          if r.kind == "retake"]
            return {
                "scenario": self.scenario_loaded,
                "delivered": len(self.records),
                "accepted": self.intake.accepted_count,
                "duplicates": self.intake.duplicate_count,
                "retake_rec_ids": retake_ids,
                "processes": list(self.processes.keys()),
            }

    def list_recordings(self) -> list[dict]:
        with self.lock:
            out = []
            for rec in self.records.values():
                part = self.participation[rec.rec_id]
                out.append({
                    **rec.to_dict(),
                    "peaks": self.peaks[rec.rec_id],
                    "duplicate": part.duplicate,
                    "duplicate_of": part.duplicate_of,
                    "applied": part.applied,
                    "process_id": part.process_id,
                    "round_no": part.round_no,
                })
            out.sort(key=lambda d: d["rec_id"])
            return out

    def waveform(self, rec_id: str) -> dict:
        with self.lock:
            rec = self.records[rec_id]
            part = self.participation[rec_id]
            return {
                **rec.to_dict(),
                "peaks": self.peaks[rec_id],
                "duplicate": part.duplicate,
                "duplicate_of": part.duplicate_of,
                "applied": part.applied,
                "process_id": part.process_id,
                "round_no": part.round_no,
            }

    def rounds_view(self) -> list[dict]:
        with self.lock:
            return [vars(r) for r in self.rounds]

    def compare_scenarios(self) -> dict:
        """Normal inbox vs. late resend: accepted sets and holdout scores."""
        normal = Intake()
        normal.ingest(normal_inbox())
        late = Intake()
        late.ingest(late_resend_inbox())
        score_a = train_and_score(normal.accepted, self.labels)
        score_b = train_and_score(late.accepted, self.labels)
        same_keys = normal.accepted_keys() == late.accepted_keys()
        return {
            "normal": {
                "delivered": len(normal_inbox()),
                "accepted": normal.accepted_count,
                "duplicates": normal.duplicate_count,
                **score_a,
            },
            "late_resend": {
                "delivered": len(late_resend_inbox()),
                "accepted": late.accepted_count,
                "duplicates": late.duplicate_count,
                **score_b,
            },
            "same_accepted_keys": same_keys,
            "score_delta": abs(
                score_a["holdout_score"] - score_b["holdout_score"]
            ),
        }

    def example_manifest(self) -> dict:
        records = example_records()
        return {
            "total": len(records),
            "base": sum(1 for r in records if r.kind == "base"),
            "retakes": sum(1 for r in records if r.kind == "retake"),
            "duplicates": sum(1 for r in records if r.kind == "duplicate"),
        }
