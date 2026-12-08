"""End-to-end latency driver for the blind-listening exam flow.

Simulates two classes of 25 students (50 total) submitting at the same time,
then each student playing back the original audio of the questions they
answered.  Every request goes through the real HTTP server so the measured
latency includes routing, the engine lock and WAV transfer, not just a method
call.  The 95th percentile of the correct-review latency must stay below
230 ms; repeat submissions are replayed to prove they never add a grade.

Usage:
    python -m retake_workbench.exam_perf
Env:
    EXAM_PERF_P95_BUDGET_MS (default 230)
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from .server import build_server

P95_BUDGET_MS = float(os.environ.get("EXAM_PERF_P95_BUDGET_MS", "230"))


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    frac = rank - lo
    if lo + 1 < len(ordered):
        return ordered[lo] * (1 - frac) + ordered[lo + 1] * frac
    return ordered[lo]


def _post_json(base: str, path: str, payload: dict) -> tuple[dict, float]:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        base + path, data=data,
        headers={"Content-Type": "application/json"}, method="POST")
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=15) as resp:
        body = json.loads(resp.read())
    return body, (time.perf_counter() - started) * 1000.0


def _get(base: str, path: str, headers: dict | None = None
         ) -> tuple[bytes, int, float]:
    req = urllib.request.Request(base + path, headers=headers or {})
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.read(), resp.status, \
                (time.perf_counter() - started) * 1000.0
    except urllib.error.HTTPError as exc:
        return exc.read(), exc.code, (time.perf_counter() - started) * 1000.0


def _option_for_word(question: dict, word: str) -> str:
    for opt in question["options"]:
        if opt["word"] == word:
            return opt["option_id"]
    raise KeyError(word)


class _Latency:
    def __init__(self) -> None:
        self.submit_ms: list[float] = []
        self.review_ms: list[float] = []
        self.material_ms: list[float] = []
        self.lock = threading.Lock()

    def add(self, bucket: list[float], ms: float) -> None:
        with self.lock:
            bucket.append(ms)


def _student(base: str, exam, lat: _Latency, member: dict) -> dict:
    student_id = member["student_id"]
    paper_id = member["paper_id"]
    view = exam.paper_view(paper_id)

    # Pre-submission: one allowed demo clip; originals stay blocked.
    demo = view["demo_rec_ids"][0]
    _, status, ms = _get(base, f"/api/exam/material/{paper_id}/{demo}")
    assert status == 200
    lat.add(lat.material_ms, ms)

    # The answer key is never exposed over HTTP; derive expected options from
    # the in-process engine the way a proctor key would.
    answers = {}
    for q in view["questions"]:
        word = exam.questions[q["question_id"]].answer_word
        answers[q["question_id"]] = _option_for_word(q, word)

    receipt, sms = _post_json(base, "/api/exam/submit", {
        "student_id": student_id, "paper_id": paper_id, "answers": answers})
    assert not receipt["duplicate"]
    lat.add(lat.submit_ms, sms)

    # Repeat submission must not create a second grade.
    repeat, _ = _post_json(base, "/api/exam/submit", {
        "student_id": student_id, "paper_id": paper_id, "answers": answers})
    assert repeat["duplicate"]
    assert repeat["correct"] == receipt["correct"]

    # Correct post-exam review: every answered original, one request each.
    unlocked = exam.unlocked_rec_ids(student_id)
    local_max = 0.0
    for rec_id in unlocked:
        body, status, rms = _get(
            base, f"/api/exam/review/{rec_id}",
            headers={"X-Student-Id": student_id})
        assert status == 200 and body
        local_max = max(local_max, rms)
        lat.add(lat.review_ms, rms)
    return {"student_id": student_id, "paper_id": paper_id,
            "review_count": len(unlocked), "max_review_ms": local_max}


def run() -> dict:
    server = build_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    exam = server.exam
    try:
        roster = exam.roster()
        members = [m for cls in roster["classes"].values() for m in cls]
        assert len(members) == 50
        lat = _Latency()

        # Both classes hit the server together.
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=50) as pool:
            per_student = list(
                pool.map(lambda m: _student(base, exam, lat, m), members))
        wall_s = time.perf_counter() - start

        book = exam.gradebook()
        review = lat.review_ms
        return {
            "students": len(members),
            "wall_seconds": wall_s,
            "submission": {
                "requests": len(lat.submit_ms),
                "max_ms": max(lat.submit_ms),
                "p95_ms": percentile(lat.submit_ms, 95),
            },
            "correct_review": {
                "requests": len(review),
                "max_ms": max(review),
                "mean_ms": sum(review) / len(review),
                "p95_ms": percentile(review, 95),
                "budget_ms": P95_BUDGET_MS,
                "meets_budget": percentile(review, 95) < P95_BUDGET_MS,
            },
            "material": {
                "max_ms": max(lat.material_ms),
                "p95_ms": percentile(lat.material_ms, 95),
            },
            "per_student_worst_ms": max(
                s["max_review_ms"] for s in per_student),
            "gradebook": book,
            "grades_equal_students":
                book["students_graded"] == len(members),
            "no_repeat_inflation": (
                book["submission_attempts"]
                == book["students_graded"] + book["repeat_attempts"]),
        }
    finally:
        server.on_shutdown()
        server.server_close()


def main() -> int:
    result = run()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    ok = (result["correct_review"]["meets_budget"]
          and result["grades_equal_students"]
          and result["no_repeat_inflation"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
