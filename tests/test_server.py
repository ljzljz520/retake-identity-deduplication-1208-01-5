import json
import threading
import time
import unittest
import urllib.error
import urllib.request
import wave
import io

from retake_workbench.server import build_server


def _get(url):
    with urllib.request.urlopen(url, timeout=10) as resp:
        return resp.status, resp.headers.get("Content-Type"), resp.read()


def _post(url, payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"},
        method="POST")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read())


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = build_server("127.0.0.1", 0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever,
                                     daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.on_shutdown()
        cls.server.server_close()

    def test_index_and_summary(self):
        status, ctype, body = _get(self.base + "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn("重录语料训练工作台".encode(), body)

        status, _, body = _get(self.base + "/api/summary")
        summary = json.loads(body)
        self.assertEqual(summary["delivered"], 17)
        self.assertEqual(summary["accepted"], 14)
        self.assertEqual(summary["duplicates"], 3)
        self.assertEqual(summary["manifest"]["retakes"], 2)

    def test_recordings_waveform_and_audio(self):
        _post(self.base + "/api/load/normal", {})
        _, _, body = _get(self.base + "/api/recordings")
        rows = json.loads(body)
        self.assertEqual(len(rows), 17)
        dup = next(r for r in rows if r["kind"] == "duplicate")
        self.assertTrue(dup["duplicate"])
        self.assertEqual(len(dup["peaks"]), 64)

        status, ctype, wav_bytes = _get(
            self.base + f"/api/audio/{dup['rec_id']}")
        self.assertEqual(ctype, "audio/wav")
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getframerate(), 8000)
            self.assertEqual(wf.getnchannels(), 1)
            self.assertGreater(wf.getnframes(), 0)

    def test_dispatch_flow_and_rounds(self):
        _post(self.base + "/api/load/normal", {})
        receipts = _post(self.base + "/api/dispatch-accepted",
                         {"batch_size": 5})["receipts"]
        self.assertEqual(len(receipts), 3)  # 14 accepted -> 5+5+4
        pids = {r["process_id"] for r in receipts}
        self.assertEqual(pids, {0, 1})

        deadline = time.perf_counter() + 10
        rounds = []
        while time.perf_counter() < deadline:
            rounds = json.loads(_get(self.base + "/api/rounds")[2])
            if len(rounds) >= 3:
                break
            time.sleep(0.1)
        self.assertEqual(len(rounds), 3)
        applied = sum(r["applied_count"] for r in rounds)
        skipped = sum(r["skipped"] for r in rounds)
        self.assertEqual(applied, 14)
        self.assertEqual(skipped, 0)
        for r in rounds:
            self.assertLess(r["ack_wait_seconds"], 1.0)

        rows = json.loads(_get(self.base + "/api/recordings")[2])
        applied_rows = [r for r in rows if r["applied"]]
        dup_rows = [r for r in rows if r["duplicate"]]
        self.assertEqual(len(applied_rows), 14)
        self.assertEqual(len(dup_rows), 3)

    def test_compare_endpoint(self):
        cmp = json.loads(_get(self.base + "/api/compare")[2])
        self.assertTrue(cmp["same_accepted_keys"])
        self.assertEqual(cmp["normal"]["accepted"],
                         cmp["late_resend"]["accepted"])
        self.assertLess(cmp["score_delta"], 0.0002)


class ExamServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = build_server("127.0.0.1", 0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever,
                                     daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.exam = cls.server.exam

    @classmethod
    def tearDownClass(cls):
        cls.server.on_shutdown()
        cls.server.server_close()

    def _get(self, path, headers=None):
        req = urllib.request.Request(self.base + path, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    def test_papers_roster_and_paper_detail(self):
        papers = json.loads(_get(self.base + "/api/exam/papers")[2])
        self.assertEqual(len(papers["papers"]), 60)
        roster = json.loads(_get(self.base + "/api/exam/roster")[2])
        self.assertEqual(
            [len(c) for c in roster["classes"].values()], [25, 25])
        detail = json.loads(_get(self.base + "/api/exam/paper/paper-001")[2])
        self.assertEqual(len(detail["questions"]), 6)
        self.assertEqual(len(detail["demo_rec_ids"]), 8)

    def test_demo_material_served_but_original_blocked_pre_submit(self):
        paper = self.exam.papers["paper-001"]
        demo_id = paper.demo_rec_ids[0]
        status, body = self._get(
            f"/api/exam/material/paper-001/{demo_id}")
        self.assertEqual(status, 200)
        self.assertGreater(len(body), 0)

        pq = paper.questions[0]
        original = self.exam.questions[pq.question_id] \
            .variant("original").rec_id
        status, _ = self._get(
            f"/api/exam/material/paper-001/{original}")
        self.assertEqual(status, 403)
        # Review endpoint also refuses before submission.
        status, _ = self._get(
            f"/api/exam/review/{original}",
            headers={"X-Student-Id": "c1-stu01"})
        self.assertEqual(status, 403)

    def test_submit_then_review_only_own_answered_originals(self):
        paper = self.exam.papers["paper-002"]
        student = "c1-stu02"
        answers = {pq.question_id: pq.correct_option_id
                   for pq in paper.questions}
        receipt = _post(self.base + "/api/exam/submit", {
            "student_id": student, "paper_id": "paper-002",
            "answers": answers})
        self.assertEqual(receipt["correct"], 6)
        self.assertFalse(receipt["duplicate"])

        # Repeated submission is idempotent over HTTP as well.
        repeat = _post(self.base + "/api/exam/submit", {
            "student_id": student, "paper_id": "paper-002",
            "answers": {}})
        self.assertTrue(repeat["duplicate"])
        self.assertEqual(repeat["correct"], 6)

        pq = paper.questions[0]
        original = self.exam.questions[pq.question_id] \
            .variant("original").rec_id
        status, body = self._get(
            f"/api/exam/review/{original}",
            headers={"X-Student-Id": student})
        self.assertEqual(status, 200)
        self.assertEqual(body, self.exam._wav(original))
        # Speed variant stays locked even after submission.
        speed = self.exam.questions[pq.question_id].variant("speed").rec_id
        status, _ = self._get(
            f"/api/exam/review/{speed}",
            headers={"X-Student-Id": student})
        self.assertEqual(status, 403)
        # Another student cannot reach this original.
        status, _ = self._get(
            f"/api/exam/review/{original}",
            headers={"X-Student-Id": "c2-stu02"})
        self.assertEqual(status, 403)

    def test_review_accepts_student_query_param_for_audio_element(self):
        paper = self.exam.papers["paper-004"]
        student = "c1-stu04"
        answers = {pq.question_id: pq.correct_option_id
                   for pq in paper.questions}
        _post(self.base + "/api/exam/submit", {
            "student_id": student, "paper_id": "paper-004",
            "answers": answers})
        original = self.exam.questions[paper.questions[0].question_id] \
            .variant("original").rec_id
        # <audio> tags cannot set headers, so ?student= must authorize too.
        status, body = self._get(
            f"/api/exam/review/{original}?student={student}")
        self.assertEqual(status, 200)
        self.assertEqual(body, self.exam._wav(original))
        # Query param carries the same per-student restriction.
        status, _ = self._get(
            f"/api/exam/review/{original}?student=c2-stu04")
        self.assertEqual(status, 403)

    def test_gradebook_counts_each_student_once(self):
        # Self-contained: make one graded submission and one repeat.
        paper = self.exam.papers["paper-003"]
        student = "c1-stu03"
        answers = {pq.question_id: pq.correct_option_id
                   for pq in paper.questions}
        _post(self.base + "/api/exam/submit", {
            "student_id": student, "paper_id": "paper-003",
            "answers": answers})
        _post(self.base + "/api/exam/submit", {
            "student_id": student, "paper_id": "paper-003",
            "answers": answers})
        book = json.loads(_get(self.base + "/api/exam/gradebook")[2])
        self.assertGreaterEqual(book["students_graded"], 1)
        self.assertGreater(book["submission_attempts"],
                           book["students_graded"])
        self.assertEqual(
            book["submission_attempts"] - book["students_graded"],
            book["repeat_attempts"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
