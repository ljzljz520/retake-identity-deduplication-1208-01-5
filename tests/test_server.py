import json
import threading
import time
import unittest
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
