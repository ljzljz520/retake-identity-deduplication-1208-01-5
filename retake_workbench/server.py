"""HTTP front-end for the workbench (stdlib only).

Endpoints:
  GET  /                       single-page UI
  GET  /api/summary            intake counts and scenario manifest
  GET  /api/recordings         table rows with waveform peaks and status
  GET  /api/waveform/<rec_id>  one recording's reconciliation detail
  GET  /api/audio/<rec_id>     raw WAV for browser audition
  GET  /api/rounds             per-round training stats incl. ack wait
  POST /api/load/<scenario>    normal | late
  POST /api/dispatch           {"rec_ids": [...]} -> one batch
  POST /api/dispatch-accepted  send all accepted recordings in batches
  GET  /api/compare            normal vs. late resend score comparison

Blind-listening exam:
  GET  /api/exam/roster                       two classes of 25, paper mapping
  GET  /api/exam/papers                       all 60 paper summaries
  GET  /api/exam/paper/<paper_id>             questions, options, demo ids
  GET  /api/exam/material/<paper_id>/<rec_id> pre-submission audio (paper only)
  POST /api/exam/submit                       grade once; repeats are idempotent
  GET  /api/exam/review/<rec_id>              post-submission original audio,
                                              X-Student-Id required
  GET  /api/exam/unlocked/<student_id>        original ids unlocked for review
  GET  /api/exam/gradebook                    grades without repeat inflation
"""

from __future__ import annotations

import json
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .corpus import WORDS
from .exam import (
    AudioForbidden, ExamEngine, ExamError, NotSubmitted, UnknownAudio,
    UnknownPaper,
)
from .workbench import Workbench

STATIC_DIR = Path(__file__).parent / "static"


class ExamHTTPServer(ThreadingHTTPServer):
    """Threaded server sized for whole-class concurrent submissions."""

    request_queue_size = 128
    daemon_threads = True
    allow_reuse_address = True

    def server_bind(self) -> None:
        super().server_bind()
        # Disable Nagle so small review/JSON replies skip the coalescing wait.
        self.socket.setsockopt(
            socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


class Handler(BaseHTTPRequestHandler):
    workbench: Workbench = None  # type: ignore[assignment]
    exam: ExamEngine = None  # type: ignore[assignment]

    def log_message(self, fmt, *args):  # quiet by default
        pass

    def _send_json(self, payload, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, body: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if "?" in self.path:
            path, query = self.path.split("?", 1)
        else:
            path, query = self.path, ""
        wb = self.workbench
        try:
            if path == "/":
                self._send_bytes((STATIC_DIR / "index.html").read_bytes(),
                                 "text/html; charset=utf-8")
            elif path.startswith("/api/exam/"):
                self._handle_exam_get(path, query)
            elif path == "/api/summary":
                self._send_json({
                    **wb.scenario_summary(),
                    "manifest": wb.example_manifest(),
                })
            elif path == "/api/recordings":
                self._send_json(wb.list_recordings())
            elif path == "/api/rounds":
                self._send_json(wb.rounds_view())
            elif path == "/api/compare":
                self._send_json(wb.compare_scenarios())
            elif path.startswith("/api/audio/"):
                rec_id = path.rsplit("/", 1)[1]
                rec = wb.records[rec_id]
                self._send_bytes(rec.wav, "audio/wav")
            elif path.startswith("/api/waveform/"):
                rec_id = path.rsplit("/", 1)[1]
                self._send_json(wb.waveform(rec_id))
            else:
                self._send_json({"error": "not found"}, 404)
        except KeyError as exc:
            self._send_json({"error": str(exc)}, 404)
        except Exception as exc:  # pragma: no cover - defensive
            self._send_json({"error": repr(exc)}, 500)

    def _handle_exam_get(self, path: str, query: str = "") -> None:
        exam = self.exam
        try:
            if path == "/api/exam/roster":
                self._send_json(exam.roster())
            elif path == "/api/exam/papers":
                self._send_json({"papers": exam.list_papers()})
            elif path == "/api/exam/gradebook":
                self._send_json(exam.gradebook())
            elif path.startswith("/api/exam/paper/"):
                paper_id = path.rsplit("/", 1)[1]
                self._send_json(exam.paper_view(paper_id))
            elif path.startswith("/api/exam/material/"):
                # /api/exam/material/<paper_id>/<rec_id>
                paper_id, rec_id = path.split("/")[-2], path.split("/")[-1]
                self._send_bytes(
                    exam.material_audio(paper_id, rec_id), "audio/wav")
            elif path.startswith("/api/exam/review/"):
                # /api/exam/review/<rec_id>; identity via header or
                # ?student=<id> query so an <audio> element can authenticate.
                rec_id = path.rsplit("/", 1)[1]
                qs = dict(pair.split("=", 1) for pair in query.split("&")
                          if "=" in pair)
                student_id = (self.headers.get("X-Student-Id")
                              or qs.get("student", ""))
                self._send_bytes(
                    exam.review_audio(student_id, rec_id), "audio/wav")
            elif path.startswith("/api/exam/unlocked/"):
                student_id = path.rsplit("/", 1)[1]
                self._send_json(
                    {"rec_ids": exam.unlocked_rec_ids(student_id)})
            else:
                self._send_json({"error": "not found"}, 404)
        except UnknownPaper as exc:
            self._send_json({"error": f"unknown paper: {exc}"}, 404)
        except NotSubmitted as exc:
            self._send_json({"error": f"not submitted: {exc}"}, 403)
        except AudioForbidden as exc:
            self._send_json({"error": str(exc)}, 403)
        except UnknownAudio as exc:
            self._send_json({"error": f"unknown audio: {exc}"}, 404)
        except ExamError as exc:
            self._send_json({"error": str(exc)}, 400)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        wb = self.workbench
        exam = self.exam
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length else b"{}"
            payload = json.loads(raw or b"{}")
            if path.startswith("/api/load/"):
                scenario = path.rsplit("/", 1)[1]
                if scenario not in ("normal", "late"):
                    self._send_json({"error": "unknown scenario"}, 400)
                    return
                self._send_json(wb.load_scenario(scenario))
            elif path == "/api/dispatch":
                self._send_json(wb.dispatch_batch(payload["rec_ids"]))
            elif path == "/api/dispatch-accepted":
                size = int(payload.get("batch_size", 30))
                self._send_json({"receipts": wb.dispatch_accepted(size)})
            elif path == "/api/exam/submit":
                student_id = str(payload["student_id"])
                paper_id = str(payload["paper_id"])
                answers = payload.get("answers", {})
                self._send_json(exam.submit(student_id, paper_id, answers))
            else:
                self._send_json({"error": "not found"}, 404)
        except UnknownPaper as exc:
            self._send_json({"error": f"unknown paper: {exc}"}, 404)
        except AudioForbidden as exc:
            self._send_json({"error": str(exc)}, 403)
        except ExamError as exc:
            self._send_json({"error": str(exc)}, 400)
        except KeyError as exc:
            self._send_json({"error": str(exc)}, 400)
        except Exception as exc:  # pragma: no cover - defensive
            self._send_json({"error": repr(exc)}, 500)


def build_server(host: str = "127.0.0.1", port: int = 8000) -> ExamHTTPServer:
    wb = Workbench(list(WORDS))
    wb.load_scenario("normal")
    exam = ExamEngine()
    Handler.workbench = wb
    Handler.exam = exam
    server = ExamHTTPServer((host, port), Handler)
    server.workbench = wb  # type: ignore[attr-defined]
    server.exam = exam  # type: ignore[attr-defined]

    def _shutdown():
        wb.shutdown()
        server.shutdown()

    server.on_shutdown = _shutdown  # type: ignore[attr-defined]
    return server


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = build_server(host, port)
    print(f"workbench on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.on_shutdown()  # type: ignore[attr-defined]
        server.server_close()
