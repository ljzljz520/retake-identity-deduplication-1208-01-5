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
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .corpus import WORDS
from .workbench import Workbench

STATIC_DIR = Path(__file__).parent / "static"


class Handler(BaseHTTPRequestHandler):
    workbench: Workbench = None  # type: ignore[assignment]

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
        path = self.path.split("?", 1)[0]
        wb = self.workbench
        try:
            if path == "/":
                self._send_bytes((STATIC_DIR / "index.html").read_bytes(),
                                 "text/html; charset=utf-8")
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

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        wb = self.workbench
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
            else:
                self._send_json({"error": "not found"}, 404)
        except KeyError as exc:
            self._send_json({"error": str(exc)}, 400)
        except Exception as exc:  # pragma: no cover - defensive
            self._send_json({"error": repr(exc)}, 500)


def build_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    wb = Workbench(list(WORDS))
    wb.load_scenario("normal")
    Handler.workbench = wb
    server = ThreadingHTTPServer((host, port), Handler)
    server.workbench = wb  # type: ignore[attr-defined]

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
