"""The page the demo opens: webcam preview with a 3-2-1 countdown (getUserMedia), then the drawing live, then
the photo and the drawing side by side. A tiny local server on 127.0.0.1 only."""

import json
from pathlib import Path
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = Path(__file__).parent
PAGE = (HERE / "page.html").read_text()
FONTS = HERE / "assets" / "fonts"


class Page:
    def __init__(self):
        self.photo = threading.Event()
        self.photo_bytes = None
        self.lock = threading.Lock()
        self.state = {"message": "Waiting for the photo…", "done": False, "pass": None, "verdict": "", "photo_given": False}
        self.live = None
        self.result = None
        page = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?")[0]
                with page.lock:
                    live, result, state = page.live, page.result, dict(page.state)
                if path == "/":
                    self._send(200, PAGE.encode(), "text/html; charset=utf-8")
                elif path == "/status":
                    self._send(200, json.dumps(state).encode(), "application/json")
                elif path == "/live.jpg" and live:
                    self._send(200, live, "image/jpeg")
                elif path.startswith("/fonts/") and (FONTS / path[7:]).is_file() and "/" not in path[7:]:
                    self._send(200, (FONTS / path[7:]).read_bytes(), "font/woff2")
                elif path == "/result.png" and result:
                    self._send(200, result, "image/png")
                else:
                    self._send(404, b"not here", "text/plain")

            def do_POST(self):
                if self.path.split("?")[0] != "/photo":
                    return self._send(404, b"not here", "text/plain")
                n = int(self.headers.get("Content-Length") or 0)
                if n > 10 * 1024 * 1024:
                    return self._send(413, b"too big", "text/plain")
                data = self.rfile.read(n) if n else b""
                page.photo_bytes = data or None
                page.photo.set()
                self._send(200, b"{}", "application/json")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://localhost:{self.server.server_address[1]}/"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def set(self, **kw):
        with self.lock:
            self.state.update(kw)

    def close(self):
        self.server.shutdown()
