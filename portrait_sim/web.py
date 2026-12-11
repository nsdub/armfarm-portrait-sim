"""The page the demo opens: webcam preview with a 3-2-1 countdown (getUserMedia), then the drawing live, then
the photo and the drawing side by side. A tiny local server on 127.0.0.1 only."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Portrait</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{margin:0;background:#101418;color:#eef;font:18px/1.4 system-ui,sans-serif;text-align:center}
h1{font-weight:600;font-size:22px;margin:18px 16px 8px}
#msg{font-size:26px;margin:8px 16px 14px;min-height:36px}
.stage{position:relative;display:inline-block;max-width:calc(100vw - 32px)}
video,img{max-width:100%;border-radius:6px;background:#000}
#count{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-size:160px;
font-weight:700;color:#fff;text-shadow:0 4px 30px #000}
#verdict{font-size:30px;font-weight:700;margin:14px}
.pass{color:#5f5}.fail{color:#f66}
</style></head><body>
<h1>The simulated robot arm will draw your portrait</h1>
<div id="msg">Allow the camera when Chrome asks.</div>
<div class="stage" id="camstage"><video id="v" autoplay playsinline muted width="640"></video><div id="count"></div></div>
<div class="stage"><img id="live" style="display:none" width="1120"></div>
<div id="verdict"></div>
<script>
const msg = document.getElementById('msg'), count = document.getElementById('count'), v = document.getElementById('v');
const live = document.getElementById('live'), verdict = document.getElementById('verdict');
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function send(blob) {
  await fetch('/photo', { method: 'POST', headers: { 'Content-Type': 'image/jpeg' }, body: blob || new Blob([]) });
}
async function snap() {
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
  } catch (e) {
    // never draw anyone but the person in front of the camera: say what blocked it and wait for a retry
    msg.textContent = 'The camera is blocked (' + e.name + '). Allow the camera for this page (the icon at the right of the address bar), then press Try again.';
    const b = document.createElement('button'); b.textContent = 'Try again'; b.style.cssText = 'font-size:20px;padding:10px 20px;margin-top:12px';
    msg.after(b);
    await new Promise((r) => (b.onclick = r)); b.remove();
    return snap();
  }
  v.srcObject = stream;
  await new Promise((r) => (v.onloadedmetadata = r));
  await sleep(600);
  for (const n of [3, 2, 1]) { msg.textContent = 'Taking your picture in ' + n + '\\u2026'; count.textContent = n; await sleep(1000); }
  count.textContent = '';
  const c = document.createElement('canvas'); c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext('2d').drawImage(v, 0, 0);
  stream.getTracks().forEach((t) => t.stop());
  const blob = await new Promise((r) => c.toBlob(r, 'image/jpeg', 0.92));
  await send(blob);
}
async function follow() {
  document.getElementById('camstage').style.display = 'none';
  live.style.display = '';
  for (;;) {
    const s = await (await fetch('/status')).json();
    msg.textContent = s.message;
    live.src = (s.done ? '/result.png?' : '/live.jpg?') + Date.now();
    if (s.done) {
      verdict.textContent = s.verdict; verdict.className = s.pass ? 'pass' : 'fail'; return;
    }
    await sleep(300);
  }
}
(async () => {
  const s = await (await fetch('/status')).json();
  if (!s.photo_given) await snap(); // --photo or --no-camera: the photo is already chosen, go straight to drawing
  await follow();
})();
</script></body></html>"""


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
