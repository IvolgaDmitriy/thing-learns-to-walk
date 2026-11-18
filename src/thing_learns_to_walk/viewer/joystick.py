"""Two persistent XY pads embedded in Viser; the simulation reads plain Python state."""

import atexit
import html
import json
import math
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread


class JoystickPads:
    def __init__(self, server, port=None):
        self._lock = Lock()
        self._value = (0.0, 0.0, 0.0, 0.0)
        token = secrets.token_urlsafe(24)
        page = Path(__file__).with_name("joystick.html").read_bytes()
        pads = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == f"/{token}/":
                    self.reply(200, page, "text/html; charset=utf-8")
                elif self.path == f"/{token}/state":
                    self.reply(200, json.dumps(pads.value).encode(), "application/json")
                else:
                    self.reply(404, b"Not found")

            def do_POST(self):
                if self.path != f"/{token}/state":
                    self.reply(404, b"Not found")
                    return
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 256:
                        raise ValueError("Invalid body size")
                    pads.value = json.loads(self.rfile.read(size))
                except (ValueError, TypeError):
                    self.reply(400, b"Expected four finite axes in [-1, 1]")
                    return
                self.reply(200, b"ok")

            def reply(self, status, body, content_type="text/plain"):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        self._http = ThreadingHTTPServer((server.get_host(), port or server.get_port() + 1), Handler)
        self._thread = Thread(target=self._http.serve_forever, daemon=True)
        self._thread.start()
        atexit.register(self.close)
        port = self._http.server_port
        # srcdoc resolves the browser's hostname (also works through SSH tunnels).
        bootstrap = (
            "<script>const u=new URL(parent.location.href);"
            f"u.port='{port}';u.pathname='/{token}/';u.search='';u.hash='';"
            "location.replace(u.href);</script>"
        )
        server.gui.add_html(
            '<iframe title="Velocity joysticks" style="width:100%;height:270px;border:0" '
            f'srcdoc="{html.escape(bootstrap, quote=True)}"></iframe>'
        )
        print(f"[INFO] Joystick HTTP port: {port} (forward this port alongside Viser for SSH play)")

    @property
    def value(self):
        with self._lock:
            return self._value

    @value.setter
    def value(self, value):
        if not isinstance(value, (list, tuple)) or len(value) != 4:
            raise ValueError("Expected four axes")
        axes = tuple(float(x) for x in value)
        if any(not math.isfinite(x) or abs(x) > 1 for x in axes):
            raise ValueError("Axes must be finite and in [-1, 1]")
        with self._lock:
            self._value = axes

    def close(self):
        if self._thread.is_alive():
            self._http.shutdown()
            self._http.server_close()
            self._thread.join(timeout=2)
        atexit.unregister(self.close)
