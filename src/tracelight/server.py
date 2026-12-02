"""The monitor: a small read-only HTTP server over the run folders, plus the CLI.

    tracelight serve [--dir runs] [--port 7873] [--open]
    tracelight demo  [--dir runs] [--port 7873]       # a simulated multi-agent run, live

The server never runs a workflow and never writes; it only reads
``<dir>/<run_id>/live.jsonl`` (the upmc Node Monitor's format, which it also
reads). Several ``--dir`` options watch several projects at once. It binds to 127.0.0.1 by default: prompts and outputs are
in those files, so do not expose it publicly.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .core import FILE_NAME, default_dir

DEFAULT_PORT = int(os.environ.get("TRACELIGHT_PORT", "7873"))
PAGE = Path(__file__).with_name("static") / "monitor.html"
RUN_ID = re.compile(r"^[\w.-]+$")
MAX_EVENTS_PER_POLL = 5000


def _first_last(path: Path) -> tuple[dict, dict | None]:
    """The ``run`` record (if the run wrote one) and the ``run_end`` record (if finished)."""
    first: dict = {}
    last: dict | None = None
    with path.open("rb") as f:
        line = f.readline()
        if line.endswith(b"\n"):
            rec = json.loads(line)
            first = rec if rec.get("event") == "run" else {"time": rec.get("time")}
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - 4096))
        tail = f.read().splitlines()
    if tail:
        try:
            rec = json.loads(tail[-1])
            if rec.get("event") == "run_end":
                last = rec
        except ValueError:
            pass
    return first, last


class Monitor:
    def __init__(self, dirs: list[Path]) -> None:
        self.dirs = [d.expanduser().resolve() for d in dirs]

    def files(self) -> dict[str, Path]:
        found: dict[str, Path] = {}
        for root in self.dirs:
            for path in root.glob(f"*/{FILE_NAME}"):
                found.setdefault(path.parent.name, path)
        return found

    def runs(self) -> list[dict]:
        out = []
        for run_id, path in self.files().items():
            try:
                first, last = _first_last(path)
                stat = path.stat()
            except (OSError, ValueError):
                continue
            idle = time.time() - stat.st_mtime > 600  # runs without run_end (e.g. upmc) count as finished when idle
            out.append({
                "id": run_id,
                "name": first.get("name", run_id),
                "started": first.get("time") or stat.st_mtime,
                "updated": stat.st_mtime,
                "finished": last is not None or idle,
                "status": (last or {}).get("status", "done" if idle else "running"),
                "dir": str(path.parent.parent),
            })
        return sorted(out, key=lambda r: r["started"], reverse=True)

    def events(self, run_id: str, offset: int) -> dict:
        path = self.files().get(run_id)
        events: list[dict] = []
        if path is not None and path.exists():
            with path.open("rb") as f:
                f.seek(offset)
                for _ in range(MAX_EVENTS_PER_POLL):
                    line = f.readline()
                    if not line.endswith(b"\n"):
                        break  # a half-written line: read it next poll
                    offset = f.tell()
                    try:
                        events.append(json.loads(line))
                    except ValueError:
                        continue
        return {"offset": offset, "events": events, "more": len(events) == MAX_EVENTS_PER_POLL}


def make_handler(monitor: Monitor) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args) -> None:
            pass

        def _send(self, body: bytes, kind: str, code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            url = urlparse(self.path)
            q = parse_qs(url.query)
            if url.path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
            elif url.path == "/":
                self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/runs":
                self._send(json.dumps(monitor.runs()).encode(), "application/json")
            elif url.path == "/api/events":
                run_id = q.get("run", [""])[0]
                try:
                    offset = max(0, int(q.get("offset", ["0"])[0]))
                except ValueError:
                    offset = -1
                if not RUN_ID.match(run_id) or offset < 0:
                    self.send_error(400)
                    return
                self._send(json.dumps(monitor.events(run_id, offset)).encode(), "application/json")
            else:
                self.send_error(404)

    return Handler


def make_server(dirs: list[Path], port: int = DEFAULT_PORT, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(Monitor(dirs)))
    server.daemon_threads = True
    return server


_background: ThreadingHTTPServer | None = None


def serve_in_background(dirs: list[Path] | None = None, port: int = DEFAULT_PORT) -> str | None:
    """Start the monitor inside this process (daemon thread). Returns its URL, or
    None if the port is taken (usually: a standalone monitor is already running)."""
    global _background
    if _background is None:
        try:
            _background = make_server(dirs or [default_dir()], port)
        except OSError:
            return None
        threading.Thread(target=_background.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{_background.server_address[1]}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tracelight", description="Live monitor for agentic workflows")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, help_text in (("serve", "watch run folders"), ("demo", "record a simulated multi-agent run and watch it")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--dir", type=Path, action="append", help="run folder to watch (repeatable; default ./runs or $TRACELIGHT_DIR)")
        p.add_argument("--port", type=int, default=DEFAULT_PORT)
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--open", action="store_true", help="open the page in a browser")
    args = parser.parse_args(argv)
    dirs = args.dir or [default_dir()]
    server = make_server(dirs, args.port, args.host)
    url = f"http://{args.host}:{server.server_address[1]}"
    print(f"tracelight monitor: {url}   (watching {', '.join(str(d) for d in dirs)})", flush=True)
    if args.cmd == "demo":
        from .demo import run_demo

        threading.Thread(target=run_demo, kwargs={"dir": dirs[0]}, daemon=True).start()
        print("Recording a simulated run; Ctrl-C to stop.", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
