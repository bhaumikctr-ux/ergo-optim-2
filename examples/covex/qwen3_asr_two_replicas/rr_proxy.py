#!/usr/bin/env python3
"""Round-robin HTTP front for N replicas of one model, so the unchanged ASR client can drive "2 x TP4 on two chips"
exactly like "1 x TP8". Usage: rr_proxy.py <listen_port> <backend_port> [<backend_port> ...]

- Binds PROXY_HOST (default 127.0.0.1, local-only; set PROXY_HOST=0.0.0.0 to accept remote connections).
- Each request goes to the next replica (per request, not per connection: the client keeps connections alive).
- Responses are streamed through as they arrive (chat_stream phase), close-delimited (HTTP/1.0 style).
- GET /health is 200 only when every replica is healthy.
- GET /metrics merges every replica's /metrics grouped by metric family, deduplicating # HELP/# TYPE headers and
  tagging each sample with replica="<port>".
- Backlog 2048: concurrent bursts queue instead of being reset.
The proxy adds one local hop; in the benchmark, stock TP8 ran directly without the proxy, so proxy overhead is included in the replica numbers.
"""
from __future__ import annotations

import http.server
import itertools
import json
import os
import sys
import threading
import time

import httpx

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding",
       "upgrade", "content-length", "host"}
_FAMILY_SUFFIXES = ("_bucket", "_sum", "_count", "_created", "_total")


def _read_exact(rfile, n: int) -> bytes:
    """Read exactly n bytes from rfile or raise EOFError if truncated."""
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        part = rfile.read(remaining)
        if not part:
            got = sum(len(c) for c in chunks)
            raise EOFError(f"Truncated request body: expected {n} bytes, got {got}")
        chunks.append(part)
        remaining -= len(part)
    return b"".join(chunks)


def read_request_body(headers, rfile) -> bytes | None:
    """Read an HTTP request body from Content-Length or Transfer-Encoding: chunked."""
    te = (headers.get("Transfer-Encoding") or "").lower()
    if "chunked" in te:
        chunks: list[bytes] = []
        while True:
            line = rfile.readline()
            if not line or not line.endswith(b"\r\n"):
                raise EOFError("Missing terminating chunk or invalid chunk-size CRLF")
            size_str = line[:-2].split(b";", 1)[0].strip()
            if not size_str:
                raise ValueError("Empty chunk size")
            size = int(size_str, 16)
            if size < 0:
                raise ValueError("Negative chunk size")
            if size == 0:
                while True:
                    trailer = rfile.readline()
                    if not trailer or not trailer.endswith(b"\r\n"):
                        raise EOFError("Truncated chunk trailers")
                    if trailer == b"\r\n":
                        break
                break
            chunks.append(_read_exact(rfile, size))
            if _read_exact(rfile, 2) != b"\r\n":
                raise ValueError("Invalid chunk delimiter")
        return b"".join(chunks)
    cl_hdr = headers.get("Content-Length")
    if cl_hdr is not None:
        n = int(cl_hdr)
        if n < 0:
            raise ValueError("Negative Content-Length")
        return _read_exact(rfile, n) if n > 0 else b""
    return None


def _parse_meta_family(line: str) -> str | None:
    """Return the metric family name from a # HELP or # TYPE line, else None."""
    parts = line.split(None, 3)
    if len(parts) >= 3 and parts[1] in ("HELP", "TYPE"):
        return parts[2]
    return None


def _sample_metric_name(line: str) -> str:
    """Return the metric name token before '{' or whitespace."""
    i = 0
    n = len(line)
    while i < n and not line[i].isspace() and line[i] != "{":
        i += 1
    return line[:i]


def _tag_sample_line(line: str, port: int) -> str:
    """Attach replica="<port>" to a single Prometheus metric sample line."""
    i = 0
    n = len(line)
    while i < n and not line[i].isspace() and line[i] != "{":
        i += 1
    if i < n and line[i] == "{":
        in_quote = False
        escaped = False
        j = i + 1
        while j < n:
            ch = line[j]
            if escaped:
                escaped = False
            elif ch == "\\" and in_quote:
                escaped = True
            elif ch == '"':
                in_quote = not in_quote
            elif ch == "}" and not in_quote:
                inner = line[i + 1 : j].strip()
                tag = f'replica="{port}"' if not inner else f'replica="{port}",'
                return f"{line[: i + 1]}{tag}{line[i + 1 :]}"
            j += 1
    parts = line.split(None, 1)
    if len(parts) == 2:
        return f'{parts[0]}{{replica="{port}"}} {parts[1]}'
    return line


def merge_metrics(replica_outputs: list[tuple[int, bytes]]) -> bytes:
    """Merge Prometheus text expositions across replicas, grouped by metric family with replica labels."""
    declared_families: set[str] = set()
    family_order: list[str] = []
    family_meta: dict[str, list[str]] = {}
    decoded: list[tuple[int, list[str]]] = []

    for port, raw in replica_outputs:
        lines = raw.decode("utf-8", errors="replace").splitlines()
        decoded.append((port, lines))
        for line in lines:
            if not line.strip() or not line.startswith("#"):
                continue
            fam = _parse_meta_family(line)
            if fam is not None:
                if fam not in declared_families:
                    declared_families.add(fam)
                    family_order.append(fam)
                    family_meta[fam] = []
                if line not in family_meta[fam]:
                    family_meta[fam].append(line)

    family_samples: dict[str, list[str]] = {}
    for port, lines in decoded:
        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            mname = _sample_metric_name(line)
            if mname in declared_families:
                fam = mname
            else:
                fam = mname
                for suf in _FAMILY_SUFFIXES:
                    if mname.endswith(suf) and mname[: -len(suf)] in declared_families:
                        fam = mname[: -len(suf)]
                        break
                if fam not in family_meta:
                    family_order.append(fam)
                    family_meta[fam] = []
            family_samples.setdefault(fam, []).append(_tag_sample_line(line, port))

    out_lines: list[str] = []
    for fam in family_order:
        meta = sorted(family_meta.get(fam, []), key=lambda l: 0 if l.startswith("# HELP ") else 1)
        out_lines.extend(meta)
        out_lines.extend(family_samples.get(fam, []))
    return ("\n".join(out_lines) + ("\n" if out_lines else "")).encode("utf-8")


def make_handler(backends):
    rr = itertools.cycle(backends)
    lock = threading.Lock()
    # per-replica accounting (Kiln found one engine serving 63 of 64 requests): requests, request bytes (audio size),
    # busy seconds (wall time with >= 1 request in flight) and in-flight peak; GET /proxy_stats returns it as JSON
    stats = {b: {"requests": 0, "errors": 0, "request_bytes": 0, "busy_s": 0.0, "inflight": 0, "inflight_peak": 0,
                 "_busy_since": None} for b in backends}

    def begin(port, nbytes):
        with lock:
            st = stats[port]; st["requests"] += 1; st["request_bytes"] += nbytes; st["inflight"] += 1
            st["inflight_peak"] = max(st["inflight_peak"], st["inflight"])
            if st["inflight"] == 1:
                st["_busy_since"] = time.monotonic()

    def end(port, ok):
        with lock:
            st = stats[port]; st["inflight"] -= 1; st["errors"] += 0 if ok else 1
            if st["inflight"] == 0 and st["_busy_since"] is not None:
                st["busy_s"] += time.monotonic() - st["_busy_since"]; st["_busy_since"] = None

    def snapshot():
        with lock:
            now = time.monotonic()
            return {str(b): {k: (round(v + (now - st["_busy_since"] if k == "busy_s" and st["_busy_since"] else 0), 3)
                                 if k == "busy_s" else v) for k, v in st.items() if not k.startswith("_")}
                    for b, st in stats.items()}
    client = httpx.Client(timeout=httpx.Timeout(1800, connect=10), limits=httpx.Limits(max_connections=512))

    def nxt():
        with lock:
            return next(rr)

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *a):
            pass

        def _all(self, path):
            outs = []
            for b in backends:
                try:
                    r = client.get(f"http://127.0.0.1:{b}{path}", timeout=10)
                    outs.append((b, r.status_code, r.content))
                except httpx.HTTPError:
                    outs.append((b, 502, b""))
            return outs

        def _reply(self, code, body, ctype="text/plain"):
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body)

        def _forward(self, method):
            try:
                body = read_request_body(self.headers, self.rfile)
            except (ValueError, EOFError) as e:
                return self._reply(400, f"bad request body: {e}".encode())
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            port = nxt()
            begin(port, len(body) if body else 0); ok = False
            headers_sent = False
            try:
                with client.stream(method, f"http://127.0.0.1:{port}{self.path}", content=body, headers=headers) as r:
                    headers_sent = True
                    self.send_response(r.status_code)
                    for k, v in r.headers.items():
                        if k.lower() not in HOP:
                            self.send_header(k, v)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for chunk in r.iter_raw():
                        self.wfile.write(chunk); self.wfile.flush()
                    ok = r.status_code < 400
            except httpx.HTTPError as e:
                if not headers_sent:
                    self._reply(502, f"replica {port}: {type(e).__name__}".encode())
                else:
                    self.close_connection = True
            finally:
                end(port, ok)

        def do_GET(self):
            if self.path == "/health":
                outs = self._all("/health")
                return self._reply(200 if all(c == 200 for _, c, _ in outs) else 503, b"")
            if self.path == "/proxy_stats":
                return self._reply(200, json.dumps(snapshot()).encode(), "application/json")
            if self.path == "/metrics":
                outs = self._all("/metrics")
                if not all(c == 200 for _, c, _ in outs):
                    return self._reply(502, b"")
                return self._reply(200, merge_metrics([(b, body) for b, _, body in outs]),
                                   "text/plain; version=0.0.4; charset=utf-8")
            self._forward("GET")

        def do_POST(self):
            self._forward("POST")

    return H


class Srv(http.server.ThreadingHTTPServer):
    request_queue_size = 2048
    daemon_threads = True


def main(argv):
    if len(argv) < 3:
        sys.exit("usage: rr_proxy.py <listen_port> <backend_port> [<backend_port> ...]")
    listen, backends = int(argv[1]), [int(x) for x in argv[2:]]
    host = os.environ.get("PROXY_HOST", "127.0.0.1")
    Srv((host, listen), make_handler(backends)).serve_forever()


if __name__ == "__main__":
    main(sys.argv)
