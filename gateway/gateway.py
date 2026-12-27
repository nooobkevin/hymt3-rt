#!/usr/bin/env python3
"""Optional lightweight OpenAI-compatible gateway in front of hymt3-rt.

Adds translation-burst hygiene on top of hymt3-rt using only Python's stdlib:

  1. Admission control: bounded queue, explicit 429 LOCAL_OVERLOADED
     backpressure instead of silent minutes-long queueing.
  2. Concurrency cap matched to hymt3-rt's 16 decode + 8 lookahead slots (24),
     allowing full parallel admission per system-prefix group since hymt3-rt
     natively shares prefix pages via its paged RadixCache.
  3. Dynamic output cap: browser translation clients often omit max_tokens;
     this estimates output length from user characters and clamps into
     [128, 512] to stop runaway generations from occupying slots.
  4. Streaming passthrough (SSE forwarded chunk-by-chunk, never buffered
     whole), usage/timings preserved verbatim from the backend.

Env:
  HYGW_LISTEN=127.0.0.1:18082  HYGW_BACKEND=http://127.0.0.1:8082
  HYGW_MAX_INFLIGHT=24  HYGW_QUEUE_MAX=256  HYGW_PER_GROUP=24
  HYGW_MAX_WAIT_MS=120000  HYGW_TIMEOUT_S=600
"""
import collections
import hashlib
import http.client
import json
import os
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LISTEN = os.environ.get("HYGW_LISTEN", "127.0.0.1:18082")
BACKEND = os.environ.get("HYGW_BACKEND", "http://127.0.0.1:8082")
MAX_INFLIGHT = int(os.environ.get("HYGW_MAX_INFLIGHT", "24"))
QUEUE_MAX = int(os.environ.get("HYGW_QUEUE_MAX", "256"))
PER_GROUP = int(os.environ.get("HYGW_PER_GROUP", "24"))
MAX_WAIT_MS = int(os.environ.get("HYGW_MAX_WAIT_MS", "120000"))
TIMEOUT_S = float(os.environ.get("HYGW_TIMEOUT_S", "600"))
HOLD_MS = int(os.environ.get("HYGW_HOLD_MS", "0"))
BATCH_TARGET = int(os.environ.get("HYGW_BATCH_TARGET", "0"))
GEN_PATHS = {"/v1/chat/completions", "/chat/completions",
             "/v1/completions", "/completions", "/completion"}
HOP = {"connection", "keep-alive", "proxy-authenticate",
       "proxy-authorization", "te", "trailer",
       "transfer-encoding", "upgrade"}
BU = urllib.parse.urlparse(BACKEND)
BH, BP = BU.hostname or "127.0.0.1", BU.port or 80

_cv = threading.Condition()
_inflight = 0
_queue = []  # [group_key, seq, enqueue_time]
_seq = 0
_group_inflight = collections.Counter()
_stats = {"admitted": 0, "rejected": 0, "completed": 0, "errors": 0}


def group_key(req_json):
    if not isinstance(req_json, dict):
        return ""
    parts = []
    for m in req_json.get("messages") or []:
        if m.get("role") == "system":
            parts.append(m.get("content") or "")
            break
    # Radix node key: shared instruction head + title line. The system
    # prompt is template + Title line + optional suffix block; keying on
    # the full string splits single/multi variants that share the head,
    # so include everything before the first variable tail is unsafe.
    # Use the full system string for exact grouping (22 variants), which
    # also matches llama.cpp slot-cache behaviour 1:1.
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def estimate_user_chars(req_json):
    total = 0
    for m in (req_json or {}).get("messages") or []:
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            total += len(m["content"])
    return total


def apply_output_cap(req_json):
    if (not isinstance(req_json, dict)
            or req_json.get("max_tokens") is not None
            or req_json.get("max_completion_tokens") is not None):
        return req_json
    # Fit from 549 traces: completion ~= 10 + 0.222*src_chars, sigma=30.
    # Budget at ~+6 sigma capped to [128, 512] covers 99% of natural stops
    # while killing runaway generations that would waste slots.
    est = int(0.30 * estimate_user_chars(req_json)) + 48
    req_json = dict(req_json)
    req_json["max_tokens"] = max(128, min(512, est))
    return req_json


def acquire_slot(key, deadline):
    """Singleflight per prefix group: dispatch only when (a) global
    inflight < cap AND (b) this group's inflight < PER_GROUP. Oldest
    queued group first (fairness); same-group later arrivals wait,
    which is exactly what preserves the backend slot prompt cache."""
    global _inflight, _seq
    with _cv:
        _seq += 1
        my = _seq
        arrived = time.time()
        _queue.append([key, my, arrived])
        _stats["admitted"] += 1
        _cv.notify_all()  # wake holders: batch may now be full enough
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                _queue[:] = [q for q in _queue if q[1] != my]
                _stats["rejected"] += 1
                return False
            if len(_queue) > QUEUE_MAX:
                _queue[:] = [q for q in _queue if q[1] != my]
                _stats["rejected"] += 1
                return False
            # Hold-and-batch: if enabled and this request is still fresh,
            # wait until the hold window expires or enough requests are
            # queued/running to form a target batch. Idle/low-load traffic
            # is never held past the window; the wake-up on arrival keeps
            # the effective extra delay near zero once the batch fills.
            if HOLD_MS > 0:
                held = (time.time() - arrived) * 1000.0
                batch_now = _inflight + len(_queue)
                if held < HOLD_MS and (BATCH_TARGET <= 0 or batch_now < BATCH_TARGET):
                    _cv.wait(timeout=min(remaining, max(0.0, (HOLD_MS - held) / 1000.0), 0.25))
                    continue
            # Head-of-line for my group: only the oldest queued member of
            # this group may take a per-group slot (FIFO within group).
            group_head = min((q for q in _queue if q[0] == key),
                             key=lambda q: q[1], default=None)
            is_group_head = group_head is not None and group_head[1] == my
            can_run = (
                _inflight < MAX_INFLIGHT
                and _group_inflight[key] < PER_GROUP
                and is_group_head
            )
            if can_run:
                _queue[:] = [q for q in _queue if q[1] != my]
                _inflight += 1
                _group_inflight[key] += 1
                return True
            _cv.wait(timeout=min(remaining, 0.25))


def release_slot(key):
    global _inflight
    with _cv:
        _inflight = max(0, _inflight - 1)
        if key:
            _group_inflight[key] -= 1
            if _group_inflight[key] <= 0:
                del _group_inflight[key]
        _stats["completed"] += 1
        _cv.notify_all()


def read_body(handler):
    if "chunked" in (handler.headers.get("Transfer-Encoding") or "").lower():
        chunks = []
        while True:
            line = handler.rfile.readline(65536).strip()
            if not line:
                break
            size = int(line.split(b";")[0], 16)
            if size == 0:
                while handler.rfile.readline(65536) not in (b"\r\n", b"\n", b""):
                    pass
                break
            chunks.append(handler.rfile.read(size))
            handler.rfile.readline(65536)
        return b"".join(chunks)
    n = handler.headers.get("Content-Length")
    return handler.rfile.read(int(n)) if n else b""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "hymt3-gateway/1.0"

    def log_message(self, *a):
        pass

    def _send_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def handle_all(self):
        path_only = self.path.split("?", 1)[0]
        if self.command == "GET" and path_only == "/healthz":
            with _cv:
                snap = dict(_stats, inflight=_inflight, queued=len(_queue),
                            groups_inflight=dict(_group_inflight),
                            per_group=PER_GROUP)
            return self._send_json(200, {"status": "ok", **snap})
        body = read_body(self) if self.command in ("POST", "PUT", "PATCH") else b""
        req_json = None
        if body:
            try:
                req_json = json.loads(body.decode("utf-8"))
            except Exception:
                req_json = None
        is_gen = self.command == "POST" and path_only in GEN_PATHS
        if is_gen:
            req_json = apply_output_cap(req_json)
            body = json.dumps(req_json).encode() if req_json else body
            key = group_key(req_json)
            deadline = time.time() + MAX_WAIT_MS / 1000.0
            if not acquire_slot(key, deadline):
                return self._send_json(429, {
                    "error": {"message": "local gateway overloaded; retry later",
                              "type": "local_overloaded", "code": "LOCAL_OVERLOADED"}})
        else:
            key = None
        conn = http.client.HTTPConnection(BH, BP, timeout=TIMEOUT_S)
        try:
            headers = {}
            for k, v in self.headers.items():
                if k.lower() in HOP or k.lower() in ("content-length", "host"):
                    continue
                headers[k] = v
            headers["Host"] = f"{BH}:{BP}"
            headers["Accept-Encoding"] = "identity"
            if self.command in ("POST", "PUT", "PATCH"):
                headers["Content-Length"] = str(len(body))
            conn.request(self.command, self.path, body=body or None, headers=headers)
            resp = conn.getresponse()
            is_stream = bool(isinstance(req_json, dict) and req_json.get("stream")) \
                or "text/event-stream" in (resp.getheader("Content-Type") or "")
            self.send_response(resp.status, resp.reason)
            for k, v in resp.getheaders():
                if k.lower() in HOP or k.lower() == "content-length":
                    continue
                self.send_header(k, v)
            if self.command == "HEAD":
                self.end_headers()
                return
            if is_stream:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while True:
                    chunk = resp.read(8192)
                    if not chunk:
                        break
                    self.wfile.write(f"{len(chunk):X}\r\n".encode())
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            else:
                payload = resp.read()
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                if payload:
                    self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            print(f"backend error: {exc}", file=sys.stderr, flush=True)
            with _cv:
                _stats["errors"] += 1
            try:
                self._send_json(502, {"error": {"message": "backend error",
                                                "type": "backend_error"}})
            except Exception:
                pass
        finally:
            conn.close()
            if is_gen:
                release_slot(key)

    do_GET = handle_all
    do_POST = handle_all
    do_PUT = handle_all
    do_PATCH = handle_all
    do_DELETE = handle_all
    do_HEAD = handle_all


def main():
    host, port = LISTEN.rsplit(":", 1)
    class Server(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 256
    srv = Server((host, int(port)), Handler)
    print(f"hymt3 gateway http://{LISTEN} -> {BACKEND} "
          f"inflight={MAX_INFLIGHT} queue={QUEUE_MAX} per_group={PER_GROUP}",
          file=sys.stderr, flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
