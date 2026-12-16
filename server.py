#!/usr/bin/env python3
"""GripLab local server — Python 3 standard library only.

    K2_API_KEY=... python3 server.py            # http://localhost:8765

Routes
  GET  /, /index.html, /app/*, /sim/*, /vendor/*, /assets/*, /data/*
                        -> static files (.wasm as application/wasm, .js/.mjs as
                           application/javascript); the MuJoCo WASM physics runs
                           in the browser
  GET  /api/health      -> {"ok": true, "k2_key_available": bool, "model": ...}
  POST /api/repair      -> MuJoCo failure telemetry -> live K2 Horizon -> repaired
                           parameters (the browser re-runs them in MuJoCo)

The K2 key comes from the K2_API_KEY environment variable, a per-request
``X-K2-Api-Key`` header, or (opt-in) ``--use-local-pi-key``. It is held in
memory only and never logged, echoed, or written to disk.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import griplab_k2 as ps  # noqa: E402

MAX_BODY = 64 * 1024
MAX_ATTEMPTS = 3
_SERVER_KEY = {"value": ""}


def _load_local_pi_key() -> str:
    """Opt-in: read the K2 key from ~/.pi/agent/models.json (provider with an ifm.ai baseUrl)."""
    path = pathlib.Path.home() / ".pi" / "agent" / "models.json"
    if not path.exists():
        return ""
    data = json.loads(path.read_text())
    providers = data.get("providers", data) if isinstance(data, dict) else {}
    for name, cfg in providers.items():
        if isinstance(cfg, dict) and ("ifm.ai" in str(cfg.get("baseUrl", "")).lower() or name.lower() in ("k2", "ifm")):
            if cfg.get("apiKey"):
                return str(cfg["apiKey"])
    return ""


def _num(v, name):
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number")
    if f != f or f in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be finite")
    return f


def _clean_object(raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("object must be a JSON object")
    shape = raw.get("shape")
    if shape not in ("tool", "cylinder"):
        raise ValueError("object.shape must be 'tool' or 'cylinder'")
    obj = {"name": str(raw.get("name", "Custom object"))[:80], "shape": shape}
    if raw.get("glass"):
        obj["glass"] = True
    spec = [("mass_kg", 0.01, 20), ("friction_mu", 0.01, 2), ("torsional_mu", 0.0, 0.1), ("com_offset_x_m", -0.2, 0.2),
            ("half_width_m", 0.002, 0.2), ("height_m", 0.005, 0.5), ("max_safe_force_n", 0.5, 500)]
    if shape == "tool":
        spec.append(("length_m", 0.02, 0.6))
    for k, lo, hi in spec:
        v = _num(raw.get(k), k)
        if not lo <= v <= hi:
            raise ValueError(f"{k} out of range [{lo}, {hi}]")
        obj[k] = v
    return obj


def _clean_params(raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("params must be a JSON object")
    return {k: _num(raw.get(k), k) for k in ps.PARAM_KEYS}


def _clean_numbers(raw, limit=24) -> dict:
    if not isinstance(raw, dict):
        return {}
    out = {}
    for k, v in list(raw.items())[:limit]:
        if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool) and v == v:
            out[k[:60]] = float(v)
    return out


def _clean_failed(raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("failed must be the MuJoCo summary of the naive run")
    if raw.get("failure") not in ps.FAILURE_CODES:
        raise ValueError(f"failed.failure must be one of {list(ps.FAILURE_CODES)}")
    return {
        "failure": raw["failure"],
        "detail": str(raw.get("detail", ""))[:300],
        "phase_end": str(raw.get("phase_end", ""))[:20],
        "t_end": _num(raw.get("t_end", 0), "t_end"),
        "telemetry": _clean_numbers(raw.get("telemetry")),
        "after_failure_if_execution_continued": _clean_numbers(raw.get("after_failure_if_execution_continued")),
    }


def _clean_previous(raw) -> list:
    out = []
    for p in (raw or [])[:3]:
        if isinstance(p, dict):
            out.append({"repaired_params": _clean_params(p.get("repaired_params")),
                        "mujoco_failure": str(p.get("mujoco_failure", ""))[:40],
                        "detail": str(p.get("detail", ""))[:300],
                        "telemetry": _clean_numbers(p.get("telemetry"))})
    return out


def call_k2(api_key: str, messages: list) -> dict:
    body = ps.build_request_body(messages)
    req = urllib.request.Request(
        f"{ps.K2_BASE_URL}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.load(resp)
    latency = round(time.time() - t0, 2)
    choice = data["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning, source = ps.split_reasoning(content, msg.get("reasoning") or msg.get("reasoning_content") or "")
    return {"data": data, "content": content, "reasoning": reasoning, "reasoning_source": source,
            "latency_s": latency, "finish_reason": choice.get("finish_reason")}


def repair(body: dict, api_key: str) -> dict:
    """One K2 proposal for a MuJoCo failure. The browser re-runs it in MuJoCo and may call again
    with ``previous_attempts`` (closed loop). Truncated replies are retried here."""
    obj = _clean_object(body.get("object"))
    robot = body.get("robot") or "yam"
    if robot not in ps.ROBOT_IDS:
        raise ValueError(f"robot must be one of {list(ps.ROBOT_IDS)}")
    case = {"title": str(body.get("title", obj["name"]))[:80], "object": obj, "robot": robot,
            "naive_params": _clean_params(body.get("naive_params")), "param_bounds": ps.param_bounds(obj, robot)}
    failed = _clean_failed(body.get("failed"))
    messages = ps.build_repair_messages(case, failed, _clean_previous(body.get("previous_attempts")) or None)
    rejected = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        r = call_k2(api_key, messages)
        if r["finish_reason"] != "stop":
            rejected.append({"latency_s": r["latency_s"], "finish_reason": r["finish_reason"]})
            continue
        parsed = ps.parse_k2_content(r["content"])
        params, clamped = ps.coerce_params(parsed["repaired_params"], case["param_bounds"])
        return {
            "ok": True,
            "k2": {
                "diagnosis": str(parsed.get("diagnosis", "")),
                "changes_summary": [str(x) for x in parsed.get("changes_summary", [])][:8],
                "repaired_params": params,
                "clamped_params": clamped,
                "reasoning": r["reasoning"],
                "reasoning_source": r["reasoning_source"],
                "latency_s": r["latency_s"],
                "usage": r["data"].get("usage", {}),
                "model": r["data"].get("model", ps.K2_MODEL),
                "response_id": r["data"].get("id", ""),
                "finish_reason": r["finish_reason"],
                "rejected_truncated_replies": rejected,
            },
        }
    return {"ok": False, "error": f"K2 replies were truncated (finish_reason != stop) {len(rejected)} times", "rejected": rejected}


STATIC_DIRS = ("app", "sim", "vendor", "assets", "data")
MIME = {".html": "text/html; charset=utf-8", ".js": "application/javascript", ".mjs": "application/javascript",
        ".wasm": "application/wasm", ".json": "application/json", ".xml": "application/xml",
        ".stl": "model/stl", ".css": "text/css", ".md": "text/markdown; charset=utf-8", ".png": "image/png", ".svg": "image/svg+xml"}


def static_path(url_path: str):
    """Map a URL path to a file inside the allow-listed static folders (or None)."""
    rel = urllib.parse.unquote(url_path).lstrip("/") or "index.html"
    if rel != "index.html" and rel.split("/", 1)[0] not in STATIC_DIRS:
        return None
    p = (HERE / rel).resolve()
    if HERE not in p.parents or not p.is_file() or p.suffix.lower() not in MIME:
        return None
    return p


class Handler(BaseHTTPRequestHandler):
    server_version = "GripLab/1.0"

    def log_message(self, fmt, *args):  # never log headers (keys)
        sys.stderr.write(f"[griplab] {self.command} {self.path.split('?')[0]} {args[1] if len(args) > 1 else ''}\n")

    def _send(self, status, payload, ctype="application/json", cache="no-store"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_BODY:
            raise ValueError("request body missing or too large")
        return json.loads(self.rfile.read(n))

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/health":
            return self._send(HTTPStatus.OK, {"ok": True, "k2_key_available": bool(_SERVER_KEY["value"]), "model": ps.K2_MODEL})
        f = static_path(path)
        if f is None:
            return self._send(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})
        cache = "no-cache" if f.suffix in (".html", ".json", ".mjs") else "public, max-age=3600"
        return self._send(HTTPStatus.OK, f.read_bytes(), MIME[f.suffix.lower()], cache)

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            body = self._json_body()
            if not isinstance(body, dict):
                raise ValueError("body must be a JSON object")
            if path == "/api/repair":
                key = (self.headers.get("X-K2-Api-Key") or "").strip() or _SERVER_KEY["value"]
                if not key:
                    return self._send(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "no K2 key: set K2_API_KEY on the server or send X-K2-Api-Key"})
                res = repair(body, key)
                return self._send(HTTPStatus.OK if res.get("ok") else HTTPStatus.UNPROCESSABLE_ENTITY, res)
            return self._send(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})
        except urllib.error.HTTPError as e:
            return self._send(HTTPStatus.BAD_GATEWAY, {"ok": False, "error": f"K2 upstream HTTP {e.code}"})
        except urllib.error.URLError as e:
            return self._send(HTTPStatus.BAD_GATEWAY, {"ok": False, "error": f"K2 upstream unreachable: {type(e.reason).__name__}"})
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            return self._send(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(e)[:200]})


def make_server(host="127.0.0.1", port=8765, key=""):
    _SERVER_KEY["value"] = key
    return ThreadingHTTPServer((host, port), Handler)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--use-local-pi-key", action="store_true", help="opt-in: read the K2 key from ~/.pi/agent/models.json")
    args = ap.parse_args()
    key = os.environ.get("K2_API_KEY", "").strip()
    if not key and args.use_local_pi_key:
        key = _load_local_pi_key()
    srv = make_server(args.host, args.port, key)
    print(f"GripLab on http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}  "
          f"(live K2: {'server key loaded' if key else 'no server key — browser may send X-K2-Api-Key'})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
