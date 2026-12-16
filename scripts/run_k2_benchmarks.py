#!/usr/bin/env python3
"""Run the GripLab scenarios: real MuJoCo WASM (I2RT YAM 6-DoF and Franka Panda 7-DoF) + live K2 Horizon.

Cases that already hold a verified K2 repair in data/griplab_runs.json are kept as recorded (pass
``--force`` to re-run them, or ``--only <ids>`` to re-run specific cases). For each remaining case: run the naive transferred grasp in real MuJoCo (mj_step via
``node sim/cli.mjs``; it must fail), send the MuJoCo failure telemetry to K2
Horizon, re-run K2's repaired parameters in the same MuJoCo simulation, feed
any remaining failure back to K2 (closed loop, <= --max-attempts), and save
everything to data/griplab_runs.json.

Credentials are loaded at runtime from ``K2_API_KEY`` or
``~/.pi/agent/{models,auth}.json`` and held in memory only. The key is never
printed, logged, or written to disk.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import griplab_k2 as ps  # noqa: E402

OUT = ROOT / "data" / "griplab_runs.json"


def load_k2_creds():
    """Return (base_url, model, api_key). Never prints the key."""
    base_url, model = ps.K2_BASE_URL, ps.K2_MODEL
    key = os.environ.get("K2_API_KEY", "").strip()
    if key:
        return base_url, model, key
    home = pathlib.Path.home() / ".pi" / "agent"
    models_path, auth_path = home / "models.json", home / "auth.json"
    if models_path.exists():
        mdata = json.loads(models_path.read_text())
        providers = mdata.get("providers", mdata) if isinstance(mdata, dict) else {}
        for pname, pcfg in providers.items():
            if not isinstance(pcfg, dict):
                continue
            url = str(pcfg.get("baseUrl") or pcfg.get("base_url") or "")
            if "ifm.ai" in url.lower() or pname.lower() in ("k2", "ifm"):
                if url:
                    base_url = url.rstrip("/")
                key = pcfg.get("apiKey") or key
                ms = pcfg.get("models") or []
                if ms and isinstance(ms[0], dict) and ms[0].get("id"):
                    model = ms[0]["id"]
                elif ms and isinstance(ms[0], str):
                    model = ms[0]
                if key:
                    break
    if not key and auth_path.exists():
        adata = json.loads(auth_path.read_text())
        for k, v in adata.items():
            if "ifm" in k.lower() or k.lower() == "k2":
                if isinstance(v, dict):
                    key = v.get("key") or v.get("apiKey") or v.get("token") or ""
                elif isinstance(v, str):
                    key = v
    if not key:
        raise SystemExit("No K2 key: set K2_API_KEY or configure ~/.pi/agent/models.json")
    return base_url, model, key


def call_k2(base_url, model, api_key, messages):
    body = ps.build_request_body(messages, model)
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.load(resp)
    latency = round(time.time() - t0, 2)
    choice = data["choices"][0]
    msg = choice["message"]
    return {
        "response_id": data.get("id"),
        "model": data.get("model", model),
        "created": data.get("created"),
        "finish_reason": choice.get("finish_reason"),
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
        "usage": data.get("usage", {}),
        "latency_s": latency,
    }


def run_case(case, creds, max_attempts):
    base_url, model, key = creds
    before = ps.run_mujoco([{"case_id": case["id"], "params": case["naive_params"]}], trace=True)[0]
    assert not before["success"], f"{case['id']}: naive grasp unexpectedly succeeds in MuJoCo"
    print(f"  naive in MuJoCo: {before['failure']} - {before['detail']}")
    attempts, prev, final = [], [], None
    for i in range(1, max_attempts + 1):
        msgs = ps.build_repair_messages(case, {k: v for k, v in before.items() if k != "trace"}, prev or None)
        try:
            r = call_k2(base_url, model, key, msgs)
        except urllib.error.HTTPError as e:
            attempts.append({"attempt": i, "error": f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}"})
            continue
        except Exception as e:  # network errors
            attempts.append({"attempt": i, "error": f"{type(e).__name__}: {e}"[:300]})
            continue
        rec = {"attempt": i, **{k: r[k] for k in ("response_id", "model", "created", "finish_reason", "latency_s", "usage")}}
        if r["finish_reason"] != "stop":
            rec["error"] = f"rejected: finish_reason={r['finish_reason']} (truncated reply)"
            attempts.append(rec)
            print(f"  attempt {i}: {r['latency_s']}s rejected finish_reason={r['finish_reason']}")
            continue
        try:
            parsed = ps.parse_k2_content(r["content"])
            params, clamped = ps.coerce_params(parsed["repaired_params"], case["param_bounds"])
        except Exception as e:
            rec.update({"error": f"parse: {e}", "raw_content": r["content"][:2000]})
            attempts.append(rec)
            continue
        after = ps.run_mujoco([{"case_id": case["id"], "params": params}], trace=True)[0]
        trace, src = ps.split_reasoning(r["content"], r["reasoning"])
        rec.update({
            "diagnosis": parsed.get("diagnosis", ""),
            "changes_summary": parsed.get("changes_summary", []),
            "repaired_params": params,
            "clamped_params": clamped,
            "reasoning": trace,
            "reasoning_source": src,
            "after": after,
        })
        attempts.append(rec)
        print(f"  attempt {i}: {r['latency_s']}s, tokens={r['usage'].get('total_tokens')}, params={params}, "
              f"MuJoCo -> {'SUCCESS' if after['success'] else after['failure']} ({after['detail']})")
        if after["success"]:
            final = rec
            break
        prev.append({"repaired_params": params, "mujoco_failure": after["failure"], "detail": after["detail"],
                     "telemetry": after["telemetry"]})
    return {
        "id": case["id"],
        "robot": case.get("robot", "yam"),
        "title": case["title"],
        "short": case.get("short", case["title"]),
        "story": case["story"],
        "source": case.get("source", ""),
        "object": case["object"],
        "naive_params": case["naive_params"],
        "param_bounds": case["param_bounds"],
        "before": before,
        "k2": final,
        "attempts": attempts,
        "attempts_used": len(attempts),
        "first_try": bool(final) and len(attempts) == 1,
        "after": final["after"] if final else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--only", nargs="*", help="case ids to run")
    ap.add_argument("--robot", choices=ps.ROBOT_IDS, help="only run this robot's cases")
    ap.add_argument("--force", action="store_true", help="re-run cases that already have a verified K2 repair")
    args = ap.parse_args()
    desc = ps.describe()
    old = {c["id"]: c for c in json.loads(OUT.read_text())["cases"]} if OUT.exists() else {}
    verified = {i for i, c in old.items() if c.get("after") and c["after"].get("success") and (c.get("k2") or {}).get("finish_reason") == "stop"}
    cases = [c for c in desc["cases"]
             if (not args.only or c["id"] in args.only) and (not args.robot or c.get("robot", "yam") == args.robot)
             and (args.force or args.only or c["id"] not in verified)]
    for c in desc["cases"]:
        if c["id"] in verified and c not in cases:
            print(f"== {c['title']} ({c.get('robot', 'yam')}): kept the recorded, verified K2 repair")
    results = []
    if cases:
        creds = load_k2_creds()
        print(f"Endpoint {creds[0]} model {creds[1]} (key loaded in memory)")
        for case in cases:
            print(f"== {case['title']} ({case.get('robot', 'yam')})")
            results.append(run_case(case, creds, args.max_attempts))
        model = creds[1]
    else:
        model = ps.K2_MODEL
    old.update({c["id"]: c for c in results})
    for c in old.values():
        c.setdefault("robot", "yam")
    results = [old[c["id"]] for c in desc["cases"] if c["id"] in old]

    ok = [c for c in results if c["after"] and c["after"]["success"]]
    lat = [c["k2"]["latency_s"] for c in ok]
    toks = [c["k2"]["usage"].get("total_tokens", 0) for c in ok]
    doc = {
        "schema": "griplab.runs.v2",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "provider": {
            "endpoint": "https://api.ifm.ai/v1/chat/completions",
            "model": model,
            "request": {k: v for k, v in ps.build_request_body([], model).items() if k not in ("messages", "model")},
            "system_prompt": ps.SYSTEM_PROMPT,
            "system_prompts": {r: ps.system_prompt(r) for r in ps.ROBOT_IDS},
        },
        "physics": {
            "engine": "MuJoCo WebAssembly (mujoco-js 0.0.7)",
            "robot": ps.ROBOT,
            "robots": ps.ROBOTS,
            "success_rule": ps.SUCCESS_RULE,
            **desc["constants"],
        },
        "cases": results,
        "summary": {
            "robots": {r: {"cases": sum(1 for c in results if c["robot"] == r),
                           "naive_failed": sum(1 for c in results if c["robot"] == r and not c["before"]["success"]),
                           "repaired": sum(1 for c in results if c["robot"] == r and c["after"] and c["after"]["success"])}
                       for r in ps.ROBOT_IDS},
            "cases": len(results),
            "naive_failed": sum(1 for c in results if not c["before"]["success"]),
            "repaired": len(ok),
            "first_try": sum(1 for c in results if c["first_try"]),
            "latency_s": {"min": min(lat, default=0), "max": max(lat, default=0),
                          "mean": round(sum(lat) / len(lat), 2) if lat else 0},
            "total_tokens": {"min": min(toks, default=0), "max": max(toks, default=0), "sum": sum(toks)},
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    s = doc["summary"]
    print(f"\nRepaired {s['repaired']}/{s['cases']} (first try {s['first_try']}), latency {s['latency_s']}, tokens {s['total_tokens']}")
    sys.exit(0 if len(ok) == len(results) else 1)


if __name__ == "__main__":
    main()
