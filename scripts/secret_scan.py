"""Secret scanner shared by build scripts and tests.

Checks generic credential patterns and, when the real K2 key can be resolved
locally, the exact key value (compared in memory, never printed).
"""
from __future__ import annotations

import json
import os
import pathlib
import re

PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9_\-\.]{24,}"),
    re.compile(r"(?i)(api[_-]?key|secret|token)[\"']?\s*[:=]\s*[\"'][A-Za-z0-9_\-\.]{24,}[\"']"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]


def _local_keys() -> list[str]:
    keys = []
    env = os.environ.get("K2_API_KEY", "").strip()
    if env:
        keys.append(env)
    home = pathlib.Path.home() / ".pi" / "agent"
    for name in ("models.json", "auth.json"):
        p = home / name
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text())
        except Exception:
            continue
        stack = [data]
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                for k, v in cur.items():
                    if isinstance(v, str) and k.lower() in ("apikey", "api_key", "key", "token", "access", "refresh") and len(v) >= 16:
                        keys.append(v)
                    else:
                        stack.append(v)
            elif isinstance(cur, list):
                stack.extend(cur)
    return keys


def scan_text(text: str) -> list[str]:
    """Return a list of finding labels (never the secret values themselves)."""
    hits = []
    for i, pat in enumerate(PATTERNS):
        if pat.search(text):
            hits.append(f"pattern#{i}")
    for j, key in enumerate(_local_keys()):
        if key and key in text:
            hits.append(f"local-credential#{j}")
    return hits
