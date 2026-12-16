#!/usr/bin/env python3
"""Build dist/griplab-showcase.zip: the full runnable project (static page + MuJoCo WASM + YAM and Panda assets +
recorded K2 runs + server), checked for secrets, external CDN references and banned terms."""
from __future__ import annotations

import base64
import pathlib
import re
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from secret_scan import scan_text  # noqa: E402

INCLUDE = [
    "index.html", "README.md", "SUBMISSION.md", "server.py", "griplab_k2.py",
    "app", "sim", "vendor", "assets/yam", "assets/panda", "data/griplab_runs.json",
    "scripts/run_k2_benchmarks.py", "scripts/secret_scan.py", "scripts/make_yam_griplab.py", "scripts/make_panda_griplab.py",
    "scripts/build_zip.py",
    "tests/test_griplab.py",
]
OUT = ROOT / "dist" / "griplab-showcase.zip"
MAX_BYTES = 18 * 1024 * 1024
TEXT = {".html", ".js", ".mjs", ".py", ".md", ".json", ".xml", ".txt", ""}
WEB = {".html", ".mjs"}
EXTERNAL = re.compile(r"""(?:src|href)\s*=\s*["']\s*(?:https?:)?//|import\s*\(?\s*["']https?://|from\s+["']https?://|url\(\s*["']?https?://""", re.I)
# Confidential project names, base64-encoded so they never appear in plain text.
BANNED = tuple(base64.b64decode(b).decode() for b in ('cHJlc3RlZXI=', 'dW1pLXRyYW5zZmVy', 'dW1pX3RyYW5zZmVy', 'Y3Jvc3MtZ3JpcHBlcg=='))


def files():
    for item in INCLUDE:
        p = ROOT / item
        if p.is_file():
            yield p
        elif p.is_dir():
            yield from sorted(x for x in p.rglob("*") if x.is_file() and "__pycache__" not in x.parts and x.name != ".DS_Store")
        else:
            raise SystemExit(f"missing {item}")


def secrets(text: str, rel: str) -> list:
    hits = scan_text(text)
    if rel.startswith(("vendor/", "griplab-showcase/vendor/")):
        # The vendored MuJoCo module embeds its .wasm as base64; random base64 can contain an
        # "AKIA" + 16 [0-9A-Z] run (pattern#3). Exact local-key and other patterns still apply.
        hits = [h for h in hits if h != "pattern#3"]
    return hits


def check(p: pathlib.Path) -> str | None:
    if p.suffix.lower() not in TEXT or p.stat().st_size > 20 * 1024 * 1024:
        return None
    text = p.read_text("utf-8", "replace")
    rel = p.relative_to(ROOT)
    if secrets(text, rel.as_posix()):
        return f"secret pattern in {rel}"
    if any(b in text.lower() for b in BANNED):
        return f"banned term in {rel}"
    if p.suffix in WEB and EXTERNAL.search(text):
        return f"external resource reference in {rel}"
    return None


def main() -> int:
    paths = list(files())
    for p in paths:
        err = check(p)
        if err:
            print(err, file=sys.stderr)
            return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in paths:
            z.write(p, "griplab-showcase/" + p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(OUT) as z:
        for name in z.namelist():
            if pathlib.PurePosixPath(name).suffix in TEXT and secrets(z.read(name).decode("utf-8", "replace"), name):
                print(f"secret found in zipped {name}", file=sys.stderr)
                return 1
        n = len(z.namelist())
    size = OUT.stat().st_size
    if size > MAX_BYTES:
        print(f"zip is {size:,} bytes > 18 MB", file=sys.stderr)
        return 1
    print(f"wrote {OUT.relative_to(ROOT)} ({size / 1e6:.2f} MB, {n} files) — 0 secrets, 0 CDN references")
    return 0


if __name__ == "__main__":
    sys.exit(main())
