#!/usr/bin/env python3
"""Fetch the 52 weight files (9.41 GB) that are too large for git.

Every file is pinned by size and sha256 in weights.json. Files come from the
Modal-Red Hugging Face repo at a fixed revision; if that fails, from the
upstream LookAtMyQuant repo, where all 52 are byte-identical. Interrupted
downloads resume. Standard library only: no pip install needed.

    python3 download_weights.py              # download into this folder
    python3 download_weights.py --check      # only verify what is already here
    python3 download_weights.py --source upstream
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CHUNK = 8 * 1024 * 1024


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def is_valid(path, entry):
    return (
        os.path.isfile(path)
        and os.path.getsize(path) == entry["size"]
        and sha256_of(path) == entry["sha256"]
    )


def fmt_gb(n):
    return f"{n / 1e9:.2f} GB"


def fetch(url, part, size):
    """Download url into part, resuming from whatever part already holds."""
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have > size:
        os.remove(part)
        have = 0
    if have == size:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "modal-red-download/1"})
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=60) as resp:
        if have and resp.status != 206:
            have = 0  # server ignored the range: start over
        with open(part, "ab" if have else "wb") as out:
            done, last = have, 0.0
            while True:
                block = resp.read(CHUNK)
                if not block:
                    break
                out.write(block)
                done += len(block)
                now = time.monotonic()
                if now - last > 1 or done == size:
                    print(f"\r    {done * 100 // size:3d}%  {fmt_gb(done)} / {fmt_gb(size)}",
                          end="", flush=True)
                    last = now
    print()
    if os.path.getsize(part) != size:
        raise IOError(f"got {os.path.getsize(part)} bytes, expected {size}")


def main():
    with open(os.path.join(HERE, "weights.json")) as f:
        manifest = json.load(f)
    names = [s["name"] for s in manifest["sources"]]

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=HERE, help="model folder (default: this folder)")
    ap.add_argument("--source", choices=names, default=names[0],
                    help="repo to try first; the others are fallbacks")
    ap.add_argument("--check", action="store_true", help="verify local files, download nothing")
    args = ap.parse_args()

    sources = sorted(manifest["sources"], key=lambda s: s["name"] != args.source)
    files = manifest["files"]

    print(f"Checking {len(files)} weight files in {args.dest} ...")
    missing = []
    for e in files:
        if not is_valid(os.path.join(args.dest, e["path"]), e):
            missing.append(e)
    if not missing:
        print(f"All {len(files)} weight files present and verified.")
        return 0
    need = sum(e["size"] for e in missing)
    print(f"{len(missing)} of {len(files)} missing or wrong ({fmt_gb(need)}).")
    if args.check:
        for e in missing:
            print("  ", e["path"])
        return 1

    free = shutil.disk_usage(args.dest).free
    if free < need:
        print(f"Not enough disk space: need {fmt_gb(need)}, have {fmt_gb(free)}.", file=sys.stderr)
        return 1

    failed = []
    for i, e in enumerate(missing, 1):
        dest = os.path.join(args.dest, e["path"])
        part = dest + ".part"
        print(f"[{i}/{len(missing)}] {e['path']} ({fmt_gb(e['size'])})")
        for src in sources:
            url = f"https://huggingface.co/{src['repo']}/resolve/{src['revision']}/{e['path']}"
            try:
                fetch(url, part, e["size"])
                if sha256_of(part) != e["sha256"]:
                    os.remove(part)
                    raise IOError("sha256 mismatch")
                os.replace(part, dest)
                break
            except (urllib.error.URLError, IOError, OSError) as err:
                print(f"    {src['name']} failed: {err}")
        else:
            failed.append(e["path"])

    if failed:
        print(f"\n{len(failed)} file(s) failed; run again to resume:", file=sys.stderr)
        for p in failed:
            print("  ", p, file=sys.stderr)
        return 1
    print(f"\nDone: all {len(files)} weight files downloaded and sha256-verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
