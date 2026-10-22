#!/usr/bin/env python
"""Upload the reproducibility package to a new Zenodo *draft* (never publishes).

Reads the personal access token from the environment variable ``ZENODO_TOKEN`` (scopes ``deposit:write`` and
``deposit:actions``; create it at https://zenodo.org/account/settings/applications/tokens/new/), creates a draft
deposition with the metadata in ``--metadata`` (JSON, Zenodo's deposition metadata), and streams every file of
``<dist>`` into its bucket, checking each upload's MD5 against Zenodo's checksum. Prints the draft's URL;
publishing is done by the depositor on the Zenodo page after reviewing the draft.

    export ZENODO_TOKEN=...          # in your own shell; the token is never written to disk or printed
    python -m scripts.repro.zenodo_upload <dist_dir> --metadata <metadata.json> [--sandbox]
    python -m scripts.repro.zenodo_upload <dist_dir> --draft <id>     # resume: skip files already uploaded intact
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import requests

FILES = ("figure_data.tar.zst", "raw_cv.tar.zst", "code.tar.gz", "SHA256SUMS", "FILES.sha256", "COMMIT")


class _Reader:
    """A file object that hashes what it yields and prints progress (streamed upload of multi-GB files)."""

    def __init__(self, path: Path):
        self.f, self.size, self.done, self.md5 = path.open("rb"), path.stat().st_size, 0, hashlib.md5()
        self.name, self.mark = path.name, 0

    def read(self, n: int = -1) -> bytes:
        b = self.f.read(1 << 22 if n is None or n < 0 else n)
        self.md5.update(b)
        self.done += len(b)
        if self.size and self.done * 20 // self.size > self.mark:
            self.mark = self.done * 20 // self.size
            print(f"  {self.name}: {100 * self.done / self.size:.0f}%", flush=True)
        return b

    def __len__(self) -> int:
        return self.size


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dist", type=Path)
    ap.add_argument("--metadata", type=Path, help="deposition metadata (JSON) for a new draft")
    ap.add_argument("--draft", type=int, help="resume an existing draft: upload only files missing or corrupted there")
    ap.add_argument("--retries", type=int, default=5, help="attempts per file (Zenodo answers 502 on some large uploads)")
    ap.add_argument("--sandbox", action="store_true", help="use sandbox.zenodo.org (a test deposit)")
    a = ap.parse_args()
    token = os.environ.get("ZENODO_TOKEN")
    if not token:
        sys.exit("set ZENODO_TOKEN in your shell first")
    base = "https://sandbox.zenodo.org" if a.sandbox else "https://zenodo.org"
    auth = {"Authorization": f"Bearer {token}"}
    missing = [f for f in FILES if not (a.dist / f).is_file()]
    if missing:
        sys.exit(f"missing in {a.dist}: {missing}")
    if a.draft:
        r = requests.get(f"{base}/api/deposit/depositions/{a.draft}", headers=auth, timeout=120)
        if r.status_code >= 300:
            sys.exit(f"reading draft {a.draft} failed ({r.status_code}): {r.text[:500]}")
        dep = r.json()
        print(f"resuming draft {dep['id']}", flush=True)
    else:
        if not a.metadata:
            sys.exit("--metadata is needed for a new draft (or --draft <id> to resume one)")
        meta = json.loads(a.metadata.read_text())
        r = requests.post(f"{base}/api/deposit/depositions", headers=auth, json={"metadata": meta}, timeout=120)
        if r.status_code >= 300:
            sys.exit(f"creating the draft failed ({r.status_code}): {r.text[:500]}")
        dep = r.json()
        print(f"draft {dep['id']} created", flush=True)
    bucket = dep["links"]["bucket"]
    have = {f["filename"]: f["checksum"] for f in dep.get("files", [])}
    for name in FILES:
        path = a.dist / name
        if name in have:
            h = hashlib.md5()
            with path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 22), b""):
                    h.update(chunk)
            if have[name] in (h.hexdigest(), f"md5:{h.hexdigest()}"):
                print(f"{name}: already uploaded intact, skipped", flush=True)
                continue
        for attempt in range(1, a.retries + 1):
            rd = _Reader(path)
            try:
                r = requests.put(f"{bucket}/{name}", data=rd,
                                 headers={**auth, "Content-Type": "application/octet-stream"}, timeout=None)
                ok_http = r.status_code < 300
            except requests.RequestException as e:
                r, ok_http = None, False
                print(f"{name}: connection error ({e.__class__.__name__})", flush=True)
            if ok_http:
                remote = r.json().get("checksum", "")
                if remote == f"md5:{rd.md5.hexdigest()}":
                    print(f"{name}: uploaded, checksum matches", flush=True)
                    break
                print(f"{name}: checksum DIFFERS ({remote})", flush=True)
            elif r is not None:
                print(f"{name}: attempt {attempt} failed ({r.status_code})", flush=True)
            if attempt == a.retries:
                sys.exit(f"{name} did not upload after {a.retries} attempts; rerun with --draft {dep['id']} to resume")
            wait = 60 * attempt
            print(f"  retrying in {wait} s", flush=True)
            time.sleep(wait)
    print(f"\nDraft ready (not published): {base}/uploads/{dep['id']}")
    print(f"Reserved DOI (becomes live on publishing): {dep.get('metadata', {}).get('prereserve_doi', {}).get('doi')}")


if __name__ == "__main__":
    main()
