#!/usr/bin/env python
"""Upload the reproducibility package to a new Zenodo *draft* (never publishes).

Reads the personal access token from the environment variable ``ZENODO_TOKEN`` (scopes ``deposit:write`` and
``deposit:actions``; create it at https://zenodo.org/account/settings/applications/tokens/new/), creates a draft
deposition with the metadata in ``--metadata`` (JSON, Zenodo's deposition metadata), and streams every file of
``<dist>`` into its bucket, checking each upload's MD5 against Zenodo's checksum. Prints the draft's URL;
publishing is done by the depositor on the Zenodo page after reviewing the draft.

    export ZENODO_TOKEN=...          # in your own shell; the token is never written to disk or printed
    python -m scripts.repro.zenodo_upload <dist_dir> --metadata <metadata.json> [--sandbox]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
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
    ap.add_argument("--metadata", type=Path, required=True)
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
    meta = json.loads(a.metadata.read_text())
    r = requests.post(f"{base}/api/deposit/depositions", headers=auth, json={"metadata": meta}, timeout=120)
    if r.status_code >= 300:
        sys.exit(f"creating the draft failed ({r.status_code}): {r.text[:500]}")
    dep = r.json()
    bucket = dep["links"]["bucket"]
    print(f"draft {dep['id']} created; uploading {len(FILES)} files", flush=True)
    for name in FILES:
        rd = _Reader(a.dist / name)
        r = requests.put(f"{bucket}/{name}", data=rd, headers={**auth, "Content-Type": "application/octet-stream"},
                         timeout=None)
        if r.status_code >= 300:
            sys.exit(f"uploading {name} failed ({r.status_code}): {r.text[:500]}")
        remote = r.json().get("checksum", "")
        ok = remote == f"md5:{rd.md5.hexdigest()}"
        print(f"{name}: uploaded, checksum {'matches' if ok else 'DIFFERS (' + remote + ')'}", flush=True)
        if not ok:
            sys.exit("checksum mismatch; the draft is left unpublished")
    print(f"\nDraft ready (not published): {base}/uploads/{dep['id']}")
    print(f"Reserved DOI (becomes live on publishing): {dep.get('metadata', {}).get('prereserve_doi', {}).get('doi')}")


if __name__ == "__main__":
    main()
