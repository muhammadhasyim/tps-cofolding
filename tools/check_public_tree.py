#!/usr/bin/env python
"""Fail if the tree holds anything that must not be published.

Checked on every file that git tracks or would track (ignored files are skipped):

* text: absolute paths under a user's directory, scheduler account, partition, quality-of-service and mail lines
  with literal values, e-mail addresses, IPv4 addresses, ssh logins and key files, agent work folders and artifact
  links, names of outside compute providers, imports of the private `scripts` tree;
* structure: symlinks that are absolute or leave the tree, checkpoint and archive-stub files, any file above 1 MB
  outside the folders listed in `LARGE_OK`.

Further literal patterns that are themselves private (a login, an account name) are read, one regular expression
per line, from `.export/private_patterns.txt` when that file exists; it is never published.

Accepted exceptions live in `tools/scrub_allow.toml` as `[[allow]]` tables with `rule`, `path` (glob) and,
optionally, `contains` (a substring of the offending line).

    python tools/check_public_tree.py            # exit status 1 on any finding
    python tools/check_public_tree.py --report findings.txt
"""
from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 1_000_000
LARGE_OK = ("reproduce/inputs/msa/",)
FORBIDDEN_SUFFIXES = (".pt", ".ckpt", ".pkl", ".hf-archive.json")
TLD = r"(?:edu|com|org|net|gov|io|ch|de|uk|jp|fr|it|es|nl|se|dk|ca|au|cn|kr)"

RULES: dict[str, str] = {
    "user-path": r"/(?:scratch|home|gpfs|vast|lustre|work|users|Users)/[A-Za-z0-9_.-]+/",
    "tmp-agent": r"/tmp/claude",
    "agent-folder": r"\.claude/|\.cursor/|\.superpowers|\.codex/|\.gemini",
    "artifact-link": r"claude\.ai/(?:artifact|code)",
    "scheduler-literal": r"#SBATCH\s+--(?:account|partition|qos|mail-user)[= ]\s*[A-Za-z0-9]",
    "ssh": r"\bid_(?:ed25519|rsa)\b|\bssh\s+[^\s@]+@|\bubuntu@",
    "ipv4": r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])",
    "email": rf"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.{TLD}\b",
    "provider": r"(?i)cloudrift|jetstream2?|lambda ?labs|/lambda/nfs|nsf_access",
    "scripts-import": r"^\s*(?:from|import)\s+scripts(?:\.|\s|$)",
}
IPV4_OK = {"127.0.0.1", "0.0.0.0", "255.255.255.255"}
SELF = {"tools/check_public_tree.py", "tools/scrub_allow.toml"}


def listed() -> list[str]:
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-co", "--exclude-standard", "-z"],
                         check=True, capture_output=True).stdout.decode()
    return sorted(p for p in out.split("\0") if p)


def load_allow() -> list[dict]:
    f = ROOT / "tools/scrub_allow.toml"
    return tomllib.loads(f.read_text()).get("allow", []) if f.is_file() else []


def allowed(allow: list[dict], rule: str, path: str, line: str) -> bool:
    return any(a["rule"] == rule and fnmatch.fnmatch(path, a["path"]) and a.get("contains", "") in line
               for a in allow)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", type=Path, default=None, help="write every finding to this file")
    ap.add_argument("--show", type=int, default=5, help="findings printed per rule")
    a = ap.parse_args()

    rules = {k: re.compile(v, re.M) for k, v in RULES.items()}
    private = ROOT / ".export/private_patterns.txt"
    if private.is_file():
        for i, pat in enumerate(x.strip() for x in private.read_text().splitlines()):
            if pat and not pat.startswith("#"):
                rules[f"private-{i}"] = re.compile(pat)
    allow = load_allow()
    found: dict[str, list[str]] = defaultdict(list)

    for path in listed():
        file = ROOT / path
        if file.is_symlink():
            target = file.readlink()
            if target.is_absolute() or not (file.parent / target).resolve().is_relative_to(ROOT):
                found["symlink"].append(f"{path} -> {target}")
            continue
        if not file.is_file():
            continue
        if path.endswith(FORBIDDEN_SUFFIXES) and not allowed(allow, "suffix", path, ""):
            found["suffix"].append(path)
        size = file.stat().st_size
        if size > MAX_BYTES and not path.startswith(LARGE_OK) and not allowed(allow, "large", path, ""):
            found["large"].append(f"{path} ({size / 1e6:.1f} MB)")
        if path in SELF:
            continue
        try:
            text = file.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for n, line in enumerate(text.splitlines(), 1):
            for rule, rx in rules.items():
                if rule == "scripts-import" and not path.startswith(("src/", "reproduce/", "examples/")):
                    continue
                m = rx.search(line)
                if not m or (rule == "ipv4" and m.group(0) in IPV4_OK) or allowed(allow, rule, path, line):
                    continue
                found[rule].append(f"{path}:{n}: {line.strip()[:140]}")

    total = sum(len(v) for v in found.values())
    for rule in sorted(found):
        items = found[rule]
        print(f"{rule}: {len(items)}")
        for item in items[: a.show]:
            print(f"    {item}")
        if len(items) > a.show:
            print(f"    ... and {len(items) - a.show} more")
    if a.report:
        a.report.write_text("".join(f"{rule}\t{item}\n" for rule in sorted(found) for item in found[rule]))
    print(f"{total} finding(s) in {len(listed())} files" if total else f"clean: {len(listed())} files")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
