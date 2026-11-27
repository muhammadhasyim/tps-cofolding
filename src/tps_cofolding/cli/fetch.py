"""``tps-cofolding fetch``: download the data files a reproduction needs, from the index ``reproduce/data/index.jsonl``.

Every line of the index is one file, a JSON object:

``path``       where the file goes. A path that starts with ``{analysis}``, ``{runs}``, ``{boltz_cache}`` or
               ``{amaro}`` is placed under that folder (see :class:`Locations`); any other path is relative to the
               repository root (``--root``), for instance ``reproduce/data/bm_targets/mdd/1a9u_native_x1.npz``.
``source``     where it comes from, by ``kind``:

               ``hf``              a file of a Hugging Face repository: ``repo_id``, ``revision`` (a commit hash),
                                   ``remote_path``, optionally ``repo_type`` (``dataset``, the default, or
                                   ``model``). With ``member`` the remote file is a tar shard and the entry is one
                                   member of it, read from the stream (``archive_size`` gives the bytes streamed;
                                   ``offset``, when known, is the byte offset of the member's data, which is then
                                   read with one range request);
               ``boltz``           a file of the Boltz-2 weights, from the repository Boltz downloads them from
                                   (same keys as ``hf``; ``unpack: "tar"`` extracts it beside itself);
               ``zenodo``          ``record`` and ``file`` of a Zenodo record;
               ``rcsb``            ``pdb_id`` and ``format`` (``cif`` or ``pdb``) from the RCSB file server;
               ``url``             a plain ``url``;
               ``derived``         computed here from another entry of the index (``from``, its ``path``): the
                                   rows of a Parquet table whose ``query_system`` is ``query_system``, optionally
                                   sorted (``sort``: ``by``, ``ascending``, ``kind``), written as CSV. Needs
                                   ``pyarrow``;
               ``pending_upload``  not public yet; listed, never downloaded.
``sha256``, ``size``   of the file itself (for a tar member, of the member), checked after every download.
``needed_by``  the cells (``cell:<case>/<target>/<method>``, as in ``reproduce/index.yaml``) and commands
               (``<command>:<stage>``, for instance ``landscapes:analyze``) that read the file.
``licence``    present when the file comes with terms the reader accepts by downloading it (the AMARO weights:
               CC BY-NC-ND 4.0); such entries are fetched only with ``--accept-licence``.

Downloads go to ``<file>.part`` first and resume from it; a file is moved into place only when its size and
checksum agree with the index. A file already in place is kept when it agrees; when it does not, the command stops
unless ``--force``. ``huggingface_hub`` is used for whole Hugging Face files when it is installed (the ``fetch``
extra); otherwise, and always for tar members, plain HTTPS. ``HF_ENDPOINT`` and ``HF_TOKEN`` are
honoured; ``TPS_FETCH_ZENODO_URL`` and ``TPS_FETCH_RCSB_URL`` replace the Zenodo and RCSB servers.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import shutil
import sys
import tarfile
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

__all__ = [
    "FetchError",
    "Locations",
    "fetch_entries",
    "load_index",
    "plan",
    "select",
    "source_url",
]

CHUNK = 8 * 1024 * 1024
USER_AGENT = "tps-cofolding-fetch"
ROOT_TOKENS = ("analysis", "runs", "boltz_cache", "amaro")


class FetchError(RuntimeError):
    """A file could not be fetched or does not agree with the index."""


# -- the index ----------------------------------------------------------------------------------------------------


def load_index(path: Path) -> list[dict]:
    """The entries of an index file, in file order; blank lines and lines starting with ``#`` are skipped."""
    entries = []
    with Path(path).open(encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                raise FetchError(f"{path}:{number}: not a JSON object: {exc}") from exc
            for key in ("path", "source"):
                if key not in entry:
                    raise FetchError(f"{path}:{number}: entry without {key!r}")
            entries.append(entry)
    return entries


def _cell_keys(entry: dict) -> list[tuple[str, str, str]]:
    keys = []
    for item in entry.get("needed_by", []):
        if item.startswith("cell:"):
            parts = item[5:].split("/")
            if len(parts) == 3:
                keys.append((parts[0], parts[1], parts[2]))
    return keys


def _matches_cell(entry: dict, patterns: Iterable[str]) -> bool:
    for case, target, method in _cell_keys(entry):
        names = (f"{case}/{target}/{method}", f"{target}/{method}", target)
        for pattern in patterns:
            if any(fnmatch.fnmatchcase(name, pattern) for name in names):
                return True
    return False


def _matches_command(entry: dict, commands: Iterable[str]) -> bool:
    for item in entry.get("needed_by", []):
        for command in commands:
            if item == command or item.startswith(command + ":") or fnmatch.fnmatchcase(item, command):
                return True
    return False


def select(
    entries: list[dict],
    *,
    cells: Iterable[str] = (),
    cases: Iterable[str] = (),
    commands: Iterable[str] = (),
    tiers: Iterable[str] = (),
    everything: bool = False,
) -> list[dict]:
    """The entries asked for, with the entries they are derived from, in index order.

    An entry is selected when ``everything`` is set, or when it is needed by a cell that matches one of ``cells``
    (glob patterns on ``case/target/method``, ``target/method`` or ``target``), by a cell of one of ``cases``, or by
    one of ``commands`` (``landscapes`` matches ``landscapes:analyze``; globs allowed). ``tiers`` then keeps only
    entries of those tiers.
    """
    cells, cases, commands, tiers = list(cells), list(cases), list(commands), list(tiers)
    chosen = []
    for entry in entries:
        keep = everything
        keep = keep or (cells and _matches_cell(entry, cells))
        keep = keep or (cases and any(case in cases for case, _, _ in _cell_keys(entry)))
        keep = keep or (commands and _matches_command(entry, commands))
        if keep and (not tiers or entry.get("tier") in tiers):
            chosen.append(entry)
    by_path = {e["path"]: e for e in entries}
    wanted = {e["path"] for e in chosen}
    queue = list(chosen)
    while queue:
        entry = queue.pop()
        source = entry["source"]
        if source.get("kind") == "derived":
            parent = by_path.get(source.get("from"))
            if parent is None:
                raise FetchError(f"{entry['path']}: derived from {source.get('from')!r}, which is not in the index")
            if parent["path"] not in wanted:
                wanted.add(parent["path"])
                queue.append(parent)
    return [e for e in entries if e["path"] in wanted]


# -- where files go -----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Locations:
    """The folders the paths of the index are placed under.

    ``root`` is the repository root; the others default to the environment variables the analysis reads
    (``TPS_PAPER_ANALYSIS``, ``TPS_PAPER_RUNS``), ``BOLTZ_CACHE`` (else ``~/.boltz``, where Boltz looks), and
    ``reproduce/data/analysis``, ``reproduce/data/runs`` and ``reproduce/data/amaro`` below the root.
    """

    root: Path
    analysis: Path
    runs: Path
    boltz_cache: Path
    amaro: Path

    @classmethod
    def create(
        cls,
        root: Optional[Path] = None,
        *,
        analysis: Optional[Path] = None,
        runs: Optional[Path] = None,
        boltz_cache: Optional[Path] = None,
        amaro: Optional[Path] = None,
    ) -> "Locations":
        root = Path(root) if root is not None else Path.cwd()
        env = os.environ.get

        def pick(given, variable, default):
            if given is not None:
                return Path(given).expanduser()
            if variable and env(variable):
                return Path(env(variable)).expanduser()
            return default

        return cls(
            root=root,
            analysis=pick(analysis, "TPS_PAPER_ANALYSIS", root / "reproduce" / "data" / "analysis"),
            runs=pick(runs, "TPS_PAPER_RUNS", root / "reproduce" / "data" / "runs"),
            boltz_cache=pick(boltz_cache, "BOLTZ_CACHE", Path("~/.boltz").expanduser()),
            amaro=pick(amaro, None, root / "reproduce" / "data" / "amaro"),
        )

    def resolve(self, path: str) -> Path:
        """The place of an index path on this machine."""
        if path.startswith("{"):
            token, _, rest = path[1:].partition("}")
            if token not in ROOT_TOKENS:
                raise FetchError(f"{path}: unknown root {{{token}}}")
            rel = rest.lstrip("/")
            base = getattr(self, token)
        else:
            rel, base = path, self.root
        parts = Path(rel).parts
        if Path(rel).is_absolute() or ".." in parts:
            raise FetchError(f"{path}: index paths must be relative and stay below their root")
        return base / rel


# -- sources ------------------------------------------------------------------------------------------------------


def source_url(source: dict) -> str:
    """The URL a non-derived source is downloaded from."""
    kind = source.get("kind")
    if kind in ("hf", "boltz"):
        base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        repo_type = source.get("repo_type", "dataset" if kind == "hf" else "model")
        prefix = {"dataset": "datasets/", "space": "spaces/", "model": ""}[repo_type]
        remote = urllib.parse.quote(source["remote_path"])
        return f"{base}/{prefix}{source['repo_id']}/resolve/{source['revision']}/{remote}"
    if kind == "zenodo":
        base = os.environ.get("TPS_FETCH_ZENODO_URL", "https://zenodo.org").rstrip("/")
        return f"{base}/records/{source['record']}/files/{urllib.parse.quote(source['file'])}?download=1"
    if kind == "rcsb":
        base = os.environ.get("TPS_FETCH_RCSB_URL", "https://files.rcsb.org/download").rstrip("/")
        return f"{base}/{source['pdb_id'].upper()}.{source.get('format', 'cif')}"
    if kind == "url":
        return source["url"]
    raise FetchError(f"a {kind!r} source has no URL")


def _request(url: str, start: int = 0, end: Optional[int] = None) -> urllib.request.Request:
    headers = {"User-Agent": USER_AGENT}
    if start or end is not None:
        headers["Range"] = f"bytes={start}-" + ("" if end is None else str(end))
    token = os.environ.get("HF_TOKEN")
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    if token and url.startswith(endpoint):
        headers["Authorization"] = f"Bearer {token}"
    return urllib.request.Request(url, headers=headers)


def _partial(response, start: int) -> bool:
    """Whether a response to a range request starting at ``start`` holds that range (else it is the whole file)."""
    status = getattr(response, "status", None)
    return start > 0 and status == 206


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while block := fh.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def _copy(stream, out, limit: Optional[int] = None, progress: Optional[Callable[[int], None]] = None) -> int:
    done = 0
    while limit is None or done < limit:
        block = stream.read(CHUNK if limit is None else min(CHUNK, limit - done))
        if not block:
            break
        out.write(block)
        done += len(block)
        if progress:
            progress(len(block))
    return done


def _download(url: str, part: Path, *, offset: int = 0, size: Optional[int] = None) -> None:
    """Download ``url`` (from byte ``offset``, ``size`` bytes if given) into ``part``, resuming what is there."""
    have = part.stat().st_size if part.exists() else 0
    if size is not None and have > size:
        part.unlink()
        have = 0
    if size is not None and have == size:
        return
    end = None if size is None else offset + size - 1
    start = offset + have
    with urllib.request.urlopen(_request(url, start, end if (start or end is not None) else None)) as response:
        if start and not _partial(response, start):
            # the server sent the whole file: skip to the range wanted and start the part again
            have = 0
            if offset:
                _skip(response, offset)
        mode = "ab" if have else "wb"
        with part.open(mode) as out:
            _copy(response, out, None if size is None else size - have)


def _skip(stream, n: int) -> None:
    while n > 0:
        block = stream.read(min(CHUNK, n))
        if not block:
            raise FetchError("the stream ended before the requested range")
        n -= len(block)


def _stream_member(url: str, member: str, part: Path) -> None:
    """Read the tar shard at ``url`` as a stream and write the one ``member`` to ``part``; nothing else is kept."""
    with urllib.request.urlopen(_request(url)) as response:
        with tarfile.open(fileobj=response, mode="r|*") as tar:
            for info in tar:
                if info.name == member:
                    if not info.isfile():
                        raise FetchError(f"{member} is not a regular file in the shard")
                    stream = tar.extractfile(info)
                    with part.open("wb") as out:
                        shutil.copyfileobj(stream, out, CHUNK)
                    return
    raise FetchError(f"member {member} not found in {url}")


def _hub_download(source: dict, part: Path) -> bool:
    """Download a whole Hugging Face file with huggingface_hub; False when it is not installed."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return False
    staging = part.parent / (part.name + ".hub")
    staging.mkdir(parents=True, exist_ok=True)
    got = hf_hub_download(
        repo_id=source["repo_id"],
        filename=source["remote_path"],
        repo_type=source.get("repo_type", "dataset" if source.get("kind") == "hf" else "model"),
        revision=source["revision"],
        local_dir=staging,
    )
    shutil.move(got, part)
    shutil.rmtree(staging, ignore_errors=True)
    return True


def _derive(entry: dict, parent_file: Path, part: Path) -> None:
    source = entry["source"]
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise FetchError(f"{entry['path']}: deriving it needs pyarrow (pip install pyarrow)") from exc
    table = pq.read_table(parent_file, filters=[("query_system", "==", source["query_system"])])
    frame = table.to_pandas()
    sort = source.get("sort")
    if sort:
        frame = frame.sort_values(sort["by"], ascending=sort.get("ascending", True), kind=sort.get("kind", "quicksort"))
    frame.to_csv(part, index=False)


# -- fetching -----------------------------------------------------------------------------------------------------


@dataclass
class Outcome:
    entry: dict
    target: Path
    status: str  # present | fetched | pending | needs-licence | failed | would-fetch | conflict
    message: str = ""


def _agrees(path: Path, entry: dict) -> Optional[bool]:
    """Whether a file on disk agrees with its entry (None: no checksum to check against, size agrees)."""
    if entry.get("size") is not None and path.stat().st_size != entry["size"]:
        return False
    if entry.get("sha256"):
        return sha256_file(path) == entry["sha256"]
    return None


def _status(entry: dict, target: Path, accept_licence: bool) -> str:
    kind = entry["source"].get("kind")
    if kind == "pending_upload":
        return "pending"
    if entry.get("licence") and not accept_licence:
        return "needs-licence"
    if target.exists():
        return "present"
    return "would-fetch"


def plan(entries: list[dict], locations: Locations, *, accept_licence: bool = False, check: bool = False) -> list[Outcome]:
    """What a fetch would do with each entry; with ``check``, files in place are checksummed too."""
    out = []
    for entry in entries:
        target = locations.resolve(entry["path"])
        status = _status(entry, target, accept_licence)
        message = ""
        if status == "present" and check and _agrees(target, entry) is False:
            status, message = "conflict", "differs from the index"
        out.append(Outcome(entry, target, status, message))
    return out


def _fetch_one(entry: dict, target: Path, *, by_path: dict, locations: Locations, use_hub: bool) -> None:
    source = entry["source"]
    kind = source.get("kind")
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    if kind == "derived":
        parent = by_path[source["from"]]
        _derive(entry, locations.resolve(parent["path"]), part)
    elif kind in ("hf", "boltz") and source.get("member"):
        if source.get("offset") is not None and entry.get("size") is not None:
            _download(source_url(source), part, offset=int(source["offset"]), size=int(entry["size"]))
        else:
            _stream_member(source_url(source), source["member"], part)
    elif kind in ("hf", "boltz") and use_hub and not part.exists() and _hub_download(source, part):
        pass
    elif kind in ("hf", "boltz", "zenodo", "rcsb", "url"):
        _download(source_url(source), part, size=entry.get("size"))
    else:
        raise FetchError(f"{entry['path']}: cannot fetch a {kind!r} source")
    agrees = _agrees(part, entry)
    if agrees is False:
        got = part.stat().st_size
        part.unlink()
        raise FetchError(
            f"{entry['path']}: the downloaded file ({got} bytes) does not agree with the index "
            f"(size {entry.get('size')}, sha256 {entry.get('sha256')}); it was removed"
        )
    os.replace(part, target)
    if source.get("unpack") == "tar":
        _unpack(target)


def _unpack(archive: Path) -> None:
    dest = archive.parent
    with tarfile.open(archive) as tar:
        names = {Path(m.name).parts[0] for m in tar.getmembers() if m.name}
        if all((dest / n).exists() for n in names):
            return
        if sys.version_info >= (3, 12):
            tar.extractall(dest, filter="data")
        else:  # pragma: no cover - older Python
            for m in tar.getmembers():
                p = Path(m.name)
                if p.is_absolute() or ".." in p.parts or m.issym() or m.islnk():
                    raise FetchError(f"{archive}: unsafe member {m.name}")
            tar.extractall(dest)


def fetch_entries(
    entries: list[dict],
    locations: Locations,
    *,
    index: Optional[list[dict]] = None,
    force: bool = False,
    accept_licence: bool = False,
    use_hub: bool = True,
    echo: Callable[[str], None] = print,
) -> list[Outcome]:
    """Fetch ``entries`` (derived ones after the files they come from); returns one outcome per entry."""
    by_path = {e["path"]: e for e in (index if index is not None else entries)}
    ordered = [e for e in entries if e["source"].get("kind") != "derived"] + [
        e for e in entries if e["source"].get("kind") == "derived"
    ]
    outcomes = []
    for entry in ordered:
        target = locations.resolve(entry["path"])
        status = _status(entry, target, accept_licence)
        if status == "pending":
            outcomes.append(Outcome(entry, target, "pending", "not public yet"))
            continue
        if status == "needs-licence":
            outcomes.append(Outcome(entry, target, "needs-licence", f"licence {entry['licence']}: --accept-licence"))
            continue
        if status == "present":
            agrees = _agrees(target, entry)
            if agrees is not False:
                outcomes.append(Outcome(entry, target, "present", "" if agrees else "no checksum in the index"))
                if entry["source"].get("unpack") == "tar":
                    _unpack(target)
                continue
            if not force:
                outcomes.append(Outcome(entry, target, "conflict", "differs from the index; --force replaces it"))
                echo(f"conflict  {entry['path']}: differs from the index (not replaced; --force replaces it)")
                continue
        try:
            echo(f"fetching  {entry['path']} ({_human(entry.get('size'))}, {entry['source'].get('kind')})")
            _fetch_one(entry, target, by_path=by_path, locations=locations, use_hub=use_hub)
            outcomes.append(Outcome(entry, target, "fetched"))
        except (OSError, FetchError, tarfile.TarError) as exc:
            outcomes.append(Outcome(entry, target, "failed", str(exc)))
            echo(f"failed    {entry['path']}: {exc}")
    return outcomes


# -- reporting ----------------------------------------------------------------------------------------------------


def _human(n: Optional[int]) -> str:
    if n is None:
        return "size unknown"
    size = float(n)
    for unit in ("B", "kB", "MB", "GB", "TB"):
        if size < 1000 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1000
    return f"{n} B"


def _source_label(entry: dict) -> str:
    source = entry["source"]
    kind = source.get("kind", "?")
    if kind in ("hf", "boltz") and source.get("member"):
        return f"{kind} (tar member)"
    return kind


def summary(outcomes: list[Outcome]) -> list[str]:
    """Counts and sizes by source and by status."""
    lines = []
    by_source: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for o in outcomes:
        row = by_source[_source_label(o.entry)]
        row[0] += 1
        row[1] += o.entry.get("size") or 0
        row[2] += 0 if o.entry.get("size") is not None else 1
    lines.append("by source:")
    for label in sorted(by_source):
        n, size, unknown = by_source[label]
        extra = f", {unknown} of unknown size" if unknown else ""
        lines.append(f"  {label:<20} {n:>7} files  {_human(size):>10}{extra}")
    streamed = sum(o.entry["source"].get("archive_size") or 0 for o in outcomes if o.entry["source"].get("member")
                   and o.entry["source"].get("offset") is None and o.status in ("would-fetch", "fetched"))
    statuses = Counter(o.status for o in outcomes)
    sizes = Counter()
    for o in outcomes:
        sizes[o.status] += o.entry.get("size") or 0
    lines.append("by status:")
    for status in sorted(statuses):
        lines.append(f"  {status:<20} {statuses[status]:>7} files  {_human(sizes[status]):>10}")
    if streamed:
        lines.append(f"tar shards streamed to read their members: {_human(streamed)} (members are kept, shards are not)")
    return lines


# -- command line -------------------------------------------------------------------------------------------------


def fetch_command(
    cells: Optional[list[str]] = None,
    case: Optional[list[str]] = None,
    for_: Optional[list[str]] = None,
    tier: Optional[list[str]] = None,
    all_: bool = False,
    dry_run: bool = False,
    force: bool = False,
    accept_licence: bool = False,
    no_hub: bool = False,
    verbose: bool = False,
    index: Optional[Path] = None,
    root: Optional[Path] = None,
    analysis: Optional[Path] = None,
    runs: Optional[Path] = None,
    boltz_cache: Optional[Path] = None,
    amaro: Optional[Path] = None,
    echo: Callable[[str], None] = print,
) -> int:
    """Run the command; returns the exit status (0, or 1 when a file failed or disagrees with the index)."""
    locations = Locations.create(root, analysis=analysis, runs=runs, boltz_cache=boltz_cache, amaro=amaro)
    index_path = Path(index) if index is not None else locations.root / "reproduce" / "data" / "index.jsonl"
    if not index_path.is_file():
        echo(f"Error: no index at {index_path} (give --index or --root)")
        return 2
    entries = load_index(index_path)
    if not (all_ or cells or case or for_):
        echo("Nothing selected: give --cells, --case, --for or --all.")
        return 2
    chosen = select(entries, cells=cells or (), cases=case or (), commands=for_ or (), tiers=tier or (), everything=all_)
    echo(f"index {index_path}: {len(entries)} entries, {len(chosen)} selected")
    if dry_run:
        outcomes = plan(chosen, locations, accept_licence=accept_licence)
        if verbose:
            for o in outcomes:
                echo(f"{o.status:<14} {_human(o.entry.get('size')):>10}  {_source_label(o.entry):<18} {o.entry['path']}")
        for line in summary(outcomes):
            echo(line)
        return 0
    outcomes = fetch_entries(
        chosen, locations, index=entries, force=force, accept_licence=accept_licence, use_hub=not no_hub, echo=echo
    )
    for line in summary(outcomes):
        echo(line)
    pending = [o for o in outcomes if o.status == "pending"]
    if pending:
        echo(f"{len(pending)} selected files are not public yet (source pending_upload); their index entries say where they come from")
    licence = [o for o in outcomes if o.status == "needs-licence"]
    if licence:
        echo(f"{len(licence)} files come with their own terms ({', '.join(sorted({o.entry['licence'] for o in licence}))}); "
             "read them and add --accept-licence to fetch them")
    bad = [o for o in outcomes if o.status in ("failed", "conflict")]
    return 1 if bad else 0
