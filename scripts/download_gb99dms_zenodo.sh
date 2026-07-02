#!/usr/bin/env bash
# Download and extract GB99dms Zenodo record 8298226 (trajectory bundles).
#
# Downloads each .t.gz individually from Zenodo (~15 GB total), then extracts
# under data/external/gb99dms_zenodo/extracted/.  Safe to re-run; skips complete
# files.  Gitignored by default (see data/external/gb99dms_zenodo/README.md).
#
# Usage:
#   bash scripts/download_gb99dms_zenodo.sh
#   bash scripts/download_gb99dms_zenodo.sh --download-only
#   bash scripts/download_gb99dms_zenodo.sh --extract-only
#   bash scripts/download_gb99dms_zenodo.sh --force
#
# Run detached (survives terminal exit):
#   nohup bash scripts/download_gb99dms_zenodo.sh >> data/external/gb99dms_zenodo/nohup.out 2>&1 &
#
# Monitor:
#   tail -f data/external/gb99dms_zenodo/download_extract.log
#
# Reference:
#   https://zenodo.org/records/8298226
#   https://github.com/greener-group/GB99dms

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="${REPO_ROOT}/data/external/gb99dms_zenodo"
ARCHIVE_DIR="${BASE}/archive"
EXTRACT_DIR="${BASE}/extracted"
LOG="${BASE}/download_extract.log"
RECORD_ID="8298226"
ZENODO_API="https://zenodo.org/api/records/${RECORD_ID}"

BUNDLES=(
    explicit_solv_train.tgz
    alpha-synuclein.tgz
    folded.tgz
    disordered.tgz
    ab_16-22.tgz
)

DO_DOWNLOAD=1
DO_EXTRACT=1
FORCE=0

usage() {
    cat <<EOF
Download and extract GB99dms validation/training trajectories from Zenodo.

Usage: $(basename "$0") [OPTIONS]

Options:
  --download-only   Download .tgz archives only (skip extraction)
  --extract-only    Extract existing archives only (skip download)
  --force           Re-download and re-extract even if outputs exist
  -h, --help        Show this help

Output layout:
  ${BASE}/archive/     raw .tgz downloads (~15 GB)
  ${BASE}/extracted/   unpacked trajectories (~16 GB)
  ${BASE}/download_extract.log

Background run:
  nohup bash scripts/download_gb99dms_zenodo.sh >> data/external/gb99dms_zenodo/nohup.out 2>&1 &
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --download-only)
            DO_EXTRACT=0
            ;;
        --extract-only)
            DO_DOWNLOAD=0
            ;;
        --force)
            FORCE=1
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
    shift
done

mkdir -p "${ARCHIVE_DIR}" "${EXTRACT_DIR}"

log() {
    echo "[$(date -Iseconds)] $*" | tee -a "${LOG}"
}

expected_bytes() {
    local fname="$1"
    python3 - <<PY
import json, urllib.request, sys
fname = ${fname@Q}
api = ${ZENODO_API@Q}
with urllib.request.urlopen(api, timeout=60) as resp:
    record = json.load(resp)
for entry in record.get("files", []):
    if entry.get("key") == fname:
        print(int(entry["size"]))
        sys.exit(0)
print(f"file not found in Zenodo record: {fname}", file=sys.stderr)
sys.exit(1)
PY
}

download_file() {
    local fname="$1"
    local dest="${ARCHIVE_DIR}/${fname}"
    local url="https://zenodo.org/record/${RECORD_ID}/files/${fname}?download=1"
    local expected
    expected="$(expected_bytes "${fname}")"

    if [[ "${FORCE}" -eq 1 ]] && [[ -f "${dest}" ]]; then
        log "  force: removing existing ${fname}"
        rm -f "${dest}"
    fi

    if [[ -f "${dest}" ]]; then
        local actual
        actual="$(stat -c%s "${dest}")"
        if [[ "${actual}" -eq "${expected}" ]]; then
            log "  skip download (complete): ${fname} ($(du -h "${dest}" | cut -f1))"
            return 0
        fi
        log "  incomplete download detected for ${fname} (${actual}/${expected} bytes); re-downloading"
        rm -f "${dest}"
    fi

    log "  downloading: ${fname} ($(numfmt --to=iec-i --suffix=B "${expected}" 2>/dev/null || echo "${expected} bytes"))"
    # Do not use curl -C - : Zenodo redirects often reject byte-range resume.
    curl -L --fail --retry 10 --retry-delay 30 -o "${dest}" "${url}" 2>&1 | tee -a "${LOG}"

    actual="$(stat -c%s "${dest}")"
    if [[ "${actual}" -ne "${expected}" ]]; then
        log "  ERROR: ${fname} size mismatch after download (${actual} != ${expected})"
        exit 1
    fi
}

extract_tgz() {
    local tgz="$1"
    local name
    name="$(basename "${tgz}" .tgz)"
    local dest="${EXTRACT_DIR}/${name}"

    if [[ "${FORCE}" -eq 1 ]] && [[ -d "${dest}" ]]; then
        log "  force: removing existing extracted/${name}/"
        rm -rf "${dest}"
    fi

    if [[ -d "${dest}" ]] && [[ -n "$(ls -A "${dest}" 2>/dev/null)" ]]; then
        log "  skip extract (exists): ${name}/"
        return 0
    fi

    mkdir -p "${dest}"
    log "  extracting: ${tgz} -> ${dest}/"
    tar xzf "${tgz}" -C "${dest}" 2>&1 | tee -a "${LOG}"
}

log "=== GB99dms Zenodo download+extract started ==="
log "Base: ${BASE}"
log "Options: download=${DO_DOWNLOAD} extract=${DO_EXTRACT} force=${FORCE}"

if [[ "${DO_DOWNLOAD}" -eq 1 ]]; then
    log "Step 1/2: Download individual archives from Zenodo record ${RECORD_ID}"
    for bundle in "${BUNDLES[@]}"; do
        download_file "${bundle}"
    done
else
    log "Step 1/2: skipped (--extract-only)"
fi

if [[ "${DO_EXTRACT}" -eq 1 ]]; then
    log "Step 2/2: Extract archives"
    for bundle in "${BUNDLES[@]}"; do
        tgz="${ARCHIVE_DIR}/${bundle}"
        if [[ ! -f "${tgz}" ]]; then
            log "  WARNING: missing ${tgz}, skipping extract"
            continue
        fi
        extract_tgz "${tgz}"
    done
else
    log "Step 2/2: skipped (--download-only)"
fi

log "=== Done ==="
log "Archives:"
ls -lh "${ARCHIVE_DIR}"/*.tgz 2>/dev/null | tee -a "${LOG}" || true
log "Extracted top-level directories:"
find "${EXTRACT_DIR}" -mindepth 1 -maxdepth 1 -type d | sort | tee -a "${LOG}" || true
log "Disk usage:"
du -sh "${BASE}"/* 2>/dev/null | tee -a "${LOG}"
