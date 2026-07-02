#!/usr/bin/env bash
# Download and extract MDD protein-ligand MD dataset from Zenodo 11172815.
#
# Usage:
#   bash scripts/download_mdd_zenodo.sh
#   bash scripts/download_mdd_zenodo.sh --download-only
#   bash scripts/download_mdd_zenodo.sh --extract-only
#   bash scripts/download_mdd_zenodo.sh --force
#
# Reference:
#   https://zenodo.org/records/11172815
#   https://github.com/JPoziemski/md_for_affinity_prediction

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="${REPO_ROOT}/data/external/mdd_zenodo"
ARCHIVE_DIR="${BASE}/archive"
EXTRACT_DIR="${BASE}/extracted"
LOG="${BASE}/download_extract.log"
RECORD_ID="11172815"
ZENODO_API="https://zenodo.org/api/records/${RECORD_ID}"
ARCHIVE_NAME="MD_dataset.tar.gz"

DO_DOWNLOAD=1
DO_EXTRACT=1
FORCE=0

usage() {
    cat <<EOF
Download and extract MDD protein-ligand MD trajectories from Zenodo.

Usage: $(basename "$0") [OPTIONS]

Options:
  --download-only   Download archive only (skip extraction)
  --extract-only    Extract existing archive only (skip download)
  --force           Re-download / re-extract even if outputs exist
  -h, --help        Show this help

Output layout:
  ${BASE}/archive/${ARCHIVE_NAME}
  ${BASE}/extracted/{complex_id}/*.gro + *.xtc
  ${BASE}/download_extract.log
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
    python3 - <<PY
import json, urllib.request, sys
api = ${ZENODO_API@Q}
fname = ${ARCHIVE_NAME@Q}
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

download_archive() {
    local dest="${ARCHIVE_DIR}/${ARCHIVE_NAME}"
    local url="https://zenodo.org/record/${RECORD_ID}/files/${ARCHIVE_NAME}?download=1"
    local expected
    expected="$(expected_bytes)"

    if [[ "${FORCE}" -eq 1 ]] && [[ -f "${dest}" ]]; then
        log "  force: removing existing ${ARCHIVE_NAME}"
        rm -f "${dest}"
    fi

    if [[ -f "${dest}" ]]; then
        local actual
        actual="$(stat -c%s "${dest}")"
        if [[ "${actual}" -eq "${expected}" ]]; then
            log "  skip download (complete): ${ARCHIVE_NAME} ($(du -h "${dest}" | cut -f1))"
            return 0
        fi
        log "  incomplete download (${actual}/${expected} bytes); re-downloading"
        rm -f "${dest}"
    fi

    log "  downloading: ${ARCHIVE_NAME} ($(numfmt --to=iec-i --suffix=B "${expected}" 2>/dev/null || echo "${expected} bytes"))"
    curl -L --fail --retry 10 --retry-delay 30 -o "${dest}" "${url}" 2>&1 | tee -a "${LOG}"

    actual="$(stat -c%s "${dest}")"
    if [[ "${actual}" -ne "${expected}" ]]; then
        log "  ERROR: size mismatch after download (${actual} != ${expected})"
        exit 1
    fi
}

extract_archive() {
    local tgz="${ARCHIVE_DIR}/${ARCHIVE_NAME}"
    if [[ ! -f "${tgz}" ]]; then
        log "  ERROR: missing ${tgz}"
        exit 1
    fi

    if [[ "${FORCE}" -eq 1 ]]; then
        log "  force: clearing ${EXTRACT_DIR}/"
        rm -rf "${EXTRACT_DIR:?}/"*
    fi

    if [[ -n "$(find "${EXTRACT_DIR}" -mindepth 1 -maxdepth 1 -type d ! -name MD_dataset 2>/dev/null | head -1)" ]]; then
        log "  skip extract (extracted/ already populated)"
        return 0
    fi
    if [[ -d "${EXTRACT_DIR}/MD_dataset" ]] && [[ -n "$(find "${EXTRACT_DIR}/MD_dataset" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -1)" ]]; then
        log "  skip extract (MD_dataset/ wrapper already populated)"
        return 0
    fi

    log "  extracting: ${tgz} -> ${EXTRACT_DIR}/"
    # Containers often disallow restoring tarball uid/gid (uid 1000 from Zenodo).
    tar --no-same-owner -xzf "${tgz}" -C "${EXTRACT_DIR}" 2>&1 | tee -a "${LOG}"

    if [[ -d "${EXTRACT_DIR}/MD_dataset" ]]; then
        log "  flattening MD_dataset/ wrapper into ${EXTRACT_DIR}/"
        shopt -s dotglob
        mv "${EXTRACT_DIR}/MD_dataset"/* "${EXTRACT_DIR}/"
        shopt -u dotglob
        rmdir "${EXTRACT_DIR}/MD_dataset"
    fi
}

probe_layout() {
    log "Probing extracted layout (first 5 complex dirs):"
    find "${EXTRACT_DIR}" -mindepth 1 -maxdepth 1 -type d | sort | head -5 | while read -r d; do
        log "  $(basename "${d}"):"
        ls -1 "${d}" 2>/dev/null | head -10 | sed 's/^/    /' | tee -a "${LOG}" || true
    done
    local n_dirs
    n_dirs="$(find "${EXTRACT_DIR}" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l)"
    log "  total complex directories: ${n_dirs}"
}

log "=== MDD Zenodo download+extract started ==="
log "Base: ${BASE}"
log "Options: download=${DO_DOWNLOAD} extract=${DO_EXTRACT} force=${FORCE}"

if [[ "${DO_DOWNLOAD}" -eq 1 ]]; then
    log "Step 1/2: Download ${ARCHIVE_NAME} from Zenodo record ${RECORD_ID}"
    download_archive
else
    log "Step 1/2: skipped (--extract-only)"
fi

if [[ "${DO_EXTRACT}" -eq 1 ]]; then
    log "Step 2/2: Extract archive"
    extract_archive
    probe_layout
else
    log "Step 2/2: skipped (--download-only)"
fi

log "=== Done ==="
du -sh "${BASE}"/* 2>/dev/null | tee -a "${LOG}" || true
