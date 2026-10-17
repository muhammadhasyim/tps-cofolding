#!/usr/bin/env bash
# quota_guard OUTPUT -- exit 0 at once, without writing, when /scratch is nearly full.
#
# On 12 Oct 2026 the 5 TB /scratch quota filled and every campaign job failed mid-write (EDQUOT). A segment that
# would start into a full disk is skipped instead: it logs why and exits 0, so the job monitor does not requeue
# it into the same wall; resubmit once space is freed. The limit is QUOTA_GUARD_MAX_PCT (default 95). If
# `myquota` cannot be read, the segment proceeds (the writes themselves then fail loudly).
quota_guard() {
  local out="$1" max="${QUOTA_GUARD_MAX_PCT:-95}" line pct
  line=$(timeout 150 myquota 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | awk '/^\/scratch/ {print}') || true
  pct=$(echo "${line}" | grep -oE '\(([0-9.]+)%\)' | head -1 | tr -d '()%') || true
  if [[ -z "${pct}" ]]; then
    echo "quota_guard: could not read myquota; not blocking ${out}" >&2
    return 0
  fi
  if awk -v p="${pct}" -v m="${max}" 'BEGIN {exit !(p >= m)}'; then
    echo "SKIPPED: /scratch at ${pct}% (limit ${max}%); not starting ${out}. Free space and resubmit."
    exit 0
  fi
  echo "quota_guard: /scratch at ${pct}% (limit ${max}%)"
  return 0
}
