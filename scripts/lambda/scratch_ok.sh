#!/bin/bash
# Exit 0 when $SCRATCH has room (usage below SCRATCH_MAX_PCT, default 88), 1 when it is nearly full. Reads `myquota`
# (lags by a few minutes). If myquota cannot be read it warns and exits 0: the writes themselves then fail loudly.
max="${SCRATCH_MAX_PCT:-88}"
line=$(timeout 150 myquota 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | awk '/^\/scratch/ {print}')
pct=$(echo "${line}" | grep -oE '\(([0-9.]+)%\)' | head -1 | tr -d '()%')
if [ -z "${pct}" ]; then echo "scratch_ok: could not read myquota; not blocking" >&2; exit 0; fi
echo "scratch usage ${pct}% (limit ${max}%)"
awk -v p="${pct}" -v m="${max}" 'BEGIN {exit !(p < m)}'
