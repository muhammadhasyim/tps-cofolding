#!/usr/bin/env bash
# Re-render a condition's pairs_v6 gallery (gallery_v7, with labels_v7) as soon as its restrained-AMBER scoring passes the C5 gate (amber_report c5_pass), and once more
# when every listed frame of the condition is scored. Every 30 min: rerun amber_report (local CPU, nice), read
# amber_strings/report.json, render what is due. Never runs beside another gallery render (the gallery writes shared
# per-condition files). State in amber_strings/rerender_state_v7.json; exits when every condition has its final render.
#
# c5b: a stage counts as rendered only if no pair failed (rerender_on_gate_c5.sh marked renders with failed pairs done).
#   nohup setsid bash scripts/analysis/eftu_pooled_mbar/rerender_on_gate_v7.sh >> $O/logs/rerender_on_gate_v7.log 2>&1 &
set -uo pipefail
cd /scratch/mh7373/tps-cofolding
O=outputs/analysis/eftu_atlas_mbar_20261103
PY=.pixi/envs/default/bin/python
STATE=$O/amber_strings/rerender_state_v7.json
export PYTHONPATH=src:. OMP_NUM_THREADS=1
[[ -f $STATE ]] || echo '{}' > "$STATE"
log() { echo "[$(date +%F' '%T)] $*"; }

while true; do
  nice -n 15 $PY -m scripts.analysis.eftu_pooled_mbar.amber_report > /dev/null 2>&1 || log "amber_report failed"
  # due: "<cond> <stage>" for each condition whose next stage (pass, then final) is reached
  due=$($PY - "$O/amber_strings/report.json" "$STATE" <<'EOF'
import json, sys
rep, st = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
crystal = all(f.get("passed") for f in rep["crystal"]["frames"])
for c, r in rep["conditions"].items():
    done = st.get(c, [])
    if r.get("c5_pass") and "pass" not in done:
        print(c, "pass")
    elif "pass" in done and r.get("c5_pass") and r["frames_scored"] >= r["frames_listed"] and "final" not in done:
        print(c, "final")
print("ALL" if all("final" in st.get(c, []) for c in rep["conditions"]) else "")
EOF
)
  [[ "$due" == *ALL* ]] && { log "every condition has its final render; exiting"; exit 0; }
  while read -r cond stage; do
    [[ -z "${cond:-}" || "$cond" == ALL ]] && continue
    while pgrep -u "$USER" -f "eftu_pooled_mbar[.]gallery --root" > /dev/null; do sleep 60; done
    log "$cond: C5 $stage, rendering"
    nice -n 15 $PY -W ignore -m scripts.analysis.eftu_pooled_mbar.gallery --root $O/pairs_v6 --cond "$cond" \
      --out $O/gallery_v7 --workers 3 > "$O/logs/gallery_v7_${cond}_${stage}.log" 2>&1
    rc=$?
    log "$cond: render $stage exit $rc"
    nerr=$(grep -c "ERROR on" "$O/logs/gallery_v7_${cond}_${stage}.log")
    (( nerr > 0 )) && log "$cond: $nerr pairs failed to render; stage $stage stays due"
    if (( rc == 0 && nerr == 0 )); then
      $PY -c "import json,sys; p,c,s=sys.argv[1:]; d=json.load(open(p)); d.setdefault(c,[]).append(s); json.dump(d,open(p,'w'))" \
        "$STATE" "$cond" "$stage"
    fi
  done <<< "$due"
  sleep 1800
done
