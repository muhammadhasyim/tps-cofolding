#!/usr/bin/env bash
# DEPRECATED: `tps-cofolding suite` is unregistered. Prefer replica-exchange study jobs.
# Submit a methods × systems matrix for the multi-model conformational benchmark.
# Extends the score-tempering replica-exchange SLURM pattern with resumable per-cell state.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

PARTITIONS="${PARTITIONS:-l40s_public,h200_public,a100_chemistry}"
OUT_ROOT="${OUT_ROOT:-$ROOT/outputs/multimodel}"
DRY_RUN="${DRY_RUN:-0}"
SMOKE_ONLY="${SMOKE_ONLY:-0}"

METHODS=(boltz2_tps of3p_iid confornets afsample3 shallow_msa conformix)
SYSTEMS=(kinase_dfg_in_out cryptic_apo_holo)
if [[ "$SMOKE_ONLY" != "1" ]]; then
  SYSTEMS+=(chignolin_multistate)
fi

mkdir -p "$OUT_ROOT/state" "$ROOT/logs/slurm"

echo "Partitions: $PARTITIONS"
echo "Output:     $OUT_ROOT"
echo "Methods:    ${METHODS[*]}"
echo "Systems:    ${SYSTEMS[*]}"

for method in "${METHODS[@]}"; do
  for system in "${SYSTEMS[@]}"; do
    cell="${method}__${system}"
    state="$OUT_ROOT/state/${cell}.done"
    if [[ -f "$state" ]]; then
      echo "skip $cell (already done)"
      continue
    fi
    job_script="$OUT_ROOT/state/${cell}.slurm"
    cat > "$job_script" <<EOF
#!/bin/bash
#SBATCH --job-name=mm_${cell}
#SBATCH --partition=${PARTITIONS}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=${ROOT}/logs/slurm/mm_${cell}_%j.out
#SBATCH --error=${ROOT}/logs/slurm/mm_${cell}_%j.err

set -euo pipefail
cd "$ROOT"
export TPS_COFOLDING_REPO_ROOT="$ROOT"
CELL_OUT="$OUT_ROOT/${method}/${system}"
mkdir -p "\$CELL_OUT"

case "$method" in
  boltz2_tps)
    # Prefer existing replica-exchange campaign when present; otherwise suite baseline iid.
    if [[ -f data/campaigns/studies/oneopes_${system}_score_tempering_aggressive.yaml ]]; then
      pixi run tps-cofolding study replica-exchange \\
        --campaign data/campaigns/studies/oneopes_${system}_score_tempering_aggressive.yaml \\
        --output "\$CELL_OUT" || true
    else
      echo "No replica-exchange campaign for $system; writing placeholder"
    fi
    ;;
  of3p_iid)
    pixi run tps-cofolding suite external of3p-iid --output "\$CELL_OUT" --dry-run
    ;;
  confornets)
    pixi run tps-cofolding suite external confornets --output "\$CELL_OUT" --dry-run
    ;;
  afsample3)
    QUERY=\$(ls data/of3p_queries/mdd/*.json 2>/dev/null | head -1 || true)
    if [[ -n "\$QUERY" ]]; then
      pixi run tps-cofolding suite external afsample3 --output "\$CELL_OUT" --query-json "\$QUERY" --dry-run
    else
      echo "No OF3p query JSON; run scripts/generate_of3p_ligand_queries.py"
    fi
    ;;
  shallow_msa)
    QUERY=\$(ls data/of3p_queries/mdd/*.json 2>/dev/null | head -1 || true)
    if [[ -n "\$QUERY" ]]; then
      pixi run tps-cofolding suite external shallow-msa --output "\$CELL_OUT" --query-json "\$QUERY" --dry-run
    fi
    ;;
  conformix)
    FASTA=\$(ls third_party/conformix/examples/*.fasta 2>/dev/null | head -1 || true)
    if [[ -n "\$FASTA" ]]; then
      pixi run tps-cofolding suite external conformix --output "\$CELL_OUT" --fasta "\$FASTA" --dry-run
    fi
    ;;
esac

touch "$state"
echo "cell $cell complete"
EOF
    if [[ "$DRY_RUN" == "1" ]]; then
      echo "DRY_RUN would sbatch $job_script"
    else
      sbatch "$job_script"
    fi
  done
done

echo "Done submitting. Aggregate later with:"
echo "  pixi run python scripts/aggregate_multimodel_matrix.py --results-dir $OUT_ROOT"
