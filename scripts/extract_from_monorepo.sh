#!/usr/bin/env bash
# Extract standalone TPS + OPES FES sources from cofolding-boltzmann monorepo.
set -uo pipefail

MONOREPO="${MONOREPO:-/scratch/mh7373/cofolding-boltzmann}"
DEST="${DEST:-/scratch/mh7373/cofolding-boltzmann/tps-cofolding}"
SRC="${MONOREPO}/src/python/tps_cofolding"
PKG="${DEST}/src/tps_cofolding"

REPORT="${DEST}/extract_from_monorepo_report.txt"
: > "${REPORT}"
FAILURES=()
COPIED=()

log() { echo "$*" | tee -a "${REPORT}"; }

copy_file() {
  local rel="$1"
  local src_path="${SRC}/${rel}"
  local dest_path="${PKG}/${rel}"
  if [[ ! -f "${src_path}" ]]; then
    log "MISSING: ${rel}"
    FAILURES+=("${rel}")
    return 1
  fi
  mkdir -p "$(dirname "${dest_path}")"
  cp -p "${src_path}" "${dest_path}"
  COPIED+=("${dest_path}")
  log "OK file: ${rel}"
}

copy_file_from_monorepo() {
  local src_path="$1"
  local dest_path="$2"
  if [[ ! -f "${src_path}" ]]; then
    log "MISSING: ${src_path}"
    FAILURES+=("${src_path}")
    return 1
  fi
  mkdir -p "$(dirname "${dest_path}")"
  cp -p "${src_path}" "${dest_path}"
  COPIED+=("${dest_path}")
  log "OK file: ${src_path} -> ${dest_path}"
}

copy_dir_py_only() {
  local rel="$1"
  local src_path="${SRC}/${rel}"
  local dest_path="${PKG}/${rel}"
  if [[ ! -d "${src_path}" ]]; then
    log "MISSING DIR: ${rel}"
    FAILURES+=("${rel}/")
    return 1
  fi
  mkdir -p "${dest_path}"
  local f
  shopt -s nullglob
  for f in "${src_path}"/*.py; do
    cp -p "${f}" "${dest_path}/$(basename "${f}")"
    COPIED+=("${dest_path}/$(basename "${f}")")
    log "OK file: ${rel}/$(basename "${f}")"
  done
  shopt -u nullglob
}

copy_tps_dir_skip_controller_kernel() {
  local rel="evaluation/tps"
  local src_path="${SRC}/${rel}"
  local dest_path="${PKG}/${rel}"
  mkdir -p "${dest_path}"
  local f
  for f in "${src_path}"/*.py; do
    [[ "$(basename "${f}")" == "controller_kernel.py" ]] && continue
    cp -p "${f}" "${dest_path}/$(basename "${f}")"
    COPIED+=("${dest_path}/$(basename "${f}")")
    log "OK file: ${rel}/$(basename "${f}")"
  done
}

copy_script() {
  local name="$1"
  copy_file_from_monorepo "${MONOREPO}/scripts/${name}" "${DEST}/scripts/${name}"
}

copy_data_path() {
  local rel="$1"
  local src_path="${MONOREPO}/data/${rel}"
  local dest_path="${DEST}/data/${rel}"
  if [[ -f "${src_path}" ]]; then
    mkdir -p "$(dirname "${dest_path}")"
    cp -p "${src_path}" "${dest_path}"
    COPIED+=("${dest_path}")
    log "OK data file: data/${rel}"
  elif [[ -d "${src_path}" ]]; then
    mkdir -p "${dest_path}"
    cp -rp "${src_path}/." "${dest_path}/"
    COPIED+=("${dest_path}/ (tree)")
    log "OK data dir: data/${rel}"
  else
    log "MISSING data: data/${rel}"
    FAILURES+=("data/${rel}")
  fi
}

copy_test() {
  local name="$1"
  copy_file_from_monorepo "${MONOREPO}/tests/${name}" "${DEST}/tests/${name}"
}

log "=== extract_from_monorepo.sh ==="
log "MONOREPO=${MONOREPO}"
log "DEST=${DEST}"
log ""

# Package root
copy_file "__init__.py"

# 1. evaluation/tps/* except controller_kernel.py
copy_tps_dir_skip_controller_kernel

# evaluation/tps_runner.py (TPS eval entry used by scripts)
copy_file "evaluation/tps_runner.py"

# 2. physics/bias
copy_file "physics/__init__.py"
copy_file "physics/bias/__init__.py"
copy_file "physics/bias/opes_gpu.py"
copy_dir_py_only "physics/bias/opes_postprocess"

# 3. backends/boltz
BOLTZ_FILES=(
  "__init__.py"
  "inference.py"
  "gpu_core.py"
  "cache_paths.py"
  "cache_topology.py"
  "boltz_prep_validation.py"
  "cv_factory.py"
  "boltz2_trunk.py"
  "boltz2_lora.py"
  "utils.py"
  "network_kwargs.py"
  "constants.py"
  "states.py"
  "reactivity.py"
  "cv_pose.py"
  "prep_disk_cache.py"
  "collective_variables.py"
  "cv_geometric.py"
  "all_atom_batch.py"
  "all_atom_checkpoint.py"
  "checkpointing.py"
  "session.py"
  "snapshot.py"
  "tps_checkpoint.py"
  "bridge.py"
  "edm_sampler.py"
)
for bf in "${BOLTZ_FILES[@]}"; do
  copy_file "backends/boltz/${bf}" || true
done
copy_file "backends/__init__.py"

# 4. core
CORE_FILES=(
  "bridge.py"
  "controller.py"
  "factory.py"
  "boltz_interface.py"
  "preconditioning.py"
  "__init__.py"
)
for cf in "${CORE_FILES[@]}"; do
  copy_file "core/${cf}" || true
done
copy_file "core/inference/__init__.py"
copy_file "core/inference/edm_sampler.py"
copy_file "core/inference/adjoint_rollout_factory.py"
# adjoint_session -> boltz_eval_session (later refactor)
if [[ -f "${SRC}/core/inference/adjoint_session.py" ]]; then
  mkdir -p "${PKG}/core/inference"
  cp -p "${SRC}/core/inference/adjoint_session.py" "${PKG}/core/inference/boltz_eval_session.py"
  COPIED+=("${PKG}/core/inference/boltz_eval_session.py")
  log "OK file: core/inference/adjoint_session.py -> boltz_eval_session.py"
else
  log "MISSING: core/inference/adjoint_session.py"
  FAILURES+=("core/inference/adjoint_session.py")
fi

# 5. config
copy_file "config/__init__.py"
copy_file "config/yaml_config.py"
copy_file "config/boltz_all_atom.py"
copy_file "config/cache_paths.py"

# 6. evaluation (FES stack)
EVAL_FILES=(
  "__init__.py"
  "gb99dms_fes.py"
  "mdd_fes.py"
  "fes_smoothing.py"
  "fes_histogram.py"
  "asbs_sampler_evaluator.py"
  "distribution_metrics.py"
)
for ef in "${EVAL_FILES[@]}"; do
  copy_file "evaluation/${ef}" || true
done

# 7. data
DATA_FILES=(
  "__init__.py"
  "gb99dms_catalog.py"
  "mdd_catalog.py"
  "pool_cv_config.py"
  "md_boltz_align.py"
  "gb99dms_build_caches.py"
  "torchmd_build_caches.py"
  "mdd_build_caches.py"
  "gb99dms_manifest.py"
  "mdd_manifest.py"
)
for df in "${DATA_FILES[@]}"; do
  copy_file "data/${df}" || true
done
PREP_FILES=(
  "__init__.py"
  "download.py"
  "download_rcsb.py"
  "download_torchmd.py"
  "engine.py"
  "build_caches.py"
  "boltz_yaml_writer.py"
  "prep_common.py"
  "pool_spec.py"
  "structure_backends.py"
  "gb99dms_build_caches.py"
  "torchmd_build_caches.py"
  "export_yaml_gb99dms.py"
  "export_yaml.py"
  "build_msa.py"
  "msa_backends.py"
)
for pf in "${PREP_FILES[@]}"; do
  copy_file "data/prep/${pf}" || true
done

# io + workflows needed by evaluation / boltz inference
IO_FILES=(
  "__init__.py"
  "boltz_npz_export.py"
  "ligand_h_inventory.py"
  "all_atom_topology.py"
)
for iof in "${IO_FILES[@]}"; do
  copy_file "io/${iof}" || true
done
copy_file "workflows/__init__.py"
copy_file "workflows/viz/__init__.py"
copy_file "workflows/viz/opes_fes.py"

# 8. utils (common imports)
UTIL_FILES=(
  "__init__.py"
  "random_seeds.py"
  "runtime_env.py"
  "compute_device.py"
  "device_transfer.py"
  "tensor_io.py"
  "cuda_linalg.py"
  "einsum.py"
)
for uf in "${UTIL_FILES[@]}"; do
  copy_file "utils/${uf}" || true
done

# 9. training/shared/atom_mask + minimal training deps (no rollout / bm_checkpoint)
copy_file "training/__init__.py"
copy_file "training/shared/__init__.py"
copy_file "training/shared/atom_mask.py"
TRAIN_MIN=(
  "adapter_types.py"
  "adjoint_symmetry.py"
  "bm_target_pdb.py"
  "bm_target_pool.py"
  "denoiser_distillation.py"
  "asbs_rollout_steps.py"
  "energy_safety.py"
  "bms_precond_stats.py"
)
for tf in "${TRAIN_MIN[@]}"; do
  copy_file "training/${tf}" || true
done

# models registry (inference / factory)
copy_file "models/__init__.py"
copy_file "models/registry.py"

# compat (optional sdp)
copy_file "compat/__init__.py"
copy_file "compat/sdp_backends.py"

# 10. scripts
SCRIPT_NAMES=(
  "estimate_gb99dms_fes.py"
  "estimate_mdd_fes.py"
  "eval_gb99dms_tps_fes.py"
  "eval_mdd_tps_fes.py"
  "precompute_gb99dms_ref_cvs.py"
  "precompute_mdd_ref_cvs.py"
  "build_gb99dms_target_caches.py"
  "download_gb99dms_zenodo.sh"
  "download_mdd_zenodo.sh"
  "download_torchmd_protein_thermodynamics.py"
  "regen_gb99dms_tps_fes_plots.py"
  "regen_mdd_tps_fes_plots.py"
  "opes_fes_from_state.py"
  "plot_opes_fes_from_checkpoint.py"
)
for sn in "${SCRIPT_NAMES[@]}"; do
  copy_script "${sn}" || true
done

# 11–14. data assets, docs
copy_data_path "boltz_yamls/gb99dms"
copy_data_path "boltz_yamls/mdd"
copy_data_path "boltz_yamls/torchmd"
copy_data_path "campaigns/eval"
copy_data_path "torchmd_protein_thermodynamics/url_manifest.json"
copy_file_from_monorepo "${MONOREPO}/docs/opes_postprocessing.md" "${DEST}/docs/opes_postprocessing.md"

# 15. tests (TPS / OPES / FES plan)
TEST_NAMES=(
  "test_eval_gb99dms_tps_fes_cli.py"
  "test_eval_mdd_tps_fes_cli.py"
  "test_fes_smoothing.py"
  "test_gb99dms_fes.py"
  "test_gb99dms_model_fes.py"
  "test_mdd_fes.py"
  "test_opes_fes_state.py"
  "test_physics_asbs_opes.py"
  "test_physics_opes_cv.py"
  "test_tps_fes_runner.py"
  "test_tps_girsanov_reweight.py"
  "test_tps_kernel_protocol.py"
  "test_tps_loop.py"
  "test_weighted_fes.py"
)
for tn in "${TEST_NAMES[@]}"; do
  copy_test "${tn}" || true
done

# Patch evaluation/tps/__init__.py: drop controller_kernel exports
TPS_INIT="${PKG}/evaluation/tps/__init__.py"
if [[ -f "${TPS_INIT}" ]]; then
  sed -i     -e '/from tps_cofolding.evaluation.tps.controller_kernel import/,/)/d'     -e '/from tps_cofolding.evaluation.tps.controller_kernel import/,/)/d'     -e '/ControllerKappaHeunKernel/d'     -e '/tps_path_from_am_sde/d'     "${TPS_INIT}" 2>/dev/null || true
  log "PATCHED: evaluation/tps/__init__.py (removed controller_kernel)"
fi

# Rename package references: tps_cofolding -> tps_cofolding
log ""
log "=== sed tps_cofolding -> tps_cofolding ==="
while IFS= read -r -d '' f; do
  if file -b --mime-type "${f}" | grep -qE '^(text/|application/(json|xml|x-yaml))'; then
    sed -i 's/tps_cofolding/tps_cofolding/g' "${f}"
  elif [[ "${f}" == *.py || "${f}" == *.sh || "${f}" == *.md || "${f}" == *.yaml || "${f}" == *.yml || "${f}" == *.toml || "${f}" == *.cfg || "${f}" == *.ini ]]; then
    sed -i 's/tps_cofolding/tps_cofolding/g' "${f}"
  fi
done < <(find "${DEST}" -type f ! -path '*/.git/*' -print0)

log ""
log "=== src/tps_cofolding file listing ==="
find "${PKG}" -type f | sort | tee -a "${REPORT}"

log ""
log "=== SUMMARY ==="
log "Copied entries: ${#COPIED[@]}"
log "Failures: ${#FAILURES[@]}"
if ((${#FAILURES[@]} > 0)); then
  log "Failure list:"
  printf '  %s\n' "${FAILURES[@]}" | tee -a "${REPORT}"
fi

exit 0
