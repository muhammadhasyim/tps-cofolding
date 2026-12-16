# The command line

`tps-cofolding` has five commands. `tps-cofolding COMMAND --help` prints the same options as below.

## `tps-cofolding run CAMPAIGN --output DIR --rounds N`

Runs a campaign: samples until round `N` into the run folder `DIR`, writing checkpoints as the campaign says. A run
started again on the same folder resumes from its newest valid checkpoint and continues to round `N`.

| Option | Meaning |
|---|---|
| `CAMPAIGN` | the campaign YAML ([campaign.md](campaign.md)) |
| `--output`, `-o DIR` | the run folder, created if absent ([outputs.md](outputs.md)) |
| `--rounds`, `-n N` | the round to reach; a resumed run continues to it |
| `--seed S` | the master random-number seed; default `study.seed` of the campaign. A resumed run must use the seed it was started with |
| `--walkers-per-call`, `--walkers W` | walkers evaluated in one model call (148 in the paper's cells); sets `TPS_CROSS_REPLICA_SHOOT_BATCH` and, unless already set, `TPS_COMPILE_BATCH_PAD`. The walkers of each replica are set in the campaign (`replicas.configs[].n_walkers`) |
| `--resume auto\|required\|never` | `auto` resumes when a checkpoint exists, `required` fails without one, `never` fails with one; default `study.checkpoint.resume` |
| `--resume-from GEN` | resume from this checkpoint generation folder |
| `--device D` | torch device; `auto` (default) is `cuda:0` when CUDA is available, else `cpu` |
| `--root R` | folder that relative paths (the campaign, the files it names, the output) are taken against first; without it they are looked for in the working directory, then beside the campaign file, and outputs go under the working directory |
| `--boltz-cache F` | folder of the Boltz-2 weights and CCD molecules; sets `BOLTZ_CACHE` |
| `--checkpoint-interval K` | checkpoint every `K` rounds; default `study.checkpoint.interval_rounds` |
| `--checkpoint-keep-last K` | checkpoint generations kept; default `study.checkpoint.keep_last` |
| `--structure-dump-interval K` | write the structures of all walkers every `K` rounds; default `study.structure_dump.interval_rounds` |
| `--dry-run` | check the campaign, print the replica layout, sample nothing; runs on the CPU without the model |

`SIGUSR1` makes a run write a checkpoint after the round in flight and stop; `SIGTERM` and `SIGINT` make it write a
checkpoint at the end of the current round and exit (code 130). `reproduce/launch/submit.sh` uses the first to
stop a Slurm job before its time limit.

**Environment.**

| Variable | Meaning |
|---|---|
| `BOLTZ_CACHE` | folder of the Boltz-2 weights (`boltz2_conf.ckpt`, `mols/`); default `~/.boltz` |
| `TPS_CROSS_REPLICA_SHOOT_BATCH` | walkers per model call (default 8); `--walkers-per-call` sets it |
| `TPS_COMPILE_BATCH_PAD` | batch size the compiled denoiser is padded to (static shapes for CUDA graphs); `--walkers-per-call` sets it |
| `TPS_COMPILE_BATCH_BUCKETS` | number of compiled batch sizes below the pad (default 4) |
| `TPS_COMPILE_BATCH_BUCKET_SPACING` | spacing of compiled batch sizes up to the pad: `halving` (default) or `linear` |
| `TPS_CONFIDENCE_AUTOCAST` | autocast dtype for the Boltz-2 confidence head: `bf16` (CUDA default when supported), `fp16` or `none` |
| `TPS_POCKET_PLDDT_CONFIDENCE_CHUNK` | maximum poses per `ConfidenceModule` forward batch (default 8) |
| `TPS_ASYNC_CHECKPOINT` | `1` writes checkpoints in a background thread |
| `TPS_STREAM_PREFETCH` | `0` turns off the side-stream preparation of the next chunk of walkers (on by default with CUDA) |
| `TPS_PHASE_TIMING`, `TPS_PHASE_TIMING_PATH` | `1` and a file: per-round timings of the phases of a round, as JSON lines |
| `TPS_AMARO_CKPT` | the AMARO weights file, for the `amaro_*` collective variables (the campaign key `study.amaro.checkpoint` does the same) |

The paper's runs set `OMP_NUM_THREADS=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`,
`TPS_COMPILE_BATCH_BUCKETS=4` and `TPS_ASYNC_CHECKPOINT=1` (`reproduce/launch/run_cell.sh`).

## `tps-cofolding analyze RUN_DIR CAMPAIGN`

Weights the stored samples of a run back to the unbiased model and computes the landscape on the campaign's plane
(the first two names of `study.fes.cv_names`, else of `study.fes.dump_cvs`). Writes `landscape.npz` (the landscape
`F = -ln(p / p_max)` with its bin edges, the kept samples on the plane and their log-weights) and `summary.json`
(kind of run, estimator, sample counts, effective sample size, axes).

| Option | Meaning |
|---|---|
| `RUN_DIR` | the run folder (the `--output` of `run`) |
| `CAMPAIGN` | the campaign the run was started from |
| `--output`, `-o F` | folder of the two files; default `RUN_DIR/analysis` |
| `--estimator E` | `paper` (default: uniform weights for independent generation, epoch MBAR for an OPES run, self-normalised importance sampling on the untempered replica of a composite run), `uniform`, `snis` or `epoch_mbar` |
| `--burnin X` | fraction of each replica's samples dropped, by round; default `study.fes.burnin_fraction` of the campaign, else 0.4 |
| `--bins B` | bins per axis (default 88) |
| `--root R` | as for `run` |

## `tps-cofolding score SOURCE YAML`

Scores a run folder (`tps_terminal_ensemble.npz`) or an explicit coordinate `.npz` archive with the Boltz-2
confidence head (`boltz2_conf.ckpt`), and optionally with the pose-conditioned binding affinity head
(`boltz2_aff.ckpt`), trunk distogram and `(s, z)` embeddings, pLDDT-annotated mmCIF exports, and analytical
stereochemical and VdW overlap potentials.

| Option | Meaning |
|---|---|
| `SOURCE` | a run folder containing `tps_terminal_ensemble.npz`, or a coordinate `.npz` file with `coords` |
| `YAML` | the campaign YAML or a standalone Boltz-2 input YAML |
| `--output`, `-o DIR` | output folder; default `SOURCE/boltz_scores` |
| `--batch-size B` | poses per `ConfidenceModule` forward call (default 8) |
| `--max-frames M` | cap total scored poses |
| `--stride K` | subsample every `K`-th pose (default 1) |
| `--full-pae`, `--full-pde` | store full pairwise PAE and PDE matrices in `confidence.npz` |
| `--affinity` | evaluate pose-conditioned binding affinity (`log10(IC50 / uM)`, `pIC50`, `Delta G`, binder probability, and ensemble-reweighted affinity) using `boltz2_aff.ckpt` |
| `--binder-chain C` | ligand chain ID or name for `--affinity` (auto-detected when omitted) |
| `--affinity-mw-correction` | apply Boltz-2 molecular-weight linear calibration to `affinity_pred_value` |
| `--affinity-checkpoint P` | explicit `boltz2_aff.ckpt` path; default `BOLTZ_CACHE/boltz2_aff.ckpt` |
| `--distogram` | export decoded trunk distogram probabilities, expected token distances, and contact probabilities to `distogram.npz` |
| `--embeddings` | export trunk `(s, z)` embeddings to `embeddings.npz` |
| `--potentials` | evaluate Boltz-2 analytical VdW overlap and stereochemical geometry violation potentials to `potentials.npz` |
| `--write-mmcif-top K` | write the top `K` poses ranked by `confidence_score` as pLDDT-annotated `.cif` files under `structures/` |
| `--method M` | override Boltz-2 experimental method conditioning (for example `x-ray diffraction` or `md`) |
| `--device D`, `--boltz-cache F`, `--root R` | as for `run` |

## `tps-cofolding fetch`

Downloads the data files of the paper's reproduction listed in `reproduce/data/index.jsonl`, checking each against
its size and SHA-256. Partial downloads resume, and an entry that names one member of a tar shard is read by byte range. A file
already in place is kept when it agrees with the index and is replaced only with `--force`. Run it from the
repository root (or give `--root`). [reproduce/README.md](../reproduce/README.md) describes the sources.

| Option | Meaning |
|---|---|
| `--cells C` | the files of cells, by `case/target/method`, `target/method` or `target` (globs allowed); repeatable |
| `--case C` | every file the cells of a case need (`matrix`, `p38_two_site`, `eftu_inputs`, `runs_n_poses`, `activation`) |
| `--for CMD` | every file an analysis command needs, e.g. `landscapes` or `landscapes:analyze` |
| `--tier T` | keep only entries of a tier: `data` (run inputs, references, weights), `product` (analysis products) or `run_output` |
| `--all` | every entry of the index |
| `--dry-run`, `-v` | list what would be fetched and its size (one line per file with `-v`) |
| `--force` | replace files whose checksum differs from the index |
| `--accept-licence` | also fetch files with their own terms (the AMARO weights, CC BY-NC-ND 4.0) |
| `--no-hub` | plain HTTPS even when `huggingface_hub` is installed |
| `--index`, `--root` | the index, and the repository root its paths are relative to |
| `--analysis`, `--runs` | roots of the analysis products and of the run outputs; default `TPS_PAPER_ANALYSIS` and `TPS_PAPER_RUNS`, else `reproduce/data/analysis` and `reproduce/data/runs` |
| `--boltz-cache`, `--amaro-dir` | folders of the Boltz-2 and AMARO weights |

## `tps-cofolding doctor`

Prints the versions of Python, the package and its dependencies, which extras are installed, whether CUDA is
visible, and where the Boltz-2 and AMARO weights are looked for. It exits with a non-zero code only when the
sampler cannot run at all (a core dependency missing or too old).
