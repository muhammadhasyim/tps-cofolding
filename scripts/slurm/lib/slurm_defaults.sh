#!/usr/bin/env bash
# Shared SLURM resource defaults for tps-cofolding paper production jobs.
# Source from submit helpers; override via environment before sbatch.

SLURM_ACCOUNT="${SLURM_ACCOUNT:-torch_pr_283_chemistry}"
SLURM_PARTITION="${SLURM_PARTITION:-a100_chemistry}"
SLURM_TRAIN_GRES="${SLURM_TRAIN_GRES:-gpu:a100:1}"
SLURM_TRAIN_CPUS="${SLURM_TRAIN_CPUS:-8}"
SLURM_TRAIN_MEM="${SLURM_TRAIN_MEM:-128G}"
SLURM_TRAIN_TIME="${SLURM_TRAIN_TIME:-24:00:00}"
SLURM_QOS="${SLURM_QOS:-gpu48}"
