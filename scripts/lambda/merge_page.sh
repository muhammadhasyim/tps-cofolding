#!/usr/bin/env bash
# Wrapper so the headless session needs exactly one allowed command.
cd /scratch/mh7373/tps-cofolding/.claude/worktrees/score-tempering-v2 || exit 1
exec env PYTHONPATH=src:. /scratch/mh7373/tps-cofolding/.pixi/envs/default/bin/python scripts/lambda/merge_page.py "$@"
