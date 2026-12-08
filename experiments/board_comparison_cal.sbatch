#!/bin/bash
#SBATCH --job-name=board_comparison_cal
#SBATCH --partition=gpu-2xA100,gpu-1xA100       # whichever has a free GPU first
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-29
#SBATCH --output=/hpchome/axels22/logs/%x_%A_%a.out   # must match LOG_DIR in config.sh; the dir must exist
# 6x6 board comparison with CAL, Residual only: BC3 / BC4 (herding / k-center) + BCCALR{H,K}01-04 (CAL from the penultimate layer, as
# batch_cal), seeds 42,43,44 -> 10 rows x 3 seeds = 30 array tasks, one (row, seed) each; the mapping is printed at the top of every log.
# Uses the cached orders of board_comparison (data/board_comparison/bt6x6_fens/orders). Needs loka >= 2afdd5e (board_size, CAL_scores).
# Submit from the hpc-scripts dir: sbatch experiments/board_comparison_cal.sbatch
#   at most 8 GPUs at once:   sbatch --array=0-29%8 experiments/board_comparison_cal.sbatch
#   rerun some tasks:         sbatch --array=4,17 experiments/board_comparison_cal.sbatch   (finished CSVs are skipped anyway)
#   a subset of rows:         LOKA_EXPERIMENTS="BCCALRH0?" sbatch --array=0-11 experiments/board_comparison_cal.sbatch   (4 rows x 3 seeds)
#   quick pipeline check (2 epochs, own data dir): LOKA_SMOKE=1 LOKA_EXPERIMENTS="BC3,BCCALRH01" sbatch --array=0-5 experiments/board_comparison_cal.sbatch
# (sbatch passes the environment on; do not use --export for these, it splits values on commas)
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source config.sh
source "$VENV_DIR/bin/activate"

export TQDM_MININTERVAL=10  # progress update at most every 10 s

echo "job $SLURM_JOB_ID (array $SLURM_ARRAY_JOB_ID task ${SLURM_ARRAY_TASK_ID:-none}) on $(hostname), LOKA_ROOT=$LOKA_ROOT, LOKA_EXPERIMENTS=${LOKA_EXPERIMENTS:-*}, LOKA_SEEDS=${LOKA_SEEDS:-42,43,44}, LOKA_FORCE=${LOKA_FORCE:-0}"
nvidia-smi

python experiments/board_comparison_cal.py
