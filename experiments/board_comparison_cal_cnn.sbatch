#!/bin/bash
#SBATCH --job-name=board_comparison_cal_cnn
#SBATCH --partition=gpu-2xA100,gpu-1xA100       # whichever has a free GPU first
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-11
#SBATCH --output=/hpchome/axels22/logs/%x_%A_%a.out   # must match LOG_DIR in config.sh; the dir must exist
# 6x6 board comparison with CAL, CNN only: BC1 / BC2 (herding / k-center) + BCCALCH02 / BCCALCK02 (50% start, rest by CAL from the
# penultimate layer), seeds 42,43,44 -> 4 rows x 3 seeds = 12 array tasks, one (row, seed) each; the mapping is printed at the top of
# every log. Writes next to the Residual rows: data/board_comparison_cal/bt6x6_fens/results/<id>[.s<seed>].csv, uses the cached
# board_comparison orders.
# Submit from the hpc-scripts dir: sbatch experiments/board_comparison_cal_cnn.sbatch
#   random-subset baseline (3 tasks): LOKA_EXPERIMENTS=BCRANDC sbatch --array=0-2 experiments/board_comparison_cal_cnn.sbatch
#   rerun some tasks: sbatch --array=4,7 experiments/board_comparison_cal_cnn.sbatch   (finished CSVs are skipped anyway)
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source config.sh
source "$VENV_DIR/bin/activate"

export TQDM_MININTERVAL=10  # progress update at most every 10 s
export LOKA_EXPERIMENTS="${LOKA_EXPERIMENTS:-BC1,BC2,BCCALCH02,BCCALCK02}"   # default: the 12-task set
export LOKA_SEEDS="42,43,44"

echo "job $SLURM_JOB_ID (array $SLURM_ARRAY_JOB_ID task ${SLURM_ARRAY_TASK_ID:-none}) on $(hostname), LOKA_ROOT=$LOKA_ROOT, LOKA_EXPERIMENTS=$LOKA_EXPERIMENTS, LOKA_SEEDS=$LOKA_SEEDS, LOKA_FORCE=${LOKA_FORCE:-0}"
nvidia-smi

python experiments/board_comparison_cal.py
