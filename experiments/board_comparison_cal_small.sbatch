#!/bin/bash
#SBATCH --job-name=board_comparison_cal_small
#SBATCH --partition=gpu-2xA100,gpu-1xA100       # whichever has a free GPU first
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-14
#SBATCH --output=/hpchome/axels22/logs/%x_%A_%a.out   # must match LOG_DIR in config.sh; the dir must exist
# 6x6 small-budget sweep, CNN only: training subsets 0.01% .. 1% of E (10 linear splits, ~440 .. 44k states), 100 epochs.
# Rows: BCRANDC (uniform random), BC1 / BC2 (herding / k-center), BCCALCH02 / BCCALCK02 (50% start, rest by CAL in 20 rounds), seeds 42,43,44
# -> 5 rows x 3 seeds = 15 array tasks, one (row, seed) each; the mapping is printed at the top of every log.
#   CAL tasks only (BCCALCH02 / BCCALCK02 x 3 seeds): sbatch --array=3,4,8,9,13,14 experiments/board_comparison_cal_small.sbatch
# Writes data/board_comparison_cal_small_r20/bt6x6_fens/results/<id>[.s<seed>].csv; uses the cached board_comparison orders (their prefix).
# Submit from the hpc-scripts dir: sbatch experiments/board_comparison_cal_small.sbatch
#   rerun some tasks: sbatch --array=4,7 experiments/board_comparison_cal_small.sbatch   (finished CSVs are skipped anyway)
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source config.sh
source "$VENV_DIR/bin/activate"

export TQDM_MININTERVAL=10  # progress update at most every 10 s
export LOKA_EXPERIMENTS="BCRANDC,BC1,BC2,BCCALCH02,BCCALCK02"
export LOKA_SEEDS="42,43,44"
export LOKA_START=0.0001 LOKA_END=0.01 LOKA_EPOCHS=100
export LOKA_CAL_ROUNDS=20
export LOKA_OUT=board_comparison_cal_small_r20   # 20 CAL rounds; the earlier 5-round results stay in data/board_comparison_cal_small

echo "job $SLURM_JOB_ID (array $SLURM_ARRAY_JOB_ID task ${SLURM_ARRAY_TASK_ID:-none}) on $(hostname), LOKA_ROOT=$LOKA_ROOT, LOKA_EXPERIMENTS=$LOKA_EXPERIMENTS, sizes $LOKA_START..$LOKA_END of E, $LOKA_EPOCHS epochs, CAL $LOKA_CAL_ROUNDS rounds, -> data/$LOKA_OUT"
nvidia-smi

python experiments/board_comparison_cal.py
