# T-404-LOKA-hpc-scripts

Slurm jobs for the M1 experiments. Each experiment is a plain Python script
(ported from the notebooks in `T-404-LOKA-code/experiments/M1/`) plus a `.sbatch` file to submit it.

```
config.sh            # input/output locations, sourced by every job
setup_env.sh         # optional: install requirements into an existing .venv
experiments/
  order_positions_25p.py   + .sbatch   # herding / k-center on positions, 25%  -> data/ordered-data/*.txt
  order_embeddings_10p.py  + .sbatch   # same methods x 3 embeddings, 10%      -> data/ordered-data/embeddings/*.txt
  train_mse_all.py         + .sbatch   # CNN on 1%..10% prefixes, MSE on E     -> data/ordered-data/results/mse_all/*.csv
  train_mse_forgetting.py  + .sbatch   # same, o.txt ordered by forgetting count -> data/ordered-data/results/mse_all/forgetting.csv
  train_mse_herding_forgetting.py + .sbatch # herding epochs, then forgetting epochs -> data/forgetting_counts/herding_and_forgetting/*.csv
  aggregate.py             + .sbatch   # comparison plots                      -> data/plots/*.png
  forgetting_counts.py     + .sbatch   # forgetting events per state of E      -> data/forgetting_counts/forgetting_e.txt
  partial_forgettable.py   + .sbatch   # CNN on herding subsets w/ x% forgettable -> data/partial_forgettable/<source>/ (results/*.csv, forgetting_counts.txt, herding_order.txt; the last two are reused if present)
  batch_nov15.py           + .sbatch   # experiment_plan.xlsx: ECH/ECK x 5 embeddings x CNN/Residual, +.AE bottleneck variants; records train_mse and mse (E) -> data/batch_nov15/<source>/ (results/<id>.csv, orders/, codes/)
  board_comparison.py      + .sbatch   # 6x6 board (bt6x6_fens.txt): herding / k-center x CNN / Residual (BC1-BC4), position only; records train_mse and mse (E) -> data/board_comparison/<source>/ (results/<id>.csv, orders/)
  board_comparison_cal.py  + .sbatch   # 6x6, Residual only: BC3 / BC4 + BCCALR{H,K}01-04 (CAL from the penultimate layer as batch_cal), seeds 42,43,44; Slurm array 0-29, one (row, seed) per task; reuses the board_comparison orders -> data/board_comparison_cal/<source>/results/<id>[.s<seed>].csv
  resnet_size.py           + .sbatch   # o.txt (5x5): ResNet with 1-4 extra residual blocks, herding (RSZH01-04) / k-center (RSZK01-04), position only -> data/resnet_size/o/ (results/<id>.csv, orders/); LOKA_SMOKE=1 uses 100k states
  batch_forgetting.py      + .sbatch   # FGCH/FGCK/FGRH/FGRK 01-06 (+ FGCH02R/04R/06R random controls): o.txt, a share p = 5..50% of each subset is the highest-forgetting-count states, the rest from the cached herding / k-center order; records train_mse and mse (E) -> data/batch_forgetting/o/ (results/<id>.csv, orders/). Needs data/forgetting_counts/forgetting_o.txt and the batch_nov15 orders
  batch_cal.py             + .sbatch   # CALCH/CALCK/CALRH/CALRK 01-04 (+ CALCH01-04R / CALCK01-04R random-pool controls): o.txt, herding / k-center prefix of 35-80% of each budget, the rest acquired with CAL from the penultimate layer over the whole pool (LOKA_CAL_ROUNDS, default 5); final model trained like the ECH rows -> data/batch_cal/o/ (results/<id>.csv incl. acquired_hard_share). Needs loka >= 2afdd5e and the batch_nov15 orders
  error_analysis.py        + .sbatch   # where does the error on E sit? CNN / Residual trained on herding 10% of o.txt, error per state binned by forgetting count (needs data/forgetting_counts/forgetting_o.txt) -> data/error_analysis/o/ (summary.csv, bins.csv, gain_curve.csv); LOKA_CAL=1 adds cal_summary.csv / cal_gain_curve.csv (label-free CAL score vs the hard states)
  ae_diagnostics.py        + .sbatch   # why are the .AE rows weak? kNN on codes, dead dims, standardized codes, order-on-codes ablation; reads batch_nov15 codes/orders -> data/batch_nov15/<source>/diagnostics/diagnostics.csv
  common.py                            # shared helpers: mse(), LOKA_FORCE, embeddings, cached orders, autoencoder, 1D models
  cal_herding_kcenter.py   + .sbatch   # CAL active learning inside herding / k-center prefixes -> data/cal_herding_kcenter/<source>/ (results/*.csv, *_order.txt; orders reused if present)
```

## Setup (once, on the login node)

Layout on the cluster (`PROJECT_ROOT` in `config.sh`):
```
/hpchome/axels22/.venv                  # venv with loka + torch installed (see below)
/hpchome/axels22/requirements.txt       # copy of T-404-LOKA-code/requirements.txt, read by setup_env.sh
/hpchome/axels22/data/game_states/o.txt # copy the data over (scp/rsync); e.txt next to it for LOKA_SOURCE=e
/hpchome/axels22/logs/                  # Slurm logs (absolute path in every .sbatch)
```
Results, orders and reports are written under `/hpchome/axels22/data/` and `/hpchome/axels22/reports/`.

Jobs run on `gpu-1xA100` (2-day limit); `gpu-8xA100` allows up to 4 days.
If `PROJECT_ROOT` changes, update the `--output=` path in the `.sbatch` files too (`#SBATCH` lines can't read variables).

### The `loka` package on the cluster

The scripts import `loka` from `T-404-LOKA-code`, which `requirements.txt` pins to a git commit
(`-e git+ssh://...T-404-LOKA-code.git@<commit>#egg=loka`). The cluster only sees code at that commit, so
**whenever the scripts need newer `loka` code, bump the pin and reinstall**:
```
# on your machine: push T-404-LOKA-code, then in its requirements.txt set the new commit, copy it to the cluster
scp requirements.txt <cluster>:/hpchome/axels22/requirements.txt
# on the login node
bash setup_env.sh        # uv pip install -r requirements.txt into .venv
```
`batch_nov15` needs `loka` from branch `m2`, commit `6881ca1` or later (`BreakthroughResNet`, `AutoEncoder`,
`N_BOARD_FEATURES`, `with_clear_lane`). The older pin `b814777` does not have them, and the job fails on import.

`board_comparison` (6x6 board) needs `loka` from branch `m2`, commit `068182e` or later (`board_size` in `BreakthroughCNN` /
`BreakthroughResNet`; the 5x5 behaviour is unchanged). `error_analysis` with `LOKA_CAL=1` needs `2afdd5e` or later (`CAL_scores`).
The pin line in `requirements.txt` that covers all of them is:
```
-e git+ssh://git@github.com/axelbjarkar/T-404-LOKA-code.git@2afdd5ef64a8a30e9fd0b4c426da05151c192c2f#egg=loka
```
and the data goes in `/hpchome/axels22/data/game_states/bt6x6_fens.txt` (4.4M states, 211 MB; scp the unzipped file).

Before a long run, check the install inside the venv:
`python -c "from loka.models import BreakthroughResNet, AutoEncoder; from loka.embeddings import with_clear_lane"`.
`check_env.sbatch` only exercises the older experiments, not `batch_nov15`. For that, run a quick pipeline check
(2 epochs, 2 splits, writes to `data/batch_nov15_smoke/`, so it never blocks the real results):
`LOKA_SMOKE=1 LOKA_EXPERIMENTS="ECH1,ECK4.AE" sbatch experiments/batch_nov15.sbatch`
and for the 6x6 job `LOKA_SMOKE=1 LOKA_EXPERIMENTS="BC1,BC4" sbatch experiments/board_comparison.sbatch` (writes to `data/board_comparison_smoke/`).

## Running

From the dir that holds `config.sh` and `experiments/`:
```
mkdir -p /hpchome/axels22/logs
sbatch experiments/order_positions_25p.sbatch
sbatch experiments/order_embeddings_10p.sbatch
sbatch experiments/train_mse_all.sbatch     # after both order jobs
sbatch experiments/aggregate.sbatch         # after training
sbatch experiments/forgetting_counts.sbatch # independent; needs data/game_states/e.txt
sbatch experiments/train_mse_herding_forgetting.sbatch   # needs herding_25p.txt and forgetting_o.txt
sbatch experiments/partial_forgettable.sbatch # computes forgetting counts + herding order, or reuses the saved ones
sbatch experiments/cal_herding_kcenter.sbatch # computes herding / k-center orders (or reuses saved), then CAL on each
```

`partial_forgettable` and `cal_herding_kcenter` default to `o.txt`; run on `e.txt` with
`sbatch --export=ALL,LOKA_SOURCE=e experiments/<job>.sbatch` (outputs go to a per-source folder).

`batch_nov15` runs all 40 experiments (ECH1-10, ECK1-10, each also `.AE`). Orders and autoencoder codes are computed once and cached;
`LOKA_FORCE=1` recomputes them and the results. Pick experiments with `LOKA_EXPERIMENTS` (comma separated, wildcards):
`LOKA_EXPERIMENTS="ECH*,ECK3.AE" LOKA_FORCE=1 sbatch experiments/batch_nov15.sbatch`
(set variables in front of `sbatch`; `--export` splits values on commas)

Or chain them so each step waits for the previous one:
```
a=$(sbatch --parsable experiments/order_positions_25p.sbatch)
b=$(sbatch --parsable experiments/order_embeddings_10p.sbatch)
c=$(sbatch --parsable --dependency=afterok:$a:$b experiments/train_mse_all.sbatch)
sbatch --dependency=afterok:$c experiments/aggregate.sbatch
```

Monitor with `squeue -u $USER` and `tail -f /hpchome/axels22/logs/<job>_<id>.out`.

## Notes

- **Constants**: every script starts with a `CONFIG` block. Input/output paths derive from `LOKA_ROOT`, which `config.sh` exports. Experiment settings (ratio, methods, epochs...) are set in the script itself; comment out entries in the method lists to choose what runs.
- **Resumable**: an output that already exists is skipped. To redo a run, delete its `.txt` or `.csv`. If a job times out, resubmit it and it continues with the outputs that are still missing.
- **Local runs**: `LOKA_ROOT=/path/to/codebase python experiments/aggregate.py`.
