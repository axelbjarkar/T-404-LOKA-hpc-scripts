"""Board comparison with CAL, Residual only, 3 seeds: the 6x6 Breakthrough dataset bt6x6_fens.txt, position-only features, the
Residual model of board_comparison.py (parameter matched to the CNN).

  BC3                  herding prefix + Residual         (as BC3 in board_comparison.py)
  BC4                  k-center prefix + Residual        (as BC4 in board_comparison.py)
  BCCALR{H|K}{01-04}   start with the first 35 / 50 / 65 / 80 % (01 .. 04) of each split's budget from the herding (H) / k-center (K)
                       order, the rest acquired with CAL (penultimate layer) from the whole pool in LOKA_CAL_ROUNDS rounds (default 5),
                       exactly as CALR{H|K}{01-04} in batch_cal.py; the final model is trained like BC3 / BC4

CNN rows (only when named in LOKA_EXPERIMENTS, see board_comparison_cal_cnn.sbatch; the Residual collapses to a constant predictor
for most seeds on 6x6, the CNN does not):
  BC1 / BC2            herding / k-center prefix + CNN    (as in board_comparison.py)
  BCCALC{H|K}02        CNN, 50 % start from the herding / k-center order, the rest acquired with CAL as above
  BCRANDC              CNN on a uniform random subset (drawn with the run's seed, nested over the splits)

Every row runs once per seed in LOKA_SEEDS (default "42,43,44"); seed 42 writes results/<id>.csv, the others results/<id>.s<seed>.csv,
columns ratio, mse (on all of E), train_mse (on the subset) (+ acquired_hard_share for the CAL rows: share of acquired states with
forgetting count >= 11, NaN unless data/forgetting_counts/forgetting_<source>.txt exists). The seed sets model initialisation and
shuffling; the orders do not depend on it.

Slurm array: task i (SLURM_ARRAY_TASK_ID, or LOKA_TASK_ID) runs only the i-th (row, seed) pair of the selection, listed in the job
log at start; without a task id every pair runs in turn. 10 rows x 3 seeds = 30 tasks (0-29).
Orders are shared with board_comparison.py (data/board_comparison/<source>/orders/<method>.txt); if one is missing, the first task
computes it under a file lock and the others wait for it. LOKA_FORCE=1 recomputes results, never orders (delete them to recompute).
Settings by environment: LOKA_EXPERIMENTS="BC3,BCCALRH0?" (comma separated, wildcards), LOKA_CAL_K (20), LOKA_CAL_CHUNK (2048),
LOKA_SMOKE=1 (2 epochs, 2 splits, 2 rounds, own directories). Small-budget sweep: LOKA_START / LOKA_END (default 0.01 / 0.1),
LOKA_EPOCHS (50), LOKA_OUT (results folder under data/, default board_comparison_cal), see board_comparison_cal_small.sbatch."""
import fcntl
import fnmatch
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from common import board_size_of, build_model, fresh, get_order, mse
from loka.data import load_breakthrough_states
from loka.report import ExperimentReport, config_from_globals
from loka.training_methods import CAL_scores

# ---- CONFIG: input / output locations ----
ROOT           = Path(os.environ.get("LOKA_ROOT", "/CHANGE/ME/T-404-LOKA"))
SOURCE         = os.environ.get("LOKA_SOURCE", "bt6x6_fens")
SOURCE_STATES  = ROOT / "data" / "game_states" / f"{SOURCE}.txt"
FORGETTING     = ROOT / "data" / "forgetting_counts" / f"forgetting_{SOURCE}.txt"   # optional, only for acquired_hard_share
SMOKE          = os.environ.get("LOKA_SMOKE", "0") not in ("", "0")   # tiny run to check the pipeline; own directories
OUT_NAME       = os.environ.get("LOKA_OUT", "board_comparison_cal")   # results folder name under data/, e.g. board_comparison_cal_small
EXPERIMENT_DIR = ROOT / "data" / (f"{OUT_NAME}_smoke" if SMOKE else OUT_NAME) / SOURCE
RESULTS_DIR    = EXPERIMENT_DIR / "results"     # <id>.csv, <id>.s<seed>.csv
ORDERS_DIR     = ROOT / ("data/board_comparison_smoke" if SMOKE else "data/board_comparison") / SOURCE / "orders"   # shared

# ---- CONFIG: experiment settings (as in board_comparison / batch_cal) ----
START = float(os.environ.get("LOKA_START", "0.01"))   # share of E of the smallest / largest split
END = float(os.environ.get("LOKA_END", "0.1"))
STEPS = 10
EPOCHS = int(os.environ.get("LOKA_EPOCHS", "50"))
BATCH_SIZE = 512
EVAL_BS = 8192
LR = 0.001
SEEDS = [int(s) for s in os.environ.get("LOKA_SEEDS", "42,43,44").split(',') if s.strip()]
OPTIMIZER = "Adam"   # torch.optim name
LOSS = "MSELoss"     # torch.nn name
ROUNDS = int(os.environ.get("LOKA_CAL_ROUNDS", "5"))
K_NEAREST = int(os.environ.get("LOKA_CAL_K", "20"))
CAL_CHUNK = int(os.environ.get("LOKA_CAL_CHUNK", "2048"))
SPACE = "penultimate"
HARD = 11            # forgetting count that counts as hard
if SMOKE:
    EPOCHS, STEPS, ROUNDS = 2, 2, 2

EXPERIMENTS = {   # id -> setup
    'BC3': dict(model='residual', method='herding',  start=1.0, acquire=None),
    'BC4': dict(model='residual', method='k_center', start=1.0, acquire=None),
    'BC1': dict(model='cnn',      method='herding',  start=1.0, acquire=None),   # CNN rows: only when named (board_comparison_cal_cnn.sbatch)
    'BC2': dict(model='cnn',      method='k_center', start=1.0, acquire=None),
    'BCCALCH02': dict(model='cnn', method='herding',  start=0.50, acquire='cal'),
    'BCCALCK02': dict(model='cnn', method='k_center', start=0.50, acquire='cal'),
    'BCRANDC':   dict(model='cnn', method='random',   start=1.0, acquire=None),   # uniform random subset, own draw per seed, nested over splits
}
STARTS = [0.35, 0.50, 0.65, 0.80]   # CAL rows 01 .. 04, as in batch_cal
for k_code, method in (('H', 'herding'), ('K', 'k_center')):
    for i, start in enumerate(STARTS, start=1):
        EXPERIMENTS[f'BCCALR{k_code}{i:02d}'] = dict(model='residual', method=method, start=start, acquire='cal')

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def selected():
    patterns = [p.strip() for p in os.environ.get('LOKA_EXPERIMENTS', '').split(',') if p.strip()]
    if not patterns:   # default: the Residual rows (task numbering of the original 30-task array)
        return [n for n, e in EXPERIMENTS.items() if e['model'] == 'residual']
    names = [n for n in EXPERIMENTS if any(fnmatch.fnmatchcase(n, p) for p in patterns)]
    if not names:
        raise SystemExit(f'LOKA_EXPERIMENTS={patterns} matches nothing; known: {list(EXPERIMENTS)}')
    return names


def tasks():
    """The (row, seed) pairs of this run: all of them, or only the one of this array task."""
    pairs = [(name, seed) for seed in SEEDS for name in selected()]
    task_id = os.environ.get('LOKA_TASK_ID', os.environ.get('SLURM_ARRAY_TASK_ID', ''))
    print('tasks: ' + ', '.join(f'{i}={n}/s{s}' for i, (n, s) in enumerate(pairs)), flush=True)
    if task_id == '':
        return pairs
    if int(task_id) >= len(pairs):
        print(f'task {task_id}: nothing to do ({len(pairs)} tasks)', flush=True)
        return []
    return [pairs[int(task_id)]]


def csv_path(name, seed):
    return RESULTS_DIR / (f'{name}.csv' if seed == 42 else f'{name}.s{seed}.csv')


def load_order(method, X_flat, rep):
    """The cached order of `method`; computed once under a file lock if missing, so parallel array tasks do not race."""
    path = ORDERS_DIR / f'{method}.txt'
    ORDERS_DIR.mkdir(parents=True, exist_ok=True)
    with open(ORDERS_DIR / f'.{method}.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            order = np.loadtxt(path, dtype=np.int64)
            assert len(order) >= int(END * len(X_flat)), f'{path} is shorter than END * |E|'
            print(f'loaded {method} order from {path}', flush=True)
            rep.add_data(f'order {method}', path)
            return order
        return get_order(path, X_flat, method, END, device, rep)   # missing -> computed and written


def read_counts(path, n):
    with open(path) as f:
        return np.fromiter((int(line.rsplit(None, 1)[-1]) for line in f), dtype=np.int64, count=n)


def train(model, optimizer, loss_fn, X, Y):
    for _ in range(EPOCHS):
        perm = torch.randperm(len(X), device=device)   # new shuffle each epoch
        for i in range(0, len(X), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            optimizer.zero_grad()
            loss_fn(model(X[idx]), Y[idx]).backward()
            optimizer.step()


def fit(kind, X, Y, board_size, seed):
    """A fresh model trained like every other row."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    model = build_model(kind, X, on_code=False, board_size=board_size).to(device)
    optimizer = getattr(torch.optim, OPTIMIZER)(model.parameters(), lr=LR)
    train(model, optimizer, getattr(nn, LOSS)(), X, Y)
    return model, optimizer


def acquire_cal(kind, X_t, Y_t, labeled, n, board_size, seed):
    """Grow `labeled` (indexes into E) to n states: ROUNDS x (fit on labeled, score the pool, add the highest scores)."""
    quota = np.diff(np.linspace(0, n - len(labeled), ROUNDS + 1).round().astype(int))
    for q in quota:
        if q == 0:
            continue
        lab = torch.as_tensor(labeled, device=device)
        model, optimizer = fit(kind, X_t[lab], Y_t[lab], board_size, seed)
        in_labeled = np.zeros(len(X_t), dtype=bool)
        in_labeled[labeled] = True
        pool = np.flatnonzero(~in_labeled)
        scores = CAL_scores(model, X_t[lab], X_t[torch.as_tensor(pool, device=device)],
                            K_NEAREST, chunk=CAL_CHUNK, bs=EVAL_BS, space=SPACE)
        top = scores.topk(int(q)).indices.cpu().numpy()
        labeled = np.concatenate([labeled, pool[top]])
        del model, optimizer, scores
        torch.cuda.empty_cache()
    return labeled


def run_one(rep, name, seed, exp, X_flat, X_t, Y_t, board_size, counts):
    kind, method, start, acquire = exp['model'], exp['method'], exp['start'], exp['acquire']
    if method == 'random':
        order = np.random.default_rng(seed).permutation(len(X_flat))
    else:
        order = load_order(method, X_flat, rep)
    splits = np.linspace(START, END, num=STEPS, endpoint=True)
    rows = []

    pbar = tqdm(total=len(splits), desc=f'{name} s{seed}')
    for m, s in enumerate(splits):
        n = int(s * len(X_t))
        n0 = int(round(start * n))
        labeled = np.asarray(order[:n0])
        if acquire == 'cal':
            labeled = acquire_cal(kind, X_t, Y_t, labeled, n, board_size, seed)
        assert len(labeled) == n and len(np.unique(labeled)) == n

        idx = torch.as_tensor(labeled, device=device)
        X_S, Y_S = X_t[idx], Y_t[idx]
        model, optimizer = fit(kind, X_S, Y_S, board_size, seed)
        if m == 0:
            info = rep.add_model(f'{name}.s{seed}', model, input_shape=list(X_S.shape[1:]), embedding='position_only',
                                 method=method, board_size=board_size, seed=seed, start=start, acquire=acquire or 'none')
            extra = f', start {start:.0%}, CAL {ROUNDS} rounds' if acquire else ''
            print(f'{name} seed {seed}: {kind}, {info["n_params"]:,} parameters{extra}', flush=True)

        train_mse = mse(model, X_S, Y_S, EVAL_BS)   # on the states it was trained on
        e_mse = mse(model, X_t, Y_t, EVAL_BS)       # on all of E
        row = {'ratio': s, 'mse': e_mse, 'train_mse': train_mse}
        if acquire:
            acquired = labeled[n0:]
            row['acquired_hard_share'] = (float((counts[acquired] >= HARD).mean())
                                          if counts is not None and len(acquired) else float('nan'))
        rows.append(row)
        rep.log_metric(f'{name}.s{seed}/mse_E', e_mse, step=float(s))
        rep.log_metric(f'{name}.s{seed}/mse_train', train_mse, step=float(s))

        del model, optimizer, X_S, Y_S
        torch.cuda.empty_cache()
        pbar.update(1)
        pbar.set_postfix(split=f'{s:.2f}', train=f'{train_mse:.5f}', E=f'{e_mse:.5f}')
    pbar.close()

    path = csv_path(name, seed)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f'wrote {path}', flush=True)
    rep.add_output(path, input='source_states (E)', seed=seed, **exp)


def main():
    print(device, f'| source {SOURCE_STATES} | seeds {SEEDS} | CAL: {ROUNDS} rounds, k={K_NEAREST}, {SPACE}',
          '| FORCE' if os.environ.get('LOKA_FORCE', '0') not in ('', '0') else '', '| SMOKE' if SMOKE else '', flush=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    todo = []
    for name, seed in tasks():
        if fresh(csv_path(name, seed)):
            todo.append((name, seed))
        else:
            print(f'skipping {name} seed {seed}: {csv_path(name, seed)} already exists', flush=True)
    if not todo:
        return

    with ExperimentReport('board_comparison_cal', config=config_from_globals(globals())) as rep:
        rep.add_data('source_states (E)', SOURCE_STATES)
        X_flat, Y = load_breakthrough_states(SOURCE_STATES)   # (N, 2 * side^2) positions
        board_size = board_size_of(X_flat)
        baseline = 1 - float(Y.mean()) ** 2                    # best constant predictor on E
        print(f'loaded {len(X_flat)} states, {board_size}x{board_size} board, '
              f'share of label +1: {(Y == 1).mean():.3f}, constant-predictor MSE on E: {baseline:.4f}', flush=True)
        rep.log_metric('baseline/mse_E_constant_predictor', baseline)
        counts = None
        if FORGETTING.exists():
            counts = read_counts(FORGETTING, len(X_flat))
            rep.add_data('forgetting counts', FORGETTING)

        X_t = torch.as_tensor(X_flat, dtype=torch.float32, device=device)   # features the models train on
        Y_t = torch.as_tensor(Y, dtype=torch.float32, device=device)

        for name, seed in todo:
            run_one(rep, name, seed, EXPERIMENTS[name], X_flat, X_t, Y_t, board_size, counts)


if __name__ == '__main__':
    main()
