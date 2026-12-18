"""Train the LSTM grid: window w in {10, 144} x raw/deseason x 3 series x h in {1, 5} x seeds.
Code copied from notebook.ipynb (cells 4, 6, 8, 51, 52); results go to results/lstm_grid.pkl."""

import os, time, sys, warnings
import joblib
from joblib import Parallel, delayed, parallel_config

import pandas as pd

# Read TSV file
cols = ["square_id", "time_ms", "country_code", "sms_in", "sms_out", "call_in", "call_out", "internet"]
raw = pd.read_csv("data/grid5060_rows.tsv", sep="\t", header=None, names=cols)

# Convert time and replace NaNs
act = ["sms_in", "sms_out", "call_in", "call_out", "internet"]
raw[act] = raw[act].fillna(0.0)                       # empty field = no activity
raw["time"] = pd.to_datetime(raw["time_ms"], unit="ms", utc=True).dt.tz_convert("Europe/Rome").dt.tz_localize(None)

# Produce internet, sms and calls series
g = raw.groupby("time")[act].sum()                     # sum over all country codes
df = pd.DataFrame({"internet": g["internet"],
                   "sms": g["sms_in"] + g["sms_out"],
                   "calls": g["call_in"] + g["call_out"]})

# Missing-value check: every 10-minute interval of the period must have data
full = pd.date_range(df.index[0].normalize(), df.index[-1].normalize() + pd.Timedelta("1D"), freq="10min", inclusive="left")
print(len(full), "ten-minute intervals,", len(full.difference(df.index)), "missing")
df = df.asfreq("10min")


TEST_FRAC = 0.25
SEASON = 144 # 1 day = 144*10 minutes
SERIES = ["internet", "sms", "calls"]

N = len(df)
n_test = int(round(N * TEST_FRAC / SEASON)) * SEASON       # the test set starts at midnight
n_train = N - n_test
print(f"N = {N}, train = {n_train}, test = {n_test}")
train, test = df.iloc[:n_train], df.iloc[n_train:]
t_split = test.index[0]
print(f"train {train.index[0]} -> {train.index[-1]}")
print(f"test  {test.index[0]} -> {test.index[-1]}")

import holidays
import numpy as np


# Public holidays in Milan: the national ones plus Sant'Ambrogio (7/12, the city's patron saint).
# National Unity Day is left out: since 1977 it is only marked on the first Sunday of November, so it is an ordinary Sunday.
_hol = holidays.Italy(years=[2013, 2014], subdiv="MI", language="en_US")
HOLIDAYS = pd.to_datetime(sorted(d for d, name in _hol.items() if name != "National Unity Day"))
HOLIDAYS = HOLIDAYS[(HOLIDAYS >= df.index[0].normalize()) & (HOLIDAYS <= df.index[-1])]

def day_type(idx):
    """0 = working day, 1 = Saturday, 2 = Sunday / holiday"""
    dow = idx.dayofweek
    return np.select([(dow == 6) | idx.normalize().isin(HOLIDAYS), dow == 5], [2, 1], 0)

Y = {s: df[s].values.astype(float) for s in SERIES}
H_SHORT, H_LONG = 1, 5

import joblib
import torch
import torch.nn as nn
from joblib import parallel_config

SEED = 0
LSTM_WINDOW = 10


def seasonal_profile(idx, y, n_fit):
    """S_t: mean per (day type, time of day), computed on the first n_fit points (the train set)."""
    key = pd.MultiIndex.from_arrays([day_type(idx), idx.hour + idx.minute / 60])
    return pd.Series(y[:n_fit], index=key[:n_fit]).groupby(level=[0, 1]).mean().reindex(key).values


class LSTMNet(nn.Module):
    def __init__(self, horizon, hidden=64, layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x):                      # x: (batch, w, 1)
        out, _ = self.lstm(x)
        return self.head(out[:, -1])           # state of the last time step -> h outputs


def make_windows(z, targets, w, h):
    """Inputs z[t-w:t] and targets z[t:t+h] for every t in targets."""
    X = np.stack([z[t - w:t] for t in targets])[..., None].astype(np.float32)
    Yw = np.stack([z[t:t + h] for t in targets]).astype(np.float32)
    return torch.from_numpy(X), torch.from_numpy(Yw)

def run_lstm(s, deseason, h, w=LSTM_WINDOW, seed=SEED, max_epochs=80, patience=8, threads=4):
    torch.set_num_threads(threads); torch.manual_seed(seed); np.random.seed(seed)
    y = Y[s]
    # training windows; the last 10% (in time) is the validation set
    targets = np.arange(w, n_train - h + 1)
    n_val = int(0.1 * len(targets))
    val_t = targets[-n_val:]
    n_fit = int(val_t[0])                                   # S_t, min and max see only the points before the validation set
    fit_t = targets[targets + h <= n_fit]                   # no training target falls inside the validation set

    S = seasonal_profile(df.index, y, n_fit) if deseason else np.zeros_like(y)
    r = y - S
    lo, hi = r[:n_fit].min(), r[:n_fit].max()
    z = (r - lo) / (hi - lo)
    Xtr, Ytr = make_windows(z, fit_t, w, h)
    Xva, Yva = make_windows(z, val_t, w, h)
    Ytr, Yva = Ytr - Xtr[:, -1], Yva - Xva[:, -1]           # the target is the change from the last value of the window

    net = LSTMNet(h)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = nn.MSELoss()
    best, best_state, bad, hist = np.inf, None, 0, []
    t0 = time.perf_counter()
    for ep in range(max_epochs):
        net.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 128):
            b = perm[i:i + 128]
            opt.zero_grad()
            loss = lossf(net(Xtr[b]), Ytr[b])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            tr_loss = lossf(net(Xtr), Ytr).item()
            va_loss = lossf(net(Xva), Yva).item()
        hist.append((tr_loss, va_loss))
        if va_loss < best - 1e-7:                             # early stopping on the validation loss
            best, bad = va_loss, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    train_seconds = time.perf_counter() - t0
    net.load_state_dict(best_state); net.eval()

    # Rolling evaluation on the test set: the input is always the last w ACTUAL values
    origins = np.arange(n_train, N) if h == 1 else np.arange(n_train, N - h + 1, h)
    Xte, _ = make_windows(np.r_[z, np.zeros(h)], origins, w, h)
    with torch.no_grad():
        zhat = (net(Xte) + Xte[:, -1]).numpy()                # add the last actual value back
    tidx = origins[:, None] + np.arange(h)[None, :]
    yhat = (zhat * (hi - lo) + lo + S[tidx]).ravel()          # inverse min-max, then add the profile back
    return {"pred": yhat, "origins": origins, "history": hist, "epochs": len(hist), "n_fit": n_fit, "scale": hi - lo,
            "best_epoch": int(np.argmin([v for _, v in hist])) + 1, "train_seconds": train_seconds,
            "params": sum(p.numel() for p in net.parameters())}


WINDOWS = (10, 144)
SEEDS = (0, 1, 2)
OUT_DIR = "results/lstm_grid"                  # one file per network: an interrupted run resumes where it stopped
JOBS = [(s, ds, h, w, seed) for s in SERIES for w in WINDOWS for ds in (False, True) for h in (H_SHORT, H_LONG) for seed in SEEDS]


def path(s, ds, h, w, seed):
    return f"{OUT_DIR}/{s}_{'deseason' if ds else 'raw'}_h{h}_w{w}_seed{seed}.pkl"


def job(s, ds, h, w, seed):
    out = run_lstm(s, ds, h, w=w, seed=seed, threads=1)
    joblib.dump(out, path(s, ds, h, w, seed))
    return out


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    todo = [j for j in JOBS if not os.path.exists(path(*j))]
    print(f"{len(JOBS) - len(todo)} done, {len(todo)} to train", flush=True)
    t0 = time.perf_counter()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        Parallel(n_jobs=min(len(todo), os.cpu_count()), verbose=10)(delayed(job)(*j) for j in todo)
    print(f"trained {len(todo)} networks in {time.perf_counter() - t0:.0f}s", flush=True)
