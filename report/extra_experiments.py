"""Συμπληρωματικά πειράματα της αναφοράς. Αποτελέσματα στο results/extra/ (ό,τι υπάρχει ήδη δεν ξανατρέχει).

  python report/extra_experiments.py arima SERIES MODEL   MODEL: pure | sarima | arimax   (μία εκτίμηση στο train, μετά μόνο ενημέρωση)
  python report/extra_experiments.py lstm SEEDS W         π.χ. lstm 5 10
  python report/extra_experiments.py dropout              dropout 0, 0.2, 0.3, 0.5 με 3 seeds (το 0.1 υπάρχει ήδη)
"""
import sys, time, warnings
import joblib, numpy as np, pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from make_figs import ROOT, SERIES, SEASON, Y, X, T, N, n_train, idx1, origins5, SCALE, day_type

OUT = ROOT / "results" / "extra"
OUT.mkdir(parents=True, exist_ok=True)
ORDERS = {"sarima": {"internet": (2, 1), "sms": (2, 1), "calls": (6, 0)}, "arimax": {"internet": (1, 1), "sms": (2, 1), "calls": (1, 1)}}


def arima(s, model):
    """Εκτίμηση μία φορά στο train. Σε κάθε σημείο του test το φίλτρο ενημερώνεται με την πραγματική τιμή."""
    f = OUT / f"arima_{model}_{s}.pkl"
    if f.exists():
        return
    warnings.filterwarnings("ignore")
    y, t0 = Y[s], time.perf_counter()
    z = y[SEASON:] - y[:-SEASON] if model == "sarima" else y
    off = SEASON if model == "sarima" else 0

    def make(v, p, q, n):
        if model == "sarima":
            return SARIMAX(v, order=(p, 0, q), seasonal_order=(0, 0, 1, SEASON))
        return SARIMAX(v, order=(p, 0, q), exog=X[:n]) if model == "arimax" else SARIMAX(v, order=(p, 0, q), trend="c")

    def fit(p, q):
        return make(z[:n_train - off], p, q, n_train).fit(disp=False, maxiter=60 if model == "sarima" else 300, cov_type="none")
    if model == "pure":                                     # τάξη με BIC στο train
        fits = {(p, q): fit(p, q) for p in (1, 2, 4, 6) for q in (0, 1)}
        order = min(fits, key=lambda k: fits[k].bic); r = fits[order]
    else:
        order = ORDERS[model][s]; r = fit(*order)
    fit_s = time.perf_counter() - t0
    res = make(z, *order, N).filter(r.params, cov_type="none")
    h1 = np.asarray(res.fittedvalues)[-len(idx1):]          # πρόβλεψη ενός βήματος με σταθερές παραμέτρους
    ss = res.model.ssm
    Tm, Z, a = ss["transition"], np.atleast_2d(ss["design"]), res.filter_results.predicted_state
    Z = Z if Z.ndim == 2 else Z[:, :, 0]
    c = np.asarray(ss["state_intercept"]); c = c[:, 0] if c.ndim == 2 else c
    beta = r.params[:X.shape[1]] if model == "arimax" else None
    H5 = []
    for t in origins5:
        st = a[:, t - off].copy()
        for j in range(5):
            H5.append((Z @ st).item() + (X[t + j] @ beta if beta is not None else 0)); st = Tm @ st + c
    H5 = np.array(H5)
    if model == "sarima":                                   # πίσω στο επίπεδο: + η ίδια ώρα χθες (πάντα γνωστή, 5 < 144)
        h1 = h1 + y[idx1 - SEASON]
        H5 = H5 + y[(origins5[:, None] + np.arange(5)).ravel() - SEASON]
    assert np.allclose(H5[::5], h1[origins5 - n_train], atol=1e-4 * SCALE[s]), "βήμα 1 του H=5 διαφέρει από το h=1"
    joblib.dump({"order": order, "bic": r.bic, "params": r.params, "h1": h1, "H5": H5, "fit_seconds": fit_s}, f)
    i5 = (origins5[:, None] + np.arange(5)).ravel()
    print(s, model, order, f"BIC {r.bic:.1f} MASE h1 {np.abs(y[idx1]-h1).mean()/SCALE[s]:.3f} H5 {np.abs(y[i5]-H5).mean()/SCALE[s]:.3f} fit {fit_s:.0f}s", flush=True)


def lstm_one(s, ds, h, w, seed, drop=0.1):
    """Ίδιο με τη run_lstm του notebook (κελί 52), μόνο που επιστρέφει και το validation RMSE."""
    import torch, torch.nn as nn
    f = OUT / (f"lstm_{s}_{int(ds)}_{h}_{w}_{seed}" + ("" if drop == 0.1 else f"_drop{drop}") + ".pkl")
    if f.exists():
        return
    torch.set_num_threads(2); torch.manual_seed(seed); np.random.seed(seed)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(1, 64, 2, batch_first=True, dropout=drop); self.head = nn.Linear(64, h)

        def forward(self, x):
            return self.head(self.lstm(x)[0][:, -1])

    def win(z, t):
        return (torch.from_numpy(np.stack([z[i - w:i] for i in t])[..., None].astype(np.float32)),
                torch.from_numpy(np.stack([z[i:i + h] for i in t]).astype(np.float32)))
    y = Y[s]; tg = np.arange(w, n_train - h + 1); n_val = int(0.1 * len(tg)); va = tg[-n_val:]; nf = int(va[0]); ft = tg[tg + h <= nf]
    S = np.zeros_like(y)
    if ds:
        key = pd.MultiIndex.from_arrays([day_type(T), T.hour + T.minute / 60])
        S = pd.Series(y[:nf], index=key[:nf]).groupby(level=[0, 1]).mean().reindex(key).values
    r = y - S; lo, hi = r[:nf].min(), r[:nf].max(); z = (r - lo) / (hi - lo)
    Xt, Yt = win(z, ft); Xv, Yv = win(z, va); Yt, Yv = Yt - Xt[:, -1], Yv - Xv[:, -1]
    net = Net(); opt = torch.optim.Adam(net.parameters(), lr=1e-3); L = nn.MSELoss()
    best, state, bad, t0 = np.inf, None, 0, time.perf_counter()
    for ep in range(80):
        net.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 128):
            b = perm[i:i + 128]; opt.zero_grad(); L(net(Xt[b]), Yt[b]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        with torch.no_grad():
            v = L(net(Xv), Yv).item()
        if v < best - 1e-7:
            best, bad, state = v, 0, {k: q.clone() for k, q in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    sec = time.perf_counter() - t0; net.load_state_dict(state); net.eval()
    org = idx1 if h == 1 else origins5
    Xe, _ = win(np.r_[z, np.zeros(h)], org)
    with torch.no_grad():
        zh = (net(Xe) + Xe[:, -1]).numpy()
    ti = org[:, None] + np.arange(h)
    pred = (zh * (hi - lo) + lo + S[ti]).ravel()
    joblib.dump({"pred": pred, "val_rmse": np.sqrt(best) * (hi - lo), "seconds": sec, "epochs": ep + 1,
                 "mase": np.abs(y[ti.ravel()] - pred).mean() / SCALE[s]}, f)


if __name__ == "__main__":
    if sys.argv[1] == "arima":
        arima(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "dropout":
        jobs = [(s, d, h, 10, k, p) for p in (0.0, 0.2, 0.3, 0.5) for k in range(3) for s in SERIES for d in (False, True) for h in (1, 5)]
        joblib.Parallel(n_jobs=4)(joblib.delayed(lstm_one)(*j) for j in jobs)
        print("dropout ok", len(jobs), flush=True)
    else:
        n, w = int(sys.argv[2]), int(sys.argv[3])
        jobs = [(s, d, h, w, k) for k in range(n) for s in SERIES for d in (False, True) for h in (1, 5)]
        joblib.Parallel(n_jobs=int(sys.argv[4]) if len(sys.argv) > 4 else 4)(joblib.delayed(lstm_one)(*j) for j in jobs)
        print("lstm", n, w, "ok", flush=True)
