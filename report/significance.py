"""Diebold-Mariano (απόλυτα σφάλματα) στο test, με διασπορά Newey-West. Για H = 5 ως παρατήρηση λογίζεται το μέσο σφάλμα κάθε 5άδας.
Η καθυστέρηση της Newey-West είναι μία ημέρα (144 αφετηρίες για h = 1, 29 για H = 5), ώστε να καλύπτει την ημερήσια αυτοσυσχέτιση των σφαλμάτων."""
import numpy as np
from scipy import stats
from make_figs import SERIES, Y, PRED, IDX, SCALE, SEASON, idx1, origins5


def dm(s, h, a, b):
    e = []
    for m in (a, b):
        if m == "Naive":
            p = Y[s][idx1 - 1] if h == 1 else np.repeat(Y[s][origins5 - 1], 5)
        else:
            p = PRED[s, h][m]
        x = np.abs(Y[s][IDX[h]] - p) / SCALE[s]
        e.append(x if h == 1 else x.reshape(-1, 5).mean(1))
    d = e[0] - e[1]; n, L = len(d), SEASON if h == 1 else 29
    u = d - d.mean()
    v = u @ u / n + 2 * sum((1 - k / (L + 1)) * (u[k:] @ u[:-k]) / n for k in range(1, L + 1))
    t = d.mean() / np.sqrt(v / n)
    return d.mean(), t, 2 * stats.norm.sf(abs(t))


if __name__ == "__main__":
    for a, b in (("ARIMA-x", "Naive"), ("LSTM", "Naive"), ("LSTM", "ARIMA-x"), ("LSTM deseason", "LSTM"),
                 ("TimesFM zero-shot", "Naive"), ("TimesFM zero-shot", "ARIMA-x"), ("TimesFM zero-shot", "LSTM")):
        print(f"{a} - {b}:", "  ".join(f"{s[:3]} h{h} {d:+.3f} p={p:.3f}" for s in SERIES for h in (1, 5) for d, t, p in [dm(s, h, a, b)]))
