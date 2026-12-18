"""Πίνακες της αναφοράς, από τα αποθηκευμένα αποτελέσματα (χωρίς εκπαίδευση, χωρίς χειρόγραφους αριθμούς).

Εκτέλεση από τον φάκελο του project:  python report/make_tables.py
Γράφει στο report/tables/*.typ· το main.typ τα εισάγει με #import, δεν περιέχει δικούς του αριθμούς.

Πηγές:  data/, results/lstm_w10_change.pkl, results/timesfm_zero_shot.pkl, results/arima_roll/*.npz
        results/timesfm_finetuned.pkl  (προαιρετικό, ίδια μορφή με το zero-shot)
        results/frozen_finetuned.json  (εφεδρικό: οι τιμές του fine-tuned TimesFM όπως ήταν στην αναφορά, αν λείπει το .pkl)
        results/extra/lstm_*.pkl       (πίνακας παραλλαγών του LSTM, αν υπάρχουν)
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np

from make_figs import ROOT, SERIES, NAME, Y, PRED, IDX, SCALE, SEASON, idx1, origins5

TABLES = ROOT / "report" / "tables"
MODELS = ["Naive", "Seasonal naive", "ARIMA-x", "LSTM", "LSTM deseason", "TimesFM zero-shot", "TimesFM fine-tuned"]
GROUPS = [["Naive", "Seasonal naive"], ["ARIMA-x"], ["LSTM", "LSTM deseason"], ["TimesFM zero-shot", "TimesFM fine-tuned"]]
MAPE_OK = {"internet": True, "sms": False, "calls": False}   # SMS, Calls: το y είναι σχεδόν 0 τη νύχτα, η MAPE δεν έχει νόημα


# ---------------------------------------------------------------- μετρικές
def predictions(s, h, m, finetuned):
    if m == "Naive":
        return Y[s][idx1 - 1] if h == 1 else np.repeat(Y[s][origins5 - 1], 5)
    if m == "Seasonal naive":
        return Y[s][IDX[h] - SEASON]
    if m == "TimesFM fine-tuned":
        return None if finetuned is None else finetuned[s]["h1" if h == 1 else "H5"]
    return PRED[s, h][m]


def metrics(s, h, p):
    y = Y[s][IDX[h]]
    e = y - p
    nz = y > 0                                              # η MAPE δεν ορίζεται για y = 0
    return {"RMSE": float(np.sqrt((e ** 2).mean())), "MAE": float(np.abs(e).mean()),
            "MAPE": float(np.mean(np.abs(e[nz] / y[nz])) * 100), "MASE": float(np.abs(e).mean() / SCALE[s])}


def all_metrics():
    ft_pkl = ROOT / "results/timesfm_finetuned.pkl"
    finetuned = joblib.load(ft_pkl) if ft_pkl.exists() else None
    frozen = json.loads((ROOT / "results/frozen_finetuned.json").read_text())
    out, source = {}, {}
    for m in MODELS:
        for s in SERIES:
            for h in (1, 5):
                p = predictions(s, h, m, finetuned)
                if p is None:                               # fine-tuned TimesFM: από το εφεδρικό αρχείο
                    out[m, s, h], source[m] = frozen[f"{s}_h{h}"], "frozen"
                else:
                    out[m, s, h] = metrics(s, h, p)
    if finetuned is None:
        print("ΠΡΟΣΟΧΗ: λείπει το results/timesfm_finetuned.pkl, το TimesFM fine-tuned παίρνει τις τιμές του results/frozen_finetuned.json")
    return out


# ---------------------------------------------------------------- μορφοποίηση (ελληνικά: υποδιαστολή κόμμα, χιλιάδες τελεία)
def fmt(v, nd):
    s = f"{v:,.{nd}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".") if v >= 1000 else s.replace(".", ",")


HLINE, MLINE = "table.hline(stroke: 0.7pt)", "table.hline(stroke: 0.4pt)"


def body(rows):
    """rows: λίστα από (μοντέλο, [κελιά]) με τα κελιά ήδη σε μορφή Typst· οι ομάδες χωρίζονται με λεπτή γραμμή."""
    lines = []
    for g in GROUPS:
        if lines:
            lines.append(f"  {MLINE},")
        for m in g:
            lines.append("  " + ", ".join([f"[{m}]"] + [f"[{c}]" for c in dict(rows)[m]]) + ",")
    return "\n".join(lines)


def table(name, ncols, header, rows):
    return (f"// Παράγεται από report/make_tables.py, μην το επεξεργαστείτε.\n#let {name} = table(columns: ({'auto,' * ncols}),\n"
            f"  {HLINE},\n{header}\n  {HLINE},\n{body(rows)}\n  {HLINE},\n)\n")


def cell(v, nd, best, gray=False):
    t = fmt(v, nd)
    if gray:
        return f"#text(fill: luma(130))[{t}]"
    return f"*{t}*" if best else t


def make_mase(M):
    best = {(s, h): min(M[m, s, h]["MASE"] for m in MODELS) for s in SERIES for h in (1, 5)}
    rows = [(m, [cell(M[m, s, h]["MASE"], 3, np.isclose(M[m, s, h]["MASE"], best[s, h], atol=5e-4)) for s in SERIES for h in (1, 5)])
            for m in MODELS]
    head = ("  [μοντέλο], " + ", ".join(f"table.cell(colspan: 2)[{NAME[s]}]" for s in SERIES) + ",\n  " + MLINE + ",\n  [], "
            + ", ".join(["[$h=1$], [$H=5$]"] * 3) + ",")
    return table("mase-table", 7, head, rows)


def make_abs(M, h, name):
    names = ["RMSE", "MAE", "MAPE"]
    best = {(s, k): min(M[m, s, h][k] for m in MODELS) for s in SERIES for k in names}
    rows = []
    for m in MODELS:
        cells = []
        for s in SERIES:
            for k in names:
                gray = k == "MAPE" and not MAPE_OK[s]
                cells.append(cell(M[m, s, h][k], 1 if k != "MAPE" or MAPE_OK[s] else 0, np.isclose(M[m, s, h][k], best[s, k], atol=0.05), gray))
        rows.append((m, cells))
    head = ("  [μοντέλο], " + ", ".join(f"table.cell(colspan: 3)[{NAME[s]}]" for s in SERIES) + ",\n  " + MLINE + ",\n  [], "
            + ", ".join(["[RMSE], [MAE], [MAPE %]"] * 3) + ",")
    return table(name, 10, head, rows)


# ---------------------------------------------------------------- παραλλαγές του LSTM (προαιρετικός πίνακας)
def make_lstm_variants():
    """MASE (μέσος όρος ± τυπική απόκλιση στα seeds) για κάθε window w, raw/deseason και ορίζοντα, από το results/extra."""
    rows, found = [], False
    for w in (10, 144):
        for ds, label in ((0, "raw"), (1, "deseason")):
            cells = []
            for s in SERIES:
                for h in (1, 5):
                    v = [joblib.load(f)["mase"] for f in sorted((ROOT / "results/extra").glob(f"lstm_{s}_{ds}_{h}_{w}_?.pkl"))]
                    found |= bool(v)
                    cells.append(f"{fmt(np.mean(v), 3)} ± {fmt(np.std(v), 3)} ({len(v)})" if v else "–")
            rows.append((f"w = {w}, {label}", cells))
    if not found:
        return None
    lines = [f"  {HLINE},", "  [], " + ", ".join(f"table.cell(colspan: 2)[{NAME[s]}]" for s in SERIES) + ",", f"  {MLINE},",
             "  [], " + ", ".join(["[$h=1$], [$H=5$]"] * 3) + ",", f"  {HLINE},"]
    prev = None
    for lab, cells in rows:
        if prev is not None and lab.split(",")[0] != prev:
            lines.append(f"  {MLINE},")
        prev = lab.split(",")[0]
        lines.append("  " + ", ".join([f"[{lab}]"] + [f"[{c}]" for c in cells]) + ",")
    lines.append(f"  {HLINE},")
    return ("// Παράγεται από report/make_tables.py, μην το επεξεργαστείτε.\n#let lstm-variants-table = table(columns: (auto,auto,auto,auto,auto,auto,auto),\n"
            + "\n".join(lines) + "\n)\n")


# ---------------------------------------------------------------- ARIMA, SARIMA, ARIMA-x με το ίδιο πρωτόκολλο (προαιρετικός πίνακας)
FAMILY = [("pure", "ARIMA"), ("sarima", "SARIMA"), ("arimax", "ARIMA-x")]


def make_arima_family():
    """MASE των ARIMA, SARIMA, ARIMA-x με σταθερές παραμέτρους (μία εκτίμηση στο train, μετά μόνο ενημέρωση του φίλτρου),
    ώστε να συγκρίνονται με τον ίδιο τρόπο. Από το results/extra/arima_*.pkl· τρέχει με make train-arima."""
    rows, found = [], set()
    for key, label in FAMILY:
        cells = []
        for s in SERIES:
            f = ROOT / f"results/extra/arima_{key}_{s}.pkl"
            r = joblib.load(f) if f.exists() else None
            for h, k in ((1, "h1"), (5, "H5")):
                if r is None:
                    cells.append("–")
                    continue
                found.add(key)
                cells.append(fmt(float(np.abs(Y[s][IDX[h]] - r[k]).mean() / SCALE[s]), 3))
        rows.append((label, cells))
    if "sarima" not in found:
        return None                                         # χωρίς SARIMA ο πίνακας δεν έχει νόημα: make train-arima
    lines = [f"  {HLINE},", "  [], " + ", ".join(f"table.cell(colspan: 2)[{NAME[s]}]" for s in SERIES) + ",", f"  {MLINE},",
             "  [], " + ", ".join(["[$h=1$], [$H=5$]"] * 3) + ",", f"  {HLINE},"]
    lines += ["  " + ", ".join([f"[{lab}]"] + [f"[{c}]" for c in cells]) + "," for lab, cells in rows] + [f"  {HLINE},"]
    return ("// Παράγεται από report/make_tables.py, μην το επεξεργαστείτε.\n#let arima-family-table = table(columns: (auto,auto,auto,auto,auto,auto,auto),\n"
            + "\n".join(lines) + "\n)\n")


def main():
    TABLES.mkdir(exist_ok=True)
    M = all_metrics()
    for f, txt in (("mase", make_mase(M)), ("h1", make_abs(M, 1, "h1-table")), ("h5", make_abs(M, 5, "h5-table")),
                   ("lstm_variants", make_lstm_variants()), ("arima_family", make_arima_family())):
        if txt is None:
            print("-> (παραλείπεται)", f)
            continue
        (TABLES / f"{f}.typ").write_text(txt)
        print("->", f"tables/{f}.typ")


if __name__ == "__main__":
    main()
