"""Σχήματα της αναφοράς, από τα δεδομένα και τα αποθηκευμένα αποτελέσματα (χωρίς εκπαίδευση δικτύων).

Εκτέλεση από τον φάκελο του project:  python report/make_figs.py
Χρειάζεται: numpy pandas matplotlib statsmodels scipy joblib holidays
Οι ορισμοί (σειρές, αργίες, εξωτερικές μεταβλητές, ορίζοντες) είναι ίδιοι με του notebook.
Τα διαστήματα πρόβλεψης σχεδιάζονται για το TimesFM zero-shot: οι προβλέψεις του fine-tuned δεν αποθηκεύτηκαν.
"""
import warnings
from pathlib import Path

import holidays
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator
from scipy import stats
from statsmodels.tsa.deterministic import CalendarFourier
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, pacf

warnings.filterwarnings("ignore", category=FutureWarning, message="acf currently")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "figs"
SERIES = ["internet", "sms", "calls"]
NAME = {"internet": "Internet", "sms": "SMS", "calls": "Calls"}
SEASON, WEEK = 144, 1008

# ---------------------------------------------------------------- ενιαίο θέμα
W = 6.53                                   # πλάτος κειμένου της σελίδας σε ίντσες: τα μεγέθη γραμμάτων είναι τα τελικά
INK, MUTED, GRID, OFF, BAND = "#1a1a1a", "#555555", "#e6e6e6", "#eeeeee", "#d3e2f5"
ORANGE, BLUE, AQUA, RED = "#f47230", "#257de0", "#00b894", "#c8102e"
MODELS = {"ARIMA-x": (ORANGE, "-"), "LSTM": (BLUE, "-"), "LSTM deseason": (BLUE, (0, (2.2, 1.4))),
          "TimesFM zero-shot": (AQUA, "-")}
for f in (ROOT / "report/fonts").glob("*.otf"):      # η γραμματοσειρά του κειμένου της αναφοράς
    font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": ["Libertinus Serif", "DejaVu Serif"], "font.size": 8.5,
    "mathtext.fontset": "custom", "mathtext.rm": "Libertinus Serif", "mathtext.it": "Libertinus Serif:italic",
    "mathtext.bf": "Libertinus Serif:bold",
    "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlepad": 4, "axes.labelsize": 8.5, "axes.labelpad": 2.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8.5, "legend.frameon": False,
    "axes.edgecolor": INK, "axes.linewidth": 0.5, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.pad": 2.5, "ytick.major.pad": 2.5, "axes.axisbelow": True,
    "svg.hashsalt": "report", "savefig.dpi": 300})


def canvas(rows, cols, height, legend=False, titles=True, hgap=0.10, wgap=0.36, ratios=None, **kw):
    """Πλέγμα με ίδια περιθώρια και κενά (σε ίντσες) σε όλα τα σχήματα. height: ύψος ενός πάνελ."""
    left, right, bottom, top = 0.52, 0.05, 0.36, 0.06 + 0.17 * titles + 0.22 * legend
    heights = [height] * rows if ratios is None else [height * q for q in ratios]
    H = bottom + top + sum(heights) + hgap * (rows - 1)
    pw = (W - left - right - wgap * (cols - 1)) / cols
    fig, axes = plt.subplots(rows, cols, figsize=(W, H), squeeze=False, height_ratios=heights, **kw)
    fig.subplots_adjust(left / W, bottom / H, 1 - right / W, 1 - top / H, wgap / pw, hgap / (sum(heights) / rows))
    return fig, axes


def finish(fig, axes, name, legend=None):
    """Ευθυγράμμιση ετικετών, υπόμνημα πάνω στο κέντρο, αποθήκευση."""
    for a in axes[:, 0]:
        a.yaxis.set_label_coords(-0.40 / (a.get_position().width * W), 0.5)
    if legend:
        fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(legend), borderaxespad=0.1,
                   columnspacing=1.6, handlelength=2.0, handletextpad=0.5)
    fig.savefig(OUT / name, metadata={"Date": None})
    plt.close(fig)
    print("->", name)


# ---------------------------------------------------------------- δεδομένα (κελιά 4, 6, 8, 31)
cols = ["square_id", "time_ms", "country_code", "sms_in", "sms_out", "call_in", "call_out", "internet"]
raw = pd.read_csv(ROOT / "data/grid5060_rows.tsv", sep="\t", header=None, names=cols).fillna(0.0)
raw["time"] = pd.to_datetime(raw["time_ms"], unit="ms", utc=True).dt.tz_convert("Europe/Rome").dt.tz_localize(None)
g = raw.groupby("time")[cols[3:]].sum()
df = pd.DataFrame({"internet": g["internet"], "sms": g["sms_in"] + g["sms_out"],
                   "calls": g["call_in"] + g["call_out"]}).asfreq("10min")
N, n_train = len(df), 6624
assert N == 8928 and not df.isna().any().any()
Y = {s: df[s].values.astype(float) for s in SERIES}
T = df.index
_h = holidays.Italy(years=[2013, 2014], subdiv="MI", language="en_US")
HOL = pd.to_datetime(sorted(d for d, n in _h.items() if n != "National Unity Day"))
HOL = HOL[(HOL >= T[0]) & (HOL <= T[-1])]
DAY = pd.Timedelta("1D")


def day_type(idx):
    return np.select([(idx.day_of_week == 6) | idx.normalize().isin(HOL), idx.day_of_week == 5], [2, 1], 0)


def exog():
    day = CalendarFourier("D", 4).in_sample(T).values
    week = CalendarFourier("W", 2).in_sample(T).values
    off = np.array([0, 0.5, 1])[day_type(T)]
    c = {"const": np.ones(N), "offday": off}
    for k in range(1, 5):
        sd, cd = day[:, 2 * k - 2], day[:, 2 * k - 1]
        c[f"d_sin{k}"], c[f"d_cos{k}"] = sd, cd
        if k <= 2:
            c[f"off_sin{k}"], c[f"off_cos{k}"] = off * sd, off * cd
    for k in (1, 2):
        c[f"w_sin{k}"], c[f"w_cos{k}"] = week[:, 2 * k - 2], week[:, 2 * k - 1]
    return pd.DataFrame(c).values


X = exog()

# ---------------------------------------------------------------- αποθηκευμένες προβλέψεις (κελιά 44, 53, 66)
idx1 = np.arange(n_train, N)
origins5 = np.arange(n_train, N - 4, 5)
idx5 = (origins5[:, None] + np.arange(5)).ravel()
SCALE = {s: np.abs(Y[s][SEASON:n_train] - Y[s][:n_train - SEASON]).mean() for s in SERIES}
lstm = joblib.load(ROOT / "results/lstm_w10_change.pkl")
tfm = joblib.load(ROOT / "results/timesfm_zero_shot.pkl")
PRED = {}
for s in SERIES:
    paths = np.load(ROOT / f"results/arima_roll/{s}.npz")["paths"]
    for h, ix in ((1, idx1), (5, idx5)):
        PRED[s, h] = {"ARIMA-x": paths[:, 0] if h == 1 else paths[origins5 - n_train].ravel(),
                      "LSTM": lstm[(s, False, h)]["pred"], "LSTM deseason": lstm[(s, True, h)]["pred"],
                      "TimesFM zero-shot": tfm[s]["h1" if h == 1 else "H5"]}
IDX = {1: idx1, 5: idx5}


def mase(s, h, m):
    return np.abs(Y[s][IDX[h]] - PRED[s, h][m]).mean() / SCALE[s]


# Έλεγχος: οι προβλέψεις δίνουν τις τιμές του πίνακα MASE της αναφοράς
TABLE = {"ARIMA-x": (.296, .434, .580, .724, .410, .521), "LSTM": (.295, .418, .561, .723, .396, .538),
         "LSTM deseason": (.365, .524, .605, .717, .435, .546), "TimesFM zero-shot": (.238, .313, .522, .618, .361, .419)}
for m, want in TABLE.items():
    got = [mase(s, h, m) for s in SERIES for h in (1, 5)]
    assert np.allclose(got, want, atol=0.00051), (m, got)
print("MASE: συμφωνεί με τον πίνακα της αναφοράς")


# ---------------------------------------------------------------- βοηθητικά
def comma(v, _=None):
    return f"{v:g}".replace(".", ",").replace("-", "−")


COMMA = FuncFormatter(comma)
DM = mdates.DateFormatter("%d/%m")


def line(c, l, ls="-", lw=1.4, **kw):
    return Line2D([], [], color=c, ls=ls, lw=lw, label=l, **kw)


def model_handles(names):
    return [line(INK, "πραγματική τιμή")] + [line(*[MODELS[m][0], m, MODELS[m][1]]) for m in names]


def heads(axes):
    for a, s in zip(axes[0], SERIES):
        a.set_title(NAME[s])


def ygrid(ax):
    ax.grid(axis="y", color=GRID, lw=0.5)


def shade(ax, days):
    for d in days:
        ax.axvspan(d, d + DAY, color=OFF, lw=0)


def stems(ax, r, band):
    k = np.arange(len(r))
    ax.fill_between(k, -band, band, color=BAND, lw=0)
    if len(r) > 60:
        ax.plot(k, r, color=INK, lw=0.7)
    else:
        ax.vlines(k, 0, r, color=INK, lw=0.8)
        ax.plot(k, r, "o", color=INK, ms=1.8, mew=0)
    ax.axhline(0, color=MUTED, lw=0.5)
    ax.set_xlim(-0.02 * len(r), len(r) * 1.01)
    ax.yaxis.set_major_formatter(COMMA)


def day_lags(ax, n):
    ax.set_xticks([k * SEASON for k in range(n + 1)], range(n + 1))
    ax.grid(axis="x", color="#c9c9c9", ls=":", lw=0.6)


def corr_band(fn, y, lags, **kw):
    r, ci = fn(y, nlags=lags, alpha=0.05, **kw)
    b = ci[:, 1] - r
    b[0] = np.nan                           # στο lag 0 η τιμή είναι 1 εξ ορισμού
    return r, b


# ---------------------------------------------------------------- 1. όλη η περίοδος
def fig_series():
    fig, axes = canvas(3, 1, 0.78, titles=False, sharex=True)
    days = pd.date_range(T[0], T[-1].normalize(), freq="D")
    for ax, s in zip(axes[:, 0], SERIES):
        shade(ax, days[day_type(days) > 0])
        ax.plot(T, df[s], color=INK, lw=0.5)
        ax.axvline(T[n_train], color=RED, lw=0.9, ls="--")
        ax.set_ylabel(NAME[s], fontweight="bold"); ax.set_ylim(0); ax.set_xlim(T[0], T[-1] + DAY / 144)
    axes[0, 0].annotate("test", (T[n_train], 0.80), xycoords=("data", "axes fraction"), xytext=(3, 0),
                        textcoords="offset points", color=RED)
    axes[-1, 0].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
    axes[-1, 0].xaxis.set_major_formatter(DM); axes[-1, 0].set_xlabel("ημερομηνία")
    finish(fig, axes, "01_series.svg")


# ---------------------------------------------------------------- 2. ημερήσιο προφίλ
def fig_profile():
    tr = df.iloc[:n_train]
    prof = tr.groupby([day_type(tr.index), tr.index.hour + tr.index.minute / 60])[SERIES].mean()
    fig, axes = canvas(1, 3, 1.15, legend=True)
    lab = {0: ("εργάσιμη", BLUE), 1: ("Σάββατο", ORANGE), 2: ("Κυριακή ή αργία", AQUA)}
    for ax, s in zip(axes[0], SERIES):
        for k, (_, c) in lab.items():
            ax.plot(prof.loc[k, s], color=c, lw=1.2)
        ax.set_xticks(range(0, 25, 6)); ax.set_xlim(0, 24); ax.set_ylim(0); ygrid(ax)
        ax.set_xlabel("ώρα της ημέρας")
    heads(axes); axes[0, 0].set_ylabel("μέση τιμή")
    finish(fig, axes, "02_profile.svg", [line(c, l) for l, c in lab.values()])


# ---------------------------------------------------------------- 3. ACF / PACF
def fig_acf():
    fig, axes = canvas(4, 3, 0.80, hgap=0.36, wgap=0.14, sharey="row")
    for j, s in enumerate(SERIES):
        y = Y[s][:n_train]
        d = y[SEASON:] - y[:-SEASON]
        stems(axes[0, j], *corr_band(acf, y, 3 * SEASON)); day_lags(axes[0, j], 3)
        stems(axes[1, j], *corr_band(acf, d, WEEK + 12)); day_lags(axes[1, j], 7)
        stems(axes[2, j], *corr_band(acf, d, 36)); stems(axes[3, j], *corr_band(pacf, d, 36, method="ywm"))
        for i, l in enumerate(["ημέρες", "ημέρες", "δεκάλεπτα", "δεκάλεπτα"]):
            axes[i, j].set_xlabel(f"lag ({l})", labelpad=1)
            if i > 1:
                axes[i, j].set_xticks(range(0, 37, 6))
    heads(axes)
    for i, l in enumerate([r"ACF, $y$", r"ACF, $\Delta_{144}y$", r"ACF, $\Delta_{144}y$", r"PACF, $\Delta_{144}y$"]):
        axes[i, 0].set_ylabel(l); axes[i, 0].set_ylim((-0.85, 1.08) if i == 0 else (-0.4, 1.08))
    finish(fig, axes, "03_acf.svg")


def fig_acf_u():
    fig, axes = canvas(2, 3, 0.80, wgap=0.14, sharex=True, sharey=True)
    for j, s in enumerate(SERIES):
        u = sm.OLS(Y[s][:n_train], X[:n_train]).fit().resid
        stems(axes[0, j], *corr_band(acf, u, 36)); stems(axes[1, j], *corr_band(pacf, u, 36, method="ywm"))
        axes[1, j].set_xlabel("lag (δεκάλεπτα)"); axes[1, j].set_xticks(range(0, 37, 6))
    heads(axes); axes[0, 0].set_ylabel(r"ACF, $u_t$"); axes[1, 0].set_ylabel(r"PACF, $u_t$")
    axes[0, 0].set_ylim(-0.15, 1.08)
    finish(fig, axes, "04_acf_u.svg")


# ---------------------------------------------------------------- 4. κατάλοιπα του ARIMA-x (train)
def fig_resid():
    order = {"internet": (1, 1), "sms": (2, 1), "calls": (1, 1)}                # ο πίνακας BIC της αναφοράς
    bic = {"internet": 74733.6, "sms": 57964.0, "calls": 52883.6}
    table = {"internet": (.083, 8.0), "sms": (.066, 3.9), "calls": (.070, 2.9)}  # max |ACF|, κύρτωση
    fig, axes = canvas(3, 3, 0.80, hgap=0.36)
    for j, s in enumerate(SERIES):
        p, q = order[s]
        with warnings.catch_warnings(action="ignore"):
            r = SARIMAX(Y[s][:n_train], exog=X[:n_train], order=(p, 0, q)).fit(disp=False, maxiter=300, cov_type="none")
        e = r.resid[2 * SEASON:]
        m, k = np.abs(acf(e, nlags=SEASON + 10)[1:]).max(), stats.kurtosis(e)
        assert abs(r.bic - bic[s]) < 2 and abs(m - table[s][0]) < 0.0015 and abs(k - table[s][1]) < 0.11
        a, b, c = axes[:, j]
        a.plot(T[2 * SEASON:n_train], e, color=INK, lw=0.3)
        a.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(5, 15, 25))); a.xaxis.set_major_formatter(DM)
        a.set_xlabel("ημερομηνία", labelpad=1)
        stems(b, *corr_band(acf, e, WEEK + 12)); b.lines[0].set_linewidth(0.45)
        day_lags(b, 7); b.set_ylim(-0.11, 0.11); b.set_xlabel("lag (ημέρες)", labelpad=1)
        (tq, o), (sl, ic, _) = stats.probplot(e)
        c.plot(tq, sl * tq + ic, color=RED, lw=0.9)
        c.plot(tq, o, "o", color=INK, ms=1.3, mew=0, rasterized=True)
        c.xaxis.set_major_locator(MultipleLocator(2)); c.xaxis.set_major_formatter(COMMA)
        c.set_xlabel("ποσοστημόρια κανονικής")
    heads(axes)
    for i, l in enumerate(["κατάλοιπα", "ACF", "Q-Q plot"]):
        axes[i, 0].set_ylabel(l)
    finish(fig, axes, "05_resid.svg")


# ---------------------------------------------------------------- 5. test: όλη η περίοδος, λεπτομέρεια, MASE ανά ημέρα
TEST_HOL = HOL[HOL >= T[n_train]]


def low(s, h, names):
    """Κάτω όριο άξονα: 0, ή λίγο πιο κάτω αν κάποιο μοντέλο δίνει αρνητικές προβλέψεις."""
    return min(0, 1.05 * min(PRED[s, h][m].min() for m in names))


def fig_test():
    fig, axes = canvas(3, 2, 0.92, legend=True, sharex=True, sharey="row", wgap=0.14)
    names = ("ARIMA-x", "LSTM", "TimesFM zero-shot")
    for i, s in enumerate(SERIES):
        for j, h in enumerate((1, 5)):
            ax = axes[i, j]
            shade(ax, TEST_HOL)
            ax.plot(T[IDX[h]], Y[s][IDX[h]], color=INK, lw=1.1)
            for m in names:
                ax.plot(T[IDX[h]], PRED[s, h][m], color=MODELS[m][0], lw=0.6)
            ax.set_xlim(T[n_train], T[-1] + DAY / 144)
        axes[i, 0].set_ylabel(NAME[s], fontweight="bold"); axes[i, 0].set_ylim(low(s, 5, names))
    axes[0, 0].set_title("short-term, $h = 1$", fontweight="normal")
    axes[0, 1].set_title("long-term, $H = 5$", fontweight="normal")
    for ax in axes[-1]:
        ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(17, 20, 23, 26, 29)))
        ax.xaxis.set_major_formatter(DM); ax.set_xlabel("ημερομηνία")
    finish(fig, axes, "06_test.svg", model_handles(names))


def fig_zoom():
    fig, axes = canvas(2, 3, 1.0, legend=True, hgap=0.22)
    periods = [("2013-12-24 12:00", "2013-12-27"), ("2013-12-31 12:00", "2014-01-01 12:00")]
    for j, s in enumerate(SERIES):
        for i, (a, b) in enumerate(periods):
            ax, t = axes[i, j], T[idx5]
            k = (t >= a) & (t <= b)
            ax.plot(t[k], Y[s][idx5][k], color=INK, lw=1.5)
            for m, (c, ls) in MODELS.items():
                ax.plot(t[k], PRED[s, 5][m][k], color=c, ls=ls, lw=0.9)
            ax.set_xlim(pd.Timestamp(a), pd.Timestamp(b)); ygrid(ax)
            ax.set_ylim(min(0, 1.05 * min(PRED[s, 5][m][k].min() for m in MODELS)))
        axes[0, j].set_xticks(pd.to_datetime(["2013-12-25", "2013-12-26"])); axes[0, j].xaxis.set_major_formatter(DM)
        axes[1, j].set_xticks(pd.to_datetime(["2013-12-31 18:00", "2014-01-01 00:00", "2014-01-01 06:00"]))
        axes[1, j].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M")); axes[1, j].set_xlabel("ώρα")
    heads(axes); axes[0, 0].set_ylabel("Χριστούγεννα"); axes[1, 0].set_ylabel("Πρωτοχρονιά")
    finish(fig, axes, "07_zoom.svg", model_handles(MODELS))


def fig_daily():
    fig, axes = canvas(2, 3, 0.80, legend=True, sharex=True, sharey="col")
    for j, s in enumerate(SERIES):
        for i, h in enumerate((1, 5)):
            ax = axes[i, j]
            shade(ax, TEST_HOL)
            for m, (c, ls) in MODELS.items():
                e = pd.Series(np.abs(Y[s][IDX[h]] - PRED[s, h][m]) / SCALE[s]).groupby(T[IDX[h]].normalize()).mean()
                ax.plot(e.index + DAY / 2, e.values, color=c, ls=ls, lw=1.1, marker="o", ms=2.2,
                        mfc="white" if m == "LSTM deseason" else c, mew=0.7)
            ax.set_xlim(T[n_train], T[-1] + DAY / 144); ygrid(ax)
            ax.yaxis.set_major_formatter(COMMA)
        axes[0, j].set_ylim(0, 1.06 * max(ln.get_ydata().max() for a in axes[:, j] for ln in a.lines))
        axes[1, j].xaxis.set_major_locator(mdates.DayLocator(bymonthday=(17, 22, 27))); axes[1, j].xaxis.set_major_formatter(DM)
        axes[1, j].set_xlabel("ημερομηνία")
    heads(axes); axes[0, 0].set_ylabel("MASE, $h = 1$"); axes[1, 0].set_ylabel("MASE, $H = 5$")
    finish(fig, axes, "08_daily.svg", model_handles(MODELS)[1:])


# ---------------------------------------------------------------- 6. διαστήματα πρόβλεψης 95%, h = 1 (κελί 83)
def intervals(s):
    z, q = 1.959964, tfm[s]["q_h1"]
    r = np.load(ROOT / f"results/arima_roll/{s}.npz")
    sg = (q[:, 8] - q[:, 0]) / (2 * 1.281552)
    return {"ARIMA-x": (r["paths"][:, 0], z * r["sigma"]), "TimesFM zero-shot": (q[:, 4], z * sg)}


def fig_pi():
    fig, axes = canvas(3, 4, 0.80, legend=True, wgap=0.12, sharey="row", sharex="col")
    periods = [("2013-12-18", "2013-12-20"), ("2013-12-24", "2013-12-26")]
    y_, t = {s: Y[s][idx1] for s in SERIES}, T[idx1]
    for i, s in enumerate(SERIES):
        for n, (m, (mid, hw)) in enumerate(intervals(s).items()):
            for p, (a, b) in enumerate(periods):
                ax, y = axes[i, 2 * p + n], y_[s]
                end = pd.Timestamp(b) + DAY
                k = (t >= a) & (t < end)
                ax.fill_between(t[k], (mid - hw)[k], (mid + hw)[k], color=MODELS[m][0], alpha=0.35, lw=0)
                ax.plot(t[k], y[k], color=INK, lw=0.8)
                out = k & (np.abs(y - mid) > hw)
                ax.plot(t[out], y[out], "o", color=RED, ms=2.2, mew=0)
                ax.axhline(0, color=MUTED, lw=0.5)
                ax.set_xlim(pd.Timestamp(a), end)
                ax.xaxis.set_major_locator(mdates.DayLocator()); ax.xaxis.set_major_formatter(DM)
                for lab in ax.get_xticklabels():
                    lab.set_ha("left")
                ax.set_xticks(pd.date_range(a, b, freq="D"))
        axes[i, 0].set_ylabel(NAME[s], fontweight="bold")
    for k, d in enumerate(["εργάσιμες", "εργάσιμες", "Χριστούγεννα", "Χριστούγεννα"]):
        axes[0, k].set_title(f"{['ARIMA-x', 'TimesFM'][k % 2]}, {d}", fontweight="normal")
    finish(fig, axes, "09_intervals.svg",
           [line(INK, "πραγματική τιμή"), Patch(color=ORANGE, alpha=0.35, lw=0, label="95% ARIMA-x"),
            Patch(color=AQUA, alpha=0.35, lw=0, label="95% TimesFM zero-shot"),
            Line2D([], [], color=RED, marker="o", ms=3, ls="", label="εκτός διαστήματος")])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in (fig_series, fig_profile, fig_acf, fig_acf_u, fig_resid, fig_test, fig_zoom, fig_daily, fig_pi):
        f()
