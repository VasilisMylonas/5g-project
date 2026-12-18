# Reproducing the report.  `make` builds everything from cached results and never trains a model.
#
#   make            tables + figures + report PDF, from the cached results in results/
#   make train-...  optional: (re)creates cached results; slow, run it explicitly
#
# Python needs: numpy pandas matplotlib statsmodels scipy joblib holidays (+ torch for the train-* targets).
# The report needs the `typst` CLI (https://typst.app) and network access once, for the `ilm` template.

PY     ?= python3
TYPST  ?= typst
SEEDS  ?= 3
W      ?= 144

CACHE  := $(wildcard results/*.pkl results/arima_roll/*.npz) results/frozen_finetuned.json

.PHONY: all tables figs report check data train-all train-notebook train-lstm train-arima train-dropout clean

all: tables figs report

# ---- derived artefacts (cheap, deterministic) ----------------------------------------------
tables: report/tables/mase.typ
report/tables/mase.typ: report/make_tables.py report/make_figs.py $(CACHE) $(wildcard results/extra/*.pkl)
	$(PY) report/make_tables.py

figs: report/figs/01_series.svg
report/figs/01_series.svg: report/make_figs.py $(CACHE)
	$(PY) report/make_figs.py

report: tables figs
	cd report && $(TYPST) compile main.typ main.pdf --font-path fonts

check:                                  # significance tests (Diebold-Mariano), printed
	$(PY) report/significance.py

# ---- raw data ---------------------------------------------------------------------------------
data:                                   # about 21 GB transferred, resumes where it stopped
	$(PY) download_dataset.py --workers 8

# ---- training (slow, never part of `all`; every network is saved as soon as it finishes) -------
# Extra LSTM runs: SEEDS seeds of window W, raw and deseason, h=1 and H=5, all three series.
# Resumable: networks that already exist in results/extra/ are skipped.
train-lstm:
	$(PY) report/extra_experiments.py lstm $(SEEDS) $(W)

train-dropout:                          # dropout 0, 0.2, 0.3, 0.5 with 3 seeds (w = 10)
	$(PY) report/extra_experiments.py dropout

train-arima:                            # SARIMA / ARIMA-x / ARIMA once on train, then only filtered on test
	for s in internet sms calls; do for m in pure sarima arimax; do $(PY) report/extra_experiments.py arima $$s $$m; done; done

# The main results come from notebook.ipynb. RETRAIN=1 makes it retrain everything instead of loading the cache:
#   ARIMA-x grid and rolling refits (hours), the w=10 LSTMs, TimesFM zero-shot and fine-tuned (needs `timesfm`).
# The executed copy goes to build/, the notebook itself is not modified. All models are evaluated on the test set there.
train-notebook:
	mkdir -p build && RETRAIN=1 jupyter nbconvert --to notebook --execute notebook.ipynb \
	    --output-dir build --output executed.ipynb --ExecutePreprocessor.timeout=-1

# Everything that has to be trained: the notebook models plus the extra runs (LSTM w=10 and w=144 with seeds, ARIMA/SARIMA/ARIMA-x).
# Slow. Afterwards `make` rebuilds the tables, figures and report from the new results.
train-all: train-notebook
	$(MAKE) train-lstm W=10
	$(MAKE) train-lstm W=144
	$(MAKE) train-arima

clean:                                  # removes only derived files
	rm -f report/tables/*.typ report/main.pdf
	rm -rf build
