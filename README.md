# Milan traffic forecasting

Forecasting Internet, SMS and call activity for Milan grid 5060.

## Data

Download from [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/EGZHFV) using Python 3.11+ on Linux or macOS:

```bash
python3 download_dataset.py --workers 8
```

Saves `data/grid5060_rows.tsv`. Rerunning resumes from verified days. The initial transfer is about 21 GB; only the selected grid is stored. Adjust `--workers` for your connection, or add `--full` to keep all daily files.

## Notebook

Open `notebook.ipynb` after downloading. Use the Jupyter environment specified in `requirements.txt`, then install its extra packages as described there.

## Reproducing the report

Everything in the report is derived from cached results in `results/`, in three steps, and none of them trains a model:

```
results/  --make_tables.py-->  report/tables/*.typ  --\
results/  --make_figs.py---->  report/figs/*.svg    ----> typst compile main.typ  -->  report/main.pdf
```

```bash
make            # tables + figures + PDF  (needs numpy pandas matplotlib statsmodels scipy joblib holidays, and the typst CLI)
make tables     # only the tables: report/tables/*.typ, imported by main.typ (no numbers are typed by hand)
make figs       # only the figures
make check      # Diebold-Mariano significance tests
```

Training is separate and never runs as part of `make`. Every network or fit is saved as soon as it finishes, so an interrupted run resumes where it stopped:

```bash
make train-lstm SEEDS=3 W=144    # extra LSTM runs into results/extra/ (needs torch)
make train-dropout               # dropout study
make train-arima                 # ARIMA / SARIMA / ARIMA-x fitted once on train
```

`make train-all` trains every model and evaluates it on the test set (slow, needs torch and `timesfm`; run it on a machine with enough cores):
it executes `notebook.ipynb` with `RETRAIN=1` (ARIMA-x, w=10 LSTMs, TimesFM zero-shot and fine-tuned; the executed copy goes to `build/`), then the extra LSTM runs for
w=10 and w=144 with `SEEDS` seeds, then ARIMA / SARIMA / ARIMA-x. Afterwards `make` rebuilds the tables, figures and report.

Held-out data is used only for early stopping (LSTM, TimesFM fine-tuning). Nothing is chosen with it: the raw and de-seasonalised LSTM, and zero-shot and fine-tuned TimesFM, are all reported on the test set.

The notebook also writes `results/timesfm_zero_shot.pkl` and `results/timesfm_finetuned.pkl`, which the tables and figures read. Until `timesfm_finetuned.pkl`
exists, the fine-tuned rows come from `results/frozen_finetuned.json` (the numbers printed in the earlier report), and `make_tables.py` says so.
