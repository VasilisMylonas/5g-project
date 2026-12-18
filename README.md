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

The main results (`results/lstm_w10_change.pkl`, `results/timesfm_zero_shot.pkl`, `results/arima_roll/`) come from `notebook.ipynb`.
The predictions of the fine-tuned TimesFM were not saved: `results/frozen_finetuned.json` holds its metrics as printed in the report, and `make_tables.py` uses
`results/timesfm_finetuned.pkl` instead as soon as it exists (same format as `timesfm_zero_shot.pkl`).
