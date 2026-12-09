# RecoMind - Intelligent Product Discovery

Streamlit app on top of your Part 1-3 notebooks. All numbers shown come from your data and models.

## 1. Put the files in a `data/` folder next to `app.py`

From your Drive folder `Amazon_reccomendation_system/outputs`:

```
data/train.parquet
data/val.parquet
data/aspect_feats.npz                 (copied into outputs/part3 by Part 3)
data/app_artifacts/                   (whole folder from outputs/part3/app_artifacts)
data/test_results_v3.csv              (optional, shown on How It Works)
data/test_significance_v3.csv         (optional)
data/sentiment_preds.parquet          (optional, see below)
```

Use the same `train.parquet`/`val.parquet` that Part 3 ran on. The app checks that `aspect_feats.npz` matches them.

## 2. Run

```
pip install -r requirements.txt
streamlit run app.py
```

Use another folder with `RECOMIND_DATA=/path/to/data streamlit run app.py`.

## Sentiment labels

Without `sentiment_preds.parquet` the app labels reviews with VADER (a lexicon baseline) and says so on every page.
To show your own sentiment model, save a parquet with columns `Id`, `label` (positive / neutral / negative) and
optionally `score` and `confidence`, one row per review in train + val, and put it in `data/`.

## Deploying

Streamlit Community Cloud: push `app.py`, `recomind_core.py`, `requirements.txt` and the `data/` folder to a GitHub
repo. Check the license of the Amazon Fine Food Reviews data before publishing review text publicly.
