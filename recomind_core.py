"""RecoMind core: loads the Part 3 artifacts and answers every question the web app asks.

No Streamlit imports here, so everything in this file can be tested on its own.

Expected folder layout (see README.md):
    data/train.parquet, data/val.parquet            reviews written by Part 1 (unchanged)
    data/aspect_feats.npz                           aspect cache written by Part 2 / Part 3
    data/app_artifacts/                             written by Part 3 section 10
    data/test_results_v3.csv ... (optional)         evaluation tables written by Part 3
    data/sentiment_preds.parquet (optional)         per-review output of your own sentiment model
"""
from __future__ import annotations

import html
import json
import os
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp

SIGNALS = ["knn", "ease", "svd", "content", "aspect", "pop"]

SIGNAL_SHORT = {
    "knn": "Item-item CF",
    "ease": "EASE CF",
    "svd": "Matrix factorisation",
    "content": "Review embeddings",
    "aspect": "Aspect sentiment",
    "pop": "Popularity",
}
SIGNAL_TEXT = {
    "knn": "Customers who reviewed the same products as you also liked it (item-item collaborative filtering).",
    "ease": "It fits the co-review patterns learned from all customers (EASE collaborative filtering).",
    "svd": "It matches the latent taste factors found in customers' histories (matrix factorisation).",
    "content": "Its reviews read like the reviews of products you rated highly (text embeddings).",
    "aspect": "Customers praise it on the aspects you write about most (aspect-level sentiment).",
    "pop": "It is popular among customers overall.",
}

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def clean_text(s: str) -> str:
    return _WS.sub(" ", html.unescape(_TAG.sub(" ", s or ""))).strip()


def zs(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-9)


def opinion_label(mean_sentiment: float) -> str:
    if mean_sentiment >= 0.25:
        return "Mostly positive"
    if mean_sentiment <= -0.10:
        return "Mostly negative"
    return "Mixed"


# --------------------------------------------------------------------------- loading
def load_reviews(data_dir: str) -> pd.DataFrame:
    tr = pd.read_parquet(os.path.join(data_dir, "train.parquet"))
    va = pd.read_parquet(os.path.join(data_dir, "val.parquet"))
    keep = [c for c in ["Id", "UserId", "ProductId", "Score", "Summary", "Text", "Time"] if c in tr.columns]
    rev = pd.concat([tr[keep], va[keep]], ignore_index=True)     # same order as the Part 2 / Part 3 `rev`
    rev["Summary"] = rev["Summary"].fillna("").map(clean_text)
    rev["Text"] = rev["Text"].fillna("").map(clean_text)
    if "Time" in rev.columns:
        t = rev["Time"]
        rev["date"] = pd.to_datetime(t, unit="s", errors="coerce") if pd.api.types.is_numeric_dtype(t) \
            else pd.to_datetime(t, errors="coerce")
    return rev


def load_aspects(data_dir: str, rev: pd.DataFrame):
    z = np.load(os.path.join(data_dir, "aspect_feats.npz"), allow_pickle=True)
    if len(z["ids"]) != len(rev) or not np.array_equal(z["ids"], rev.Id.values):
        raise ValueError(
            "aspect_feats.npz does not match train.parquet + val.parquet (different rows or order). "
            "Copy the aspect_feats.npz that was written next to the same Part 1 files."
        )
    return z["cnt"].astype(np.float32), z["sm"].astype(np.float32)


def vader_sentiment(rev: pd.DataFrame, cache_path: str | None = None) -> pd.DataFrame:
    if cache_path and os.path.exists(cache_path):
        c = pd.read_parquet(cache_path)
        if len(c) == len(rev) and np.array_equal(c["Id"].values, rev.Id.values):
            return c
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    an = SentimentIntensityAnalyzer()
    comp = np.array([an.polarity_scores(f"{s}. {t[:1000]}")["compound"] for s, t in zip(rev.Summary, rev.Text)],
                    dtype=np.float32)
    label = np.where(comp >= 0.05, "positive", np.where(comp <= -0.05, "negative", "neutral"))
    out = pd.DataFrame({"Id": rev.Id.values, "label": label, "score": comp, "confidence": np.nan})
    if cache_path:
        try:
            out.to_parquet(cache_path, index=False)
        except Exception:
            pass
    return out


def load_sentiment(data_dir: str, rev: pd.DataFrame):
    """Use your own model's predictions if sentiment_preds.parquet exists, otherwise a VADER baseline."""
    p = os.path.join(data_dir, "sentiment_preds.parquet")
    if os.path.exists(p):
        pr = pd.read_parquet(p)
        if "Id" not in pr.columns or "label" not in pr.columns:
            raise ValueError("sentiment_preds.parquet needs columns Id and label (optional: score, confidence).")
        pr = pr.drop_duplicates("Id").set_index("Id")
        lab = rev.Id.map(pr["label"]).astype(str).str.lower().str.strip()
        if rev.Id.map(pr["label"]).isna().any():
            raise ValueError("sentiment_preds.parquet has no prediction for some reviews.")

        def norm(x):
            for full in ("positive", "negative", "neutral"):
                if x.startswith(full[:3]):
                    return full
            raise ValueError(f"Unknown sentiment label '{x}' (use positive / neutral / negative).")

        out = pd.DataFrame({
            "label": lab.map(norm).values,
            "score": rev.Id.map(pr["score"]).values if "score" in pr.columns else np.nan,
            "confidence": rev.Id.map(pr["confidence"]).values if "confidence" in pr.columns else np.nan,
        })
        return out, "your sentiment model (sentiment_preds.parquet)"
    out = vader_sentiment(rev, os.path.join(data_dir, "vader_sentiment_cache.parquet"))
    return out[["label", "score", "confidence"]].reset_index(drop=True), "VADER lexicon baseline"


# --------------------------------------------------------------------------- engine
class Engine:
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        art = os.path.join(data_dir, "app_artifacts")
        need = ["static.npz", "models.npz", "Rpos.npz", "Rsen.npz", "seen.npz", "config.json"]
        missing = [f"app_artifacts/{f}" for f in need if not os.path.exists(os.path.join(art, f))]
        for f in ["train.parquet", "val.parquet", "aspect_feats.npz"]:
            if not os.path.exists(os.path.join(data_dir, f)):
                missing.append(f)
        if missing:
            raise FileNotFoundError(
                f"Missing files in '{data_dir}': {', '.join(missing)}. "
                "Run Part 3 (section 10) and copy its outputs here; see README.md."
            )
        s = np.load(os.path.join(art, "static.npz"), allow_pickle=False)
        m = np.load(os.path.join(art, "models.npz"), allow_pickle=False)
        self.E, self.Qasp, self.g_asp = s["E"], s["Qasp"], s["g_asp"]
        self.items = s["items"].astype(str)
        self.users = s["users"].astype(str)
        self.aspects = [str(a) for a in s["aspects"]]
        self.S, self.B, self.V, self.pop, self.UA = m["S"], m["B"], m["V"], m["pop"], m["UA"]
        self.Rpos = sp.load_npz(os.path.join(art, "Rpos.npz")).tocsr()
        self.Rsen = sp.load_npz(os.path.join(art, "Rsen.npz")).tocsr()
        self.seen = sp.load_npz(os.path.join(art, "seen.npz")).tocsr()
        self.cfg = json.load(open(os.path.join(art, "config.json")))
        self.weights = {k: float(v) for k, v in self.cfg["weights"].items()}
        self.alpha_user = float(self.cfg.get("ALPHA_USER", 5.0))
        self.iidx = {p: i for i, p in enumerate(self.items)}
        self.uidx = {u: i for i, u in enumerate(self.users)}
        nU, nI = len(self.users), len(self.items)
        assert self.Rpos.shape == (nU, nI) and self.seen.shape == (nU, nI), "artifact shapes do not agree"
        assert self.E.shape[0] == nI and self.S.shape == (nI, nI) and self.B.shape == (nI, nI)

        # reviews + aspects + sentiment, all row-aligned
        self.rev = load_reviews(data_dir)
        self.CNT, self.SM = load_aspects(data_dir, self.rev)
        sent, self.sent_source = load_sentiment(data_dir, self.rev)
        self.rev["label"] = sent["label"].values
        self.rev["sent_score"] = sent["score"].values
        self.rev["sent_conf"] = sent["confidence"].values
        self.rows_by_pid = {k: np.asarray(v) for k, v in self.rev.groupby("ProductId").indices.items()}
        self.rows_by_user = {k: np.asarray(v) for k, v in self.rev.groupby("UserId").indices.items()}
        self.item_table = self._build_item_table()
        self.items_list = [p for p in self.items if p in self.item_table.index]
        self._kw = None
        self.names = self._load_names()
        self._titles = self._build_titles()

        hist = np.asarray(self.seen.sum(1)).ravel()
        rng = np.random.default_rng(42)
        cand = np.where((hist >= 5) & (hist <= 20))[0]
        pick = rng.choice(cand, size=min(40, len(cand)), replace=False) if len(cand) else np.array([], int)
        self.demo_users = [(str(self.users[i]), int(hist[i])) for i in sorted(pick)]

    # ---- product titles (the dataset has IDs only, so titles come from the reviews)
    def _load_names(self) -> dict:
        p = os.path.join(self.data_dir, "product_names.csv")
        if not os.path.exists(p):
            return {}
        d = pd.read_csv(p)
        return dict(zip(d["ProductId"].astype(str), d["name"].astype(str)))

    def _build_titles(self) -> dict:
        from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS

        generic = {"love", "loved", "great", "good", "best", "product", "products", "buy", "bought", "amazon", "order",
                   "ordered", "price", "like", "just", "really", "taste", "tastes", "flavor", "flavors", "tried", "got",
                   "use", "used", "little", "nice", "time", "eat", "box", "bag", "pack", "store", "ve", "don", "does",
                   "way", "make", "made", "much", "better", "will", "would", "year", "years", "day", "days", "bit",
                   "quality", "delicious", "recommend", "highly", "perfect", "food", "free", "br", "href", "http", "www",
                   "com", "week", "weeks", "months", "month", "ordering", "purchase", "purchased", "enjoy", "enjoyed",
                   "everyone", "family", "味"}
        stop = list(ENGLISH_STOP_WORDS | generic)
        docs = self.rev.groupby("ProductId").apply(
            lambda g: (" ".join(g.Summary) + " " + " ".join(g.Text.str.slice(0, 600))).lower(), include_groups=False)
        tv = TfidfVectorizer(stop_words=stop, sublinear_tf=True, min_df=2, max_df=0.15,
                             token_pattern=r"(?u)\b[a-z][a-z]{3,}\b")
        X = tv.fit_transform(docs.values).tocsr()
        vocab = np.array(tv.get_feature_names_out())
        out, used = {}, {}
        for r, pid in enumerate(docs.index):
            row = X.getrow(r)
            top = row.indices[np.argsort(-row.data)[:3]]
            words = [w for w in vocab[top]]
            out[pid] = " · ".join(w.title() for w in words) if words else pid
        return out

    def has_real_name(self, pid: str) -> bool:
        return pid in self.names

    def title(self, pid: str) -> str:
        if pid in self.names:
            return self.names[pid]
        return self._titles.get(pid, pid)

    # ---- item statistics
    def _build_item_table(self) -> pd.DataFrame:
        rev = self.rev[self.rev.ProductId.isin(self.iidx)]
        tab = rev.groupby("ProductId").agg(n_reviews=("Score", "size"), avg_rating=("Score", "mean"))
        ct = pd.crosstab(rev.ProductId, rev.label).reindex(tab.index).fillna(0)
        for lab in ["positive", "neutral", "negative"]:
            tab[f"{lab}_n"] = ct[lab] if lab in ct.columns else 0
            tab[f"{lab}_share"] = tab[f"{lab}_n"] / tab["n_reviews"]
        gpos = float((rev.label == "positive").mean())
        tab["positive_adj"] = (tab["positive_n"] + 5 * gpos) / (tab["n_reviews"] + 5)
        return tab

    def trending(self, months: int = 12) -> tuple[pd.DataFrame, str]:
        """Most-reviewed in the last `months` of the data when timestamps exist, else most reviewed overall."""
        if "date" in self.rev.columns and self.rev["date"].notna().any():
            end = self.rev["date"].max()
            recent = self.rev[(self.rev["date"] > end - pd.DateOffset(months=months)) & self.rev.ProductId.isin(self.iidx)]
            n = recent.groupby("ProductId").size().sort_values(ascending=False)
            if len(n):
                return self.item_table.loc[n.index].assign(recent_reviews=n), f"Trending (most reviews in the last {months} months of the data)"
        return self.item_table.sort_values("n_reviews", ascending=False), "Most reviewed"

    # ---- aspects
    def product_aspects(self, pid: str) -> pd.DataFrame:
        idx = self.rows_by_pid.get(pid, np.array([], int))
        cnt, sm = self.CNT[idx], self.SM[idx]
        rows = []
        for j, a in enumerate(self.aspects):
            c = cnt[:, j].sum()
            if c > 0:
                mean = float(sm[:, j].sum() / c)
                rows.append({"aspect": a, "mentions": int(c), "pct_reviews": float((cnt[:, j] > 0).mean()),
                             "mean_sentiment": mean, "opinion": opinion_label(mean)})
        cols = ["aspect", "mentions", "pct_reviews", "mean_sentiment", "opinion"]
        return pd.DataFrame(rows, columns=cols).sort_values("mentions", ascending=False).reset_index(drop=True)

    def review_aspects(self, row: int) -> list[str]:
        out = []
        for j in np.where(self.CNT[row] > 0)[0]:
            m = self.SM[row, j] / self.CNT[row, j]
            out.append(f"{self.aspects[j]} ({m:+.2f})")
        return out

    def corpus_aspects(self) -> pd.DataFrame:
        cnt, sm = self.CNT, self.SM
        rows = []
        for j, a in enumerate(self.aspects):
            c = cnt[:, j].sum()
            rows.append({"aspect": a, "pct_reviews": float((cnt[:, j] > 0).mean()),
                         "mean_sentiment": float(sm[:, j].sum() / c) if c else np.nan})
        return pd.DataFrame(rows).sort_values("pct_reviews", ascending=False).reset_index(drop=True)

    def themes(self, pid: str, top: int = 3) -> list[str]:
        idx = self.rows_by_pid.get(pid, np.array([], int))
        if len(idx) == 0:
            return []
        share = (self.CNT[idx] > 0).mean(0)
        return [self.aspects[j] for j in np.argsort(-share)[:top] if share[j] > 0]

    # ---- similarity (model 3: review embeddings)
    def similar(self, pid: str, k: int = 10) -> pd.DataFrame:
        i = self.iidx[pid]
        sims = self.E @ self.E[i]
        sims[i] = -np.inf
        order = np.argsort(-sims)[:k]
        mine = set(self.themes(pid, 4))
        rows = []
        for j in order:
            p = self.items[j]
            common = [a for a in self.themes(p, 4) if a in mine]
            r = self.item_table.loc[p] if p in self.item_table.index else None
            rows.append({"product": p, "similarity": float(sims[j]),
                         "avg_rating": float(r.avg_rating) if r is not None else np.nan,
                         "n_reviews": int(r.n_reviews) if r is not None else 0,
                         "positive_share": float(r.positive_share) if r is not None else np.nan,
                         "common_themes": common})
        return pd.DataFrame(rows)

    # ---- recommendation (models 1-4 combined)
    def user_W(self, ub: np.ndarray) -> np.ndarray:
        ua = self.UA[ub]
        return (ua + self.alpha_user * self.g_asp) / (ua.sum(1, keepdims=True) + self.alpha_user)

    def signal(self, name: str, ub: np.ndarray) -> np.ndarray:
        if name == "pop":
            return self.pop[None, :]
        if name == "knn":
            return np.asarray(self.Rpos[ub] @ self.S)
        if name == "ease":
            return np.asarray(self.Rpos[ub] @ self.B)
        if name == "svd":
            return np.asarray((self.Rpos[ub] @ self.V) @ self.V.T)
        if name == "content":
            P = np.asarray(self.Rsen[ub] @ self.E)
            P = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)
            return P @ self.E.T
        if name == "aspect":
            return self.user_W(ub) @ self.Qasp.T
        raise ValueError(name)

    def model_picks(self, user_id: str, k: int = 5) -> dict:
        """Top-k unseen products from each individual model, for the model-by-model comparison page."""
        u = self.uidx[user_id]
        ub = np.array([u])
        seen = self.seen[u].toarray().ravel().astype(bool)
        cand = np.where(~seen)[0]
        out = {}
        for n in SIGNALS:
            z = zs(np.asarray(self.signal(n, ub), dtype=np.float32))[0]
            order = cand[np.argsort(-z[cand])][:k]
            out[n] = [(self.items[i], float(z[i])) for i in order]
        return out

    def user_history(self, user_id: str) -> pd.DataFrame:
        idx = self.rows_by_user.get(user_id, np.array([], int))
        h = self.rev.iloc[idx][["ProductId", "Score", "Summary"]].copy()
        return h.reset_index(drop=True)

    def user_interests(self, user_id: str, top: int = 3) -> list[str]:
        w = self.user_W(np.array([self.uidx[user_id]]))[0]
        return [self.aspects[j] for j in np.argsort(-w)[:top]]

    def recommend(self, user_id: str, k: int = 10) -> list[dict]:
        if user_id not in self.uidx:
            raise KeyError(user_id)
        u = self.uidx[user_id]
        ub = np.array([u])
        w = {n: v for n, v in self.weights.items() if v > 0}
        Z = {n: zs(np.asarray(self.signal(n, ub), dtype=np.float32))[0] for n in w}
        comb = np.zeros(len(self.items), np.float32)
        for n, v in w.items():
            comb += v * Z[n]
        seen = self.seen[u].toarray().ravel().astype(bool)
        cand = np.where(~seen)[0]
        order = cand[np.argsort(-comb[cand])][:k]
        cand_sorted = np.sort(comb[cand])
        hist = np.where(seen)[0]
        Wu = self.user_W(ub)[0]
        out = []
        for rank, i in enumerate(order, 1):
            contrib = {n: float(w[n] * Z[n][i]) for n in w}
            reasons = [(n, c) for n, c in sorted(contrib.items(), key=lambda t: -t[1]) if c > 0][:3]
            # explanation only (the score itself is unchanged): rank aspects by how far this product is above the
            # catalogue average on an aspect the customer writes about, so 'taste' does not top every list
            a_con = Wu * (self.Qasp[i] - self.Qasp.mean(0))
            aspects = [(self.aspects[j], float(self.Qasp[i, j])) for j in np.argsort(-a_con)[:2]
                       if a_con[j] > 0 and self.Qasp[i, j] > 0]
            sim_to = None
            if len(hist):
                sims = self.E[hist] @ self.E[i]
                j = int(np.argmax(sims))
                sim_to = (self.items[hist[j]], float(sims[j]))
            out.append({
                "rank": rank, "product": self.items[i], "score": float(comb[i]),
                "percentile": float(np.searchsorted(cand_sorted, comb[i]) / max(len(cand_sorted), 1)),
                "n_candidates": int(len(cand)), "contributions": contrib, "reasons": reasons,
                "aspects": aspects, "similar_to": sim_to,
            })
        return out

    # ---- review analytics
    def keywords(self, n: int = 15):
        if self._kw is not None:
            return self._kw
        from sklearn.feature_extraction.text import CountVectorizer

        pos = (self.rev.label == "positive").values
        neg = (self.rev.label == "negative").values
        if pos.sum() == 0 or neg.sum() == 0:
            self._kw = (pd.DataFrame(columns=["word", "z"]), pd.DataFrame(columns=["word", "z"]))
            return self._kw
        cv = CountVectorizer(stop_words="english", min_df=10, max_features=20000,
                             token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']+\b")
        X = cv.fit_transform(self.rev.Text.str.slice(0, 1500))
        yp = np.asarray(X[pos].sum(0)).ravel().astype(float)
        yn = np.asarray(X[neg].sum(0)).ravel().astype(float)
        a = 0.5
        a0 = a * len(yp)
        d = np.log((yp + a) / (yp.sum() + a0 - yp - a)) - np.log((yn + a) / (yn.sum() + a0 - yn - a))
        z = d / np.sqrt(1 / (yp + a) + 1 / (yn + a))
        words = np.array(cv.get_feature_names_out())
        top_p, top_n = np.argsort(-z)[:n], np.argsort(z)[:n]
        self._kw = (pd.DataFrame({"word": words[top_p], "z": z[top_p]}),
                    pd.DataFrame({"word": words[top_n], "z": -z[top_n]}))
        return self._kw

    def monthly(self, min_reviews: int = 50):
        if "date" not in self.rev.columns:
            return None
        d = self.rev.dropna(subset=["date"])
        if d.empty:
            return None
        g = d.groupby(d["date"].dt.to_period("M")).agg(
            reviews=("Score", "size"), avg_rating=("Score", "mean"),
            positive_share=("label", lambda s: float((s == "positive").mean())))
        g = g[g.reviews >= min_reviews]
        g.index = g.index.to_timestamp()
        return g if len(g) >= 3 else None

    def read_csv(self, name: str):
        for base in [self.data_dir, os.path.join(self.data_dir, "part3")]:
            p = os.path.join(base, name)
            if os.path.exists(p):
                return pd.read_csv(p)
        return None
