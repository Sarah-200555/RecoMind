"""
RecoMind - Amazon Fine Food Reviews storefront with explainable hybrid recommendations.
"""
import requests
from PIL import Image
from io import BytesIO
import streamlit as st
from huggingface_hub import hf_hub_download
HF_REPO_ID = "SSarah15/amazon-reviews-dataset"
import hashlib
import os
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

st.set_page_config(page_title="RecoMind", page_icon="🛒", layout="wide")

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
ASPECTS = {
    "Taste & Flavor": ["taste", "tastes", "flavor", "flavour", "delicious", "tasty", "bland", "sweet", "salty", "bitter"],
    "Price & Value": ["price", "cheap", "expensive", "value", "cost", "worth", "overpriced", "bargain", "deal"],
    "Freshness": ["fresh", "stale", "expired", "expiration", "expiry"],
    "Packaging": ["package", "packaging", "box", "bag", "container", "sealed", "damaged", "wrapped"],
    "Texture": ["texture", "crunchy", "chewy", "crisp", "soft", "smooth", "creamy", "thick", "tough", "dry"],
    "Aroma": ["smell", "aroma", "scent", "fragrance", "odor"],
    "Quality & Ingredients": ["quality", "ingredients", "organic", "natural", "healthy"],
    "Delivery & Seller": ["shipping", "shipped", "delivery", "delivered", "seller", "arrived"],
}
ASPECT_NAMES = list(ASPECTS)
ASPECT_RE = {a: re.compile(r"\b(" + "|".join(k) + r")\b") for a, k in ASPECTS.items()}

CATEGORIES = {name: words.split(",") for name, words in {
    "☕ Coffee": "coffee,espresso,k-cup,decaf",
    "🍵 Tea": "tea,teabag,matcha,chai",
    "🍫 Chocolate": "chocolate,cocoa",
    "🍬 Candy": "candy,candies,gummy,gummies,licorice,lollipop",
    "🍪 Cookies": "cookie,biscuit,wafer",
    "🥨 Chips & Crackers": "chip,cracker,pretzel,popcorn",
    "🥜 Nuts": "nut,almond,cashew,peanut,pistachio",
    "🍇 Dried Fruit": "raisin,apricot,cranberry,dried fruit",
    "💪 Bars": "granola bar,protein bar,energy bar,snack bar",
    "🥣 Cereal & Oats": "cereal,oatmeal,oats,granola,muesli",
    "🍞 Bread & Baking": "bread,flour,baking,cake mix,pancake mix",
    "🧈 Butter & Spreads": "peanut butter,almond butter,spread,jam,jelly",
    "🍯 Honey & Sweeteners": "honey,syrup,stevia,sweetener,agave",
    "🍝 Pasta & Noodles": "pasta,noodle,ramen,spaghetti",
    "🍚 Rice & Grains": "rice,quinoa,lentil,grain",
    "🍲 Soup": "soup,broth,bouillon",
    "🥫 Sauces": "sauce,ketchup,mustard,salsa,dressing",
    "🫒 Oil & Vinegar": "olive oil,coconut oil,vinegar",
    "🧂 Spices": "spice,seasoning,curry,cinnamon",
    "🧃 Juice": "juice,lemonade,smoothie",
    "🥤 Soda & Drinks": "soda,soft drink,energy drink,sparkling water,coconut water",
    "🍼 Baby Food": "baby food,infant formula,toddler",
    "🐶 Dog Food": "dog,puppy,puppies",
    "🐱 Cat Food": "cat,kitten",
}.items()}
DEFAULT_CAT = "🛒 Gourmet Foods"

GENERIC = set("""product products like good great love just taste tastes amazon buy bought really best use used time
one get got would also much well will very little make made even better ordered order price review reviews
food flavor flavors tried try five stars star item items""".split())

COMPONENTS = {
    "content": "Content Similarity (TF-IDF Cosine Similarity)",
    "cf": "Collaborative Filtering Similarity (PureSVD Cosine Similarity)",
    "aspect": "Aspect Sentiment Agreement (ABSA)",
    "quality": "Bayesian Average Rating Prior",
}
COMP_COLORS = {"content": "#2E86DE", "cf": "#10AC84", "aspect": "#F39C12", "quality": "#9B59B6"}

DATA_CANDIDATES = [
    "Reviews.csv", "data/Reviews.csv", "outputs/Reviews.csv", "../Reviews.csv",
    "/content/drive/MyDrive/Amazon_reccomendation_system/Reviews.csv",
]


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def make_demo(seed=7):
    """Small synthetic catalogue so the app runs without the real dataset."""
    rng = np.random.default_rng(seed)
    cats = list(CATEGORIES)
    flavors = ["vanilla", "hazelnut", "mint", "lemon", "ginger", "maple", "cinnamon", "berry", "caramel", "smoky"]
    products = []
    for i in range(90):
        c = cats[i % len(cats)]
        products.append(dict(pid=f"DEMO{i:04d}", cat=c, kw=CATEGORIES[c][i % len(CATEGORIES[c])],
                             fl=flavors[i % len(flavors)], q=rng.uniform(0.25, 0.95)))
    pos = {"Taste & Flavor": "The taste is delicious and the flavor is rich.", "Price & Value": "Great price and good value.",
           "Freshness": "It arrived fresh and tasted fresh.", "Packaging": "The packaging was sealed and sturdy.",
           "Texture": "The texture is smooth and creamy.", "Aroma": "Lovely aroma and smell.",
           "Quality & Ingredients": "High quality natural ingredients.", "Delivery & Seller": "Shipping was fast and the seller was great."}
    neg = {"Taste & Flavor": "The taste is bland and bitter.", "Price & Value": "Too expensive and not worth the price.",
           "Freshness": "It tasted stale and old.", "Packaging": "The package was damaged on arrival.",
           "Texture": "The texture is dry and tough.", "Aroma": "Weird smell and odor.",
           "Quality & Ingredients": "Poor quality ingredients.", "Delivery & Seller": "Shipping was slow and the seller ignored me."}
    rows = []
    for u in range(700):
        fav = rng.choice(cats, 2, replace=False)
        pool = [p for p in products if p["cat"] in fav] + list(rng.choice(products, 4))
        for p in rng.choice(pool, size=int(rng.integers(3, 9)), replace=False):
            good = rng.random() < p["q"]
            score = int(np.clip(rng.normal(4.4 if good else 2.2, 0.8), 1, 5).round())
            asp = rng.choice(ASPECT_NAMES, 3, replace=False)
            txt = f"Bought this {p['fl']} {p['kw']}. " + " ".join((pos if good else neg)[a] for a in asp)
            rows.append(dict(ProductId=p["pid"], UserId=f"U{u}", Score=score, Time=1_300_000_000 + int(rng.integers(0, 1e8)),
                             Summary=("Great " if good else "Disappointing ") + p["kw"], Text=txt,
                             HelpfulnessNumerator=int(rng.integers(0, 10)), HelpfulnessDenominator=10))
    return pd.DataFrame(rows)


@st.cache_data(show_spinner="Loading reviews…")
def read_reviews(path_or_bytes_key, mtime=0, _buffer=None):
    src = _buffer if _buffer is not None else path_or_bytes_key
    head = pd.read_csv(src, nrows=0)
    cols = [c for c in ["ProductId", "UserId", "Score", "Time", "Summary", "Text", "HelpfulnessNumerator",
                        "HelpfulnessDenominator", "Price", "ProductName"] if c in head.columns]
    if _buffer is not None:
        _buffer.seek(0)
    df = pd.read_csv(src, usecols=cols)
    df = df.dropna(subset=["ProductId", "UserId", "Score"]).drop_duplicates(["UserId", "ProductId"])
    for c in ("Summary", "Text"):
        df[c] = df[c].fillna("") if c in df else ""
    return df



def pick_data():
    st.sidebar.header("📦 Data")

    up = st.sidebar.file_uploader("Upload Reviews.csv", type="csv")

    if up is not None:
        return read_reviews(
            f"upload:{up.name}:{up.size}", 0, up
        ), f"Uploaded: {up.name}"

    # 1. Check environment variable and local files first
    env = os.environ.get("RECOMIND_DATA")

    for p in ([env] if env else []) + DATA_CANDIDATES:
        if p and os.path.exists(p):
            return read_reviews(
                p, os.path.getmtime(p)
            ), f"File: {p}"

    # 2. Download the real dataset from Hugging Face
    try:
        hf_token = st.secrets.get("HF_TOKEN", None)

        file_path = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename="Reviews.csv",
            repo_type="dataset",
            token=hf_token
        )

        reviews = read_reviews(
            file_path,
            os.path.getmtime(file_path)
        )

        return reviews, "Hugging Face: Reviews.csv"

    except Exception as e:
        st.sidebar.error(
            f"Hugging Face dataset loading failed: {e}"
        )

        st.sidebar.warning(
            "Using synthetic demo data instead."
        )

        return make_demo(), "Demo data (synthetic)"


# --------------------------------------------------------------------------
# Model building
# --------------------------------------------------------------------------
def price_for(pid):
    """Stable pseudo-random price (Fine Foods has no price column)."""
    seed = int(hashlib.md5(str(pid).encode()).hexdigest()[:8], 16)
    x = float(np.exp(np.random.default_rng(seed).uniform(np.log(3.0), np.log(39.0))))
    return float(int(x)) + 0.99


def get_sentiment_fn():
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        sia = SentimentIntensityAnalyzer()
        return (lambda s: sia.polarity_scores(s)["compound"]), "VADER (Valence Aware Dictionary and sEntiment Reasoner)"
    except Exception:
        return None, "Star-rating proxy (install vaderSentiment for sentence-level sentiment)"


def minmax(x, mask=None):
    x = np.asarray(x, dtype=float)
    m = np.ones_like(x, bool) if mask is None else mask
    lo, hi = x[m].min(), x[m].max()
    out = np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)
    out[~m] = 0
    return out


@st.cache_resource(show_spinner="Building recommender (TF-IDF, PureSVD, aspect sentiment)…")
def build_model(key, top_n, min_reviews, _reviews):
    df = _reviews
    df = df.drop_duplicates([c for c in ("UserId", "Time", "Text") if c in df])
    counts = df.groupby("ProductId").size()
    keep = counts[counts >= min_reviews].sort_values(ascending=False).head(top_n).index
    df = df[df.ProductId.isin(keep)].copy()
    pids = list(keep)
    idx = {p: i for i, p in enumerate(pids)}
    n = len(pids)
    df["pi"] = df.ProductId.map(idx)
    df["text"] = (df.Summary.astype(str) + ". " + df.Text.astype(str)).str.replace(r"<[^>]+>", " ", regex=True)

    # --- catalogue statistics
    g = df.groupby("pi")
    stats = pd.DataFrame({"n_reviews": g.size(), "avg_rating": g.Score.mean()}).reindex(range(n))
    C, m = df.Score.mean(), max(5.0, float(stats.n_reviews.median()))
    stats["bayes"] = (stats.n_reviews / (stats.n_reviews + m)) * stats.avg_rating + (m / (stats.n_reviews + m)) * C
    dist = df.pivot_table(index="pi", columns="Score", values="UserId", aggfunc="count", fill_value=0).reindex(
        index=range(n), columns=[1, 2, 3, 4, 5], fill_value=0)

    # --- documents for TF-IDF (cap reviews per product for speed)
    docs = df.groupby("pi").apply(lambda d: " ".join(d.text.head(40)).lower(), include_groups=False).reindex(range(n)).fillna("")
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2 if n > 20 else 1, max_df=0.6,
                          max_features=30000, sublinear_tf=True)
    X = normalize(vec.fit_transform(docs))
    terms = np.array(vec.get_feature_names_out())
    content = (X @ X.T).toarray()
    np.fill_diagonal(content, 0)

    # --- titles & categories derived from the reviews
    titles, cats = [], []
    for i in range(n):
        row = X.getrow(i)
        order = np.argsort(-row.data)
        words = []
        for j in order:
            t = terms[row.indices[j]]
            if " " in t or len(t) < 4 or t in GENERIC or not t.isalpha() or t in words:
                continue
            words.append(t)
            if len(words) == 3:
                break
        titles.append(" ".join(w.capitalize() for w in words) or f"Product {pids[i]}")
        d = docs.iloc[i]
        summ = " ".join(df.loc[df.pi == i, "Summary"].astype(str)).lower()
        hits = {c: sum(len(re.findall(rf"\b{k}(?:s|es)?\b", d)) +
                       3 * len(re.findall(rf"\b{k}(?:s|es)?\b", summ)) for k in kws)
                for c, kws in CATEGORIES.items()}
        best = max(hits, key=hits.get)
        cats.append(best if hits[best] >= 3 else DEFAULT_CAT)
    if "ProductName" in df:
        nm = df.groupby("pi").ProductName.first().reindex(range(n))
        titles = [nm.iloc[i] if isinstance(nm.iloc[i], str) else titles[i] for i in range(n)]

    # --- collaborative filtering: PureSVD on raw rating matrix (missing = 0)
    uids = df.UserId.astype("category")
    U = csr_matrix((df.Score.values.astype(float), (uids.cat.codes.values, df.pi.values)), shape=(len(uids.cat.categories), n))
    B = (U > 0).astype(float)
    shared_users = (B.T @ B).toarray()
    np.fill_diagonal(shared_users, 0)
    k = max(2, min(30, n - 1, U.shape[0] - 1))
    svd = TruncatedSVD(n_components=k, random_state=42).fit(U)
    item_vecs = normalize(svd.components_.T * svd.singular_values_)
    cf = item_vecs @ item_vecs.T
    np.fill_diagonal(cf, 0)

    # --- aspect-based sentiment
    sfn, sent_label = get_sentiment_fn()
    sums, cnts = np.zeros((n, len(ASPECT_NAMES))), np.zeros((n, len(ASPECT_NAMES)))
    sub = df.groupby("pi", group_keys=False).head(60)
    for pi_, txt, sc in zip(sub.pi.values, sub.text.values, sub.Score.values):
        for sent in re.split(r"(?<=[.!?])\s+", txt.lower()):
            for a_i, a in enumerate(ASPECT_NAMES):
                if ASPECT_RE[a].search(sent):
                    v = sfn(sent) if sfn else (sc - 3) / 2.0
                    sums[pi_, a_i] += v
                    cnts[pi_, a_i] += 1
    asp_sent = np.divide(sums, cnts, out=np.zeros_like(sums), where=cnts > 0)
    nrev = np.minimum(stats.n_reviews.values, 60)[:, None]
    asp_rate = np.minimum(cnts / np.maximum(nrev, 1), 1.0)

    # --- reviews for display
    show = df.assign(helpful=df.HelpfulnessNumerator.fillna(0) if "HelpfulnessNumerator" in df else 0)
    return SimpleNamespace(
        pids=pids, idx=idx, n=n, titles=titles, cats=cats, stats=stats, dist=dist, global_mean=C, bayes_m=m,
        prices=[float(df.loc[df.pi == i, "Price"].mean()) if "Price" in df and df.loc[df.pi == i, "Price"].notna().any()
                else price_for(pids[i]) for i in range(n)],
        content=content, cf=cf, shared_users=shared_users, U=U.tocsc(), X=X, terms=terms,
        asp_sent=asp_sent, asp_rate=asp_rate, asp_cnt=cnts, sent_label=sent_label, reviews=show,
        quality=minmax((stats.bayes.values - 1) / 4 if False else stats.bayes.values),
        k_svd=k, n_users=U.shape[0],
    )


# --------------------------------------------------------------------------
# Recommender
# --------------------------------------------------------------------------
def aspect_agreement(M, s):
    w = np.minimum(M.asp_rate[s][None, :], M.asp_rate) + 1e-6
    diff = np.abs(M.asp_sent[s][None, :] - M.asp_sent) / 2.0
    return 1.0 - (w * diff).sum(1) / w.sum(1)


def recommend(M, s, weights, top_k):
    mask = np.ones(M.n, bool)
    mask[s] = False
    raw = {"content": M.content[s], "cf": np.clip(M.cf[s], 0, 1), "aspect": aspect_agreement(M, s), "quality": M.quality}
    norm = {"content": minmax(raw["content"], mask), "cf": minmax(raw["cf"], mask),
            "aspect": np.where(mask, raw["aspect"], 0), "quality": np.where(mask, raw["quality"], 0)}
    tot = sum(weights.values()) or 1.0
    w = {k: v / tot for k, v in weights.items()}
    score = sum(w[k] * norm[k] for k in w)
    score[~mask] = -1

    # re-rank: favour the same category, penalise near-identical picks
    pool = [int(j) for j in np.argsort(-score)[:100] if mask[j]]
    top = []
    while pool and len(top) < top_k:
        best = max(pool, key=lambda j: score[j]
                   + 0.15 * (M.cats[j] == M.cats[s])
                   - 0.30 * max((M.content[j, t] for t in top), default=0))
        top.append(best)
        pool.remove(best)
    return np.array(top), raw, norm, w, score
   

# --------------------------------------------------------------------------
# UI helpers
# --------------------------------------------------------------------------
def stars(r):
    f = int(round(r))
    return "★" * f + "☆" * (5 - f)

@st.cache_data(ttl=86400, show_spinner=False)
def amazon_image(pid):
    url = f"https://images-na.ssl-images-amazon.com/images/P/{pid}.01._SCLZZZZZZZ_.jpg"
    try:
        r = requests.get(url, timeout=5)
        # a missing image comes back as a tiny blank file
        if r.ok and len(r.content) > 1000:
            return r.content
    except requests.RequestException:
        pass
    return None

def tile(M, i, h=120):
    img = amazon_image(M.pids[i])

    if img:
        st.image(img, width="stretch")
        return

    emoji = M.cats[i].split()[0]
    hue = sum(map(ord, M.cats[i])) * 7 % 360
    start, end = f"hsl({hue},55%,30%)", f"hsl({hue},60%,50%)"
    initials = "".join(
        w[0] for w in str(M.titles[i]).split()[:2] if w[0].isalnum()
    ).upper()
    mentioned = [a for a in np.argsort(-M.asp_cnt[i])[:2] if M.asp_cnt[i][a] > 0]
    chips = "".join(
        f"<span style='background:rgba(0,0,0,.3);border-radius:10px;padding:2px 8px;margin:2px'>"
        f"{'👍' if M.asp_sent[i][a] >= 0.05 else '👎' if M.asp_sent[i][a] <= -0.05 else '➖'} "
        f"{ASPECT_NAMES[a]}</span>"
        for a in mentioned
    )

    st.markdown(
        f"<div style='height:{h}px;border-radius:10px;margin-bottom:8px;color:white;"
        f"background:linear-gradient(135deg,{start},{end});display:flex;flex-direction:column;"
        f"align-items:center;justify-content:center'>"
        f"<div style='font-size:36px;line-height:1.2'>{emoji}</div>"
        f"<div style='font-weight:700;letter-spacing:2px'>{initials}</div>"
        f"<div style='font-size:11px;text-align:center'>{chips}</div></div>",
        unsafe_allow_html=True,
    )

def open_product(i):
    st.session_state.pid = i
    st.session_state.explain_pick = 0


def go_home():
    st.session_state.pid = None


def card(M, i, key, score=None):
    with st.container(border=True):
        tile(M, i)
        st.markdown(f"**{M.titles[i]}**")
        st.caption(M.cats[i])
        st.markdown(f"<span style='color:#f0a500'>{stars(M.stats.avg_rating[i])}</span> "
                    f"{M.stats.avg_rating[i]:.1f} <span style='color:#888'>({int(M.stats.n_reviews[i])})</span>", unsafe_allow_html=True)
        st.markdown(f"### ${M.prices[i]:.2f}")
        if score is not None:
            st.progress(float(np.clip(score, 0, 1)), text=f"Match score {score*100:.0f}%")
        st.button("View product", key=key, on_click=open_product, args=(i,), width="stretch")


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
def page_home(M):
    st.title("🛒 RecoMind Market")
    st.caption("Browse products, open one, and see exactly why similar items are recommended.")
    c1, c2, c3 = st.columns([3, 2, 2])
    q = c1.text_input("Search", placeholder="e.g. coffee, chocolate, dog…", label_visibility="collapsed")
    cat = c2.selectbox("Category", ["All"] + sorted(set(M.cats)), label_visibility="collapsed")
    sort = c3.selectbox("Sort", ["Most reviewed", "Highest rated (Bayesian)", "Price: low to high", "Price: high to low"],
                        label_visibility="collapsed")
    ids = np.arange(M.n)
    if cat != "All":
        ids = ids[[M.cats[i] == cat for i in ids]]
    if q.strip():
        ql = q.lower()
        ids = ids[[ql in M.titles[i].lower() or ql in M.cats[i].lower() or ql in M.pids[i].lower() for i in ids]]
    keyf = {"Most reviewed": lambda i: -M.stats.n_reviews[i], "Highest rated (Bayesian)": lambda i: -M.stats.bayes[i],
            "Price: low to high": lambda i: M.prices[i], "Price: high to low": lambda i: -M.prices[i]}[sort]
    ids = sorted(ids, key=keyf)
    per = 20
    pages = max(1, (len(ids) + per - 1) // per)
    page = st.session_state.get("page", 1)
    page = min(page, pages)
    st.write(f"**{len(ids)}** products")
    chunk = ids[(page - 1) * per: page * per]
    for r in range(0, len(chunk), 4):
        cols = st.columns(4)
        for col, i in zip(cols, chunk[r:r + 4]):
            with col:
                card(M, i, key=f"home_{i}")
    st.number_input("Page", 1, pages, page, key="page")


def rating_dist_chart(M, i):
    d = M.dist.loc[i]
    fig = px.bar(x=[f"{s}★" for s in d.index], y=d.values, labels={"x": "Star rating", "y": "Number of reviews"},
                 color_discrete_sequence=["#f0a500"])
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), title="Rating distribution")
    return fig


def aspect_bar(M, i):
    s = M.asp_sent[i]
    fig = go.Figure(go.Bar(x=s, y=ASPECT_NAMES, orientation="h", marker_color=["#10AC84" if v >= 0 else "#EE5253" for v in s],
                           customdata=M.asp_cnt[i], hovertemplate="%{y}<br>Sentiment %{x:.2f}<br>Mentions %{customdata}<extra></extra>"))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), title="Aspect-level sentiment (-1 negative … +1 positive)",
                      xaxis=dict(range=[-1, 1]), yaxis=dict(autorange="reversed"))
    return fig


def page_product(M, weights, top_k):
    s = st.session_state.pid
    st.button("← Back to all products", on_click=go_home)
    left, right = st.columns([1, 2])
    with left:
        tile(M, s, 260)
    with right:
        st.title(M.titles[s])
        st.caption(f"{M.cats[s]} · Product ID {M.pids[s]}")
        st.markdown(f"<span style='color:#f0a500;font-size:22px'>{stars(M.stats.avg_rating[s])}</span> "
                    f"**{M.stats.avg_rating[s]:.2f}** from {int(M.stats.n_reviews[s])} reviews "
                    f"(Bayesian Average Rating {M.stats.bayes[s]:.2f})", unsafe_allow_html=True)
        st.markdown(f"## ${M.prices[s]:.2f}")
        st.caption("Prices are simulated per product (Fine Foods has no price field) unless your data has a Price column.")
        if st.button("🛒 Add to cart", type="primary"):
            st.session_state.cart = st.session_state.get("cart", 0) + 1
            st.toast("Added to cart")
    c1, c2 = st.columns(2)
    c1.plotly_chart(rating_dist_chart(M, s), width="stretch")
    c2.plotly_chart(aspect_bar(M, s), width="stretch")
    with st.expander("Top customer reviews"):
        r = M.reviews[M.reviews.pi == s].sort_values("helpful", ascending=False).head(5)
        for _, row in r.iterrows():
            st.markdown(f"**{stars(row.Score)} {row.Summary}**")
            st.caption(str(row.Text)[:400])

    # ---------------- recommendations
    st.divider()
    st.header("✨ Recommended products")
    top, raw, norm, w, score = recommend(M, s, weights, top_k)
    for r0 in range(0, len(top), 4):
        cols = st.columns(4)
        for col, j in zip(cols, top[r0:r0 + 4]):
            with col:
                card(M, int(j), key=f"rec_{s}_{j}", score=score[j])

    # ---------------- explanations
    st.divider()
    st.header("🔍 Why are these recommended?")
    st.write("Each recommendation gets a **Hybrid Score** = weighted sum of four normalised components. "
             "The chart shows how much each component contributed to every recommended product.")
    names = [f"{M.titles[j]} ({M.pids[j]})" for j in top]
    fig = go.Figure()
    for k in COMPONENTS:
        fig.add_bar(y=names, x=[w[k] * norm[k][j] for j in top], name=COMPONENTS[k], orientation="h", marker_color=COMP_COLORS[k])
    fig.update_layout(barmode="stack", height=120 + 38 * len(top), yaxis=dict(autorange="reversed"),
                      xaxis_title="Contribution to Hybrid Score", legend=dict(orientation="h", y=-0.25),
                      margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Deep dive on one recommendation")
    pick = st.selectbox("Pick a recommendation to explain", range(len(top)), format_func=lambda x: names[x], key="explain_pick")
    c = int(top[pick])
    explain(M, s, c, raw, norm, w, score)
    glossary()


def explain(M, s, c, raw, norm, w, score):
    st.markdown(f"#### Why **{M.titles[c]}** for someone viewing **{M.titles[s]}**?")
    # 1 metric table
    rows = []
    for k in COMPONENTS:
        rows.append({"Metric (full name)": COMPONENTS[k], "Raw value": round(float(raw[k][c]), 4),
                     "Normalised (0-1)": round(float(norm[k][c]), 4), "Weight": round(w[k], 3),
                     "Contribution": round(w[k] * float(norm[k][c]), 4)})
    rows.append({"Metric (full name)": "Hybrid Score (sum of contributions)", "Raw value": None, "Normalised (0-1)": None,
                 "Weight": 1.0, "Contribution": round(float(score[c]), 4)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    wf = go.Figure(go.Waterfall(
        x=[COMPONENTS[k].split(" (")[0] for k in COMPONENTS] + ["Hybrid Score"],
        y=[w[k] * float(norm[k][c]) for k in COMPONENTS] + [0],
        measure=["relative"] * 4 + ["total"], connector={"line": {"color": "#aaa"}}))
    wf.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), title="How the Hybrid Score is built up")
    st.plotly_chart(wf, width="stretch")

    # 2 shared keywords (content)
    st.markdown("**① Content signal - words both products' reviews emphasise**")
    xs, xc = M.X.getrow(s).toarray().ravel(), M.X.getrow(c).toarray().ravel()
    ov = np.minimum(xs, xc)
    top_t = np.argsort(-ov)[:10]
    top_t = [t for t in top_t if ov[t] > 0]
    c1, c2 = st.columns(2)
    if top_t:
        f = px.bar(x=[ov[t] for t in top_t][::-1], y=[M.terms[t] for t in top_t][::-1], orientation="h",
                   labels={"x": "Shared TF-IDF weight (minimum of both products)", "y": ""}, color_discrete_sequence=[COMP_COLORS["content"]])
        f.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
        c1.plotly_chart(f, width="stretch")
    else:
        c1.info("No strongly shared terms - this match comes mainly from the other signals.")
    c2.markdown(
        f"Cosine similarity between the two Term Frequency–Inverse Document Frequency (TF-IDF) review vectors is "
        f"**{raw['content'][c]:.3f}**. Re-scaled across all candidates (Min–Max Normalisation) it becomes "
        f"**{norm['content'][c]:.3f}**. A higher value means customers describe the two products with similar vocabulary.")

    # 3 collaborative
    st.markdown("**② Collaborative signal - what the same reviewers did**")
    both = np.intersect1d(M.U[:, s].nonzero()[0], M.U[:, c].nonzero()[0])
    c1, c2 = st.columns(2)
    if len(both):
        rs = M.U[:, s].toarray().ravel()[both]
        rc = M.U[:, c].toarray().ravel()[both]
        f = go.Figure([go.Bar(x=["This product", "Recommended"], y=[rs.mean(), rc.mean()], marker_color=["#888", COMP_COLORS["cf"]])])
        f.update_layout(height=260, yaxis=dict(range=[0, 5], title="Mean star rating"), margin=dict(l=10, r=10, t=30, b=10),
                        title=f"{len(both)} reviewer(s) rated both")
        c1.plotly_chart(f, width="stretch")
    else:
        c1.info("No reviewer rated both items directly; the signal comes from latent factors shared through similar users.")
    c2.markdown(
        f"Pure Singular Value Decomposition (PureSVD) factorises the user × product rating matrix "
        f"({M.n_users:,} users, {M.k_svd} latent factors). Cosine similarity of the two products' latent vectors is "
        f"**{raw['cf'][c]:.3f}** (normalised **{norm['cf'][c]:.3f}**). Shared reviewers: **{int(M.shared_users[s, c])}**.")

    # 4 aspects
    st.markdown("**③ Aspect signal - do customers feel the same way about the same things?**")
    c1, c2 = st.columns(2)
    cats_ = ASPECT_NAMES + [ASPECT_NAMES[0]]
    f = go.Figure()
    for idx_, nm, col in [(s, "This product", "#888"), (c, "Recommended", COMP_COLORS["aspect"])]:
        v = list(M.asp_sent[idx_]) + [M.asp_sent[idx_][0]]
        f.add_trace(go.Scatterpolar(r=v, theta=cats_, name=nm, fill="toself", line_color=col, opacity=0.6))
    f.update_layout(height=380, polar=dict(radialaxis=dict(range=[-1, 1])), margin=dict(l=30, r=30, t=30, b=10),
                    legend=dict(orientation="h", y=-0.1))
    c1.plotly_chart(f, width="stretch")
    c2.markdown(
        f"Aspect-Based Sentiment Analysis (ABSA) scores each aspect from -1 to +1 using {M.sent_label}. "
        f"**Aspect Sentiment Agreement** = 1 − weighted mean absolute difference of the two products' aspect sentiments, "
        f"weighted by how often both are mentioned. Here: **{raw['aspect'][c]:.3f}**.")

    # 5 quality
    st.markdown("**④ Quality prior - is it well rated, with enough evidence?**")
    q1, q2 = st.columns(2)
    f = px.bar(x=["This product", "Recommended"], y=[M.stats.avg_rating[s], M.stats.avg_rating[c]],
               labels={"x": "", "y": "Mean star rating"}, color_discrete_sequence=["#9B59B6"])
    f.update_layout(height=240, yaxis=dict(range=[0, 5]), margin=dict(l=10, r=10, t=10, b=10))
    q1.plotly_chart(f, width="stretch")
    q2.markdown(
        f"Raw mean rating **{M.stats.avg_rating[c]:.2f}** from **{int(M.stats.n_reviews[c])}** reviews. "
        f"The Bayesian Average Rating shrinks it toward the global mean ({M.global_mean:.2f}) when reviews are few: "
        f"**{M.stats.bayes[c]:.2f}**. Min–Max scaled: **{raw['quality'][c]:.3f}**.")


def glossary():
    with st.expander("📘 Metrics glossary & formulas"):
        st.markdown("""
- **Hybrid Score** = w₁·Content + w₂·Collaborative + w₃·Aspect + w₄·Quality, weights re-scaled to sum to 1 (sidebar).
- **TF-IDF (Term Frequency–Inverse Document Frequency)**: weights a word higher if it is frequent in one product's reviews but rare across all products. Sub-linear term frequency, unigrams + bigrams.
- **Cosine Similarity**: cos(θ) = (A·B) / (‖A‖‖B‖); 1 = identical direction, 0 = unrelated.
- **PureSVD (Pure Singular Value Decomposition)**: R ≈ U Σ Vᵀ on the raw user × product rating matrix (missing = 0). Rows of V·Σ are product latent vectors.
- **ABSA (Aspect-Based Sentiment Analysis)**: sentences mentioning an aspect keyword (taste, price, freshness, packaging …) are scored; the mean per product is its aspect sentiment.
- **VADER (Valence Aware Dictionary and sEntiment Reasoner)**: lexicon sentiment scorer returning a compound value in [-1, 1].
- **Aspect Sentiment Agreement** = 1 − Σ wₐ·|sₐ − s′ₐ|/2 / Σ wₐ, with wₐ = min(mention rate of aspect a in both products).
- **Bayesian Average Rating** = (v/(v+m))·R + (m/(v+m))·C, v = number of reviews, R = mean rating, C = global mean, m = median review count.
- **Min–Max Normalisation**: (x − min)/(max − min) across all candidate products.
""")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    reviews, label = pick_data()
    st.sidebar.caption(label)
    top_n = st.sidebar.slider("Products in catalogue", 50, 2000, 600, 50)
    min_rev = st.sidebar.slider("Minimum reviews per product", 1, 50, 5 if "Demo" in label else 15)
    key = f"{label}|{len(reviews)}|{reviews.Score.sum()}"
    M = build_model(key, top_n, min_rev, reviews)
    if M.n < 5:
        st.error("Too few products after filtering. Lower the minimum reviews.")
        return
    st.sidebar.header("⚖️ Recommender weights")
    weights = {
        "content": st.sidebar.slider(COMPONENTS["content"], 0.0, 1.0, 0.35, 0.05),
        "cf": st.sidebar.slider(COMPONENTS["cf"], 0.0, 1.0, 0.30, 0.05),
        "aspect": st.sidebar.slider(COMPONENTS["aspect"], 0.0, 1.0, 0.20, 0.05),
        "quality": st.sidebar.slider(COMPONENTS["quality"], 0.0, 1.0, 0.15, 0.05),
    }
    top_k = st.sidebar.slider("Recommendations shown", 4, 12, 8, 4)
    st.sidebar.metric("🛒 Cart items", st.session_state.get("cart", 0))
    if st.session_state.get("pid") is None:
        page_home(M)
    else:
        page_product(M, weights, top_k)


main()
