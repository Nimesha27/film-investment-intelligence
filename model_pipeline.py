#!/usr/bin/env python
# coding: utf-8

# In[12]:


import json
import numpy as np
import pandas as pd


# In[13]:


from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier


# In[14]:


# -----------------------------
# 1) Load datasets
# -----------------------------
PATH_TMDB_MOVIES   = "data/tmdb_5000_movies.csv"
PATH_TMDB_CREDITS  = "data/tmdb_5000_credits.csv"
PATH_TMDB_ALT      = "data/tmdb_movies_data.csv"
PATH_COLLECTED     = "data/dataset_1_collected_data.csv"


def load_data():
    tmdb_movies  = pd.read_csv(PATH_TMDB_MOVIES)
    tmdb_credits = pd.read_csv(PATH_TMDB_CREDITS)
    # optional/extra sources (may differ in schema)
    tmdb_alt     = pd.read_csv(PATH_TMDB_ALT)
    collected    = pd.read_csv(PATH_COLLECTED)
    return tmdb_movies, tmdb_credits, tmdb_alt, collected


# In[15]:


# -----------------------------
# 2) Helpers: parsing & cleanup
# -----------------------------
def safe_json_loads(x):
    """TMDB columns are JSON-like strings; safely parse into Python objects."""
    if pd.isna(x):
        return []
    if isinstance(x, (list, dict)):
        return x
    try:
        return json.loads(x)
    except Exception:
        return []


def extract_names(json_like, top_k=None):
    """Extract 'name' fields from a list of dicts."""
    items = safe_json_loads(json_like)
    if not isinstance(items, list):
        return []
    names = [d.get("name") for d in items if isinstance(d, dict) and d.get("name")]
    if top_k:
        names = names[:top_k]
    return names


def get_director(crew_json_like):
    crew = safe_json_loads(crew_json_like)
    if not isinstance(crew, list):
        return None
    for member in crew:
        if isinstance(member, dict) and member.get("job") == "Director":
            return member.get("name")
    return None


def parse_year(date_str):
    if pd.isna(date_str):
        return np.nan
    try:
        return int(str(date_str)[:4])
    except Exception:
        return np.nan


def winsorize(series, lower_q=0.01, upper_q=0.99):
    lo = series.quantile(lower_q)
    hi = series.quantile(upper_q)
    return series.clip(lo, hi)


# In[16]:


# -----------------------------
# 3) Clean & merge core TMDB
# -----------------------------
def build_core_tmdb(tmdb_movies: pd.DataFrame, tmdb_credits: pd.DataFrame) -> pd.DataFrame:
    """
    Merge movies + credits, and create clean engineered columns.

    tmdb_movies has: id, title, budget, revenue, genres, keywords, popularity, runtime, vote_average, vote_count, release_date
    tmdb_credits has: movie_id, cast, crew
    """
    credits = tmdb_credits.copy()
    movies = tmdb_movies.copy()

    # Align join keys
    credits = credits.rename(columns={"movie_id": "id"})
    df = movies.merge(credits, on="id", how="left", suffixes=("", "_credits"))

    # Basic cleaning
    df["release_year"] = df["release_date"].apply(parse_year)
    df["runtime"] = pd.to_numeric(df.get("runtime"), errors="coerce")
    df["budget"] = pd.to_numeric(df.get("budget"), errors="coerce")
    df["revenue"] = pd.to_numeric(df.get("revenue"), errors="coerce")

    # Parse list-like fields
    df["genre_list"] = df["genres"].apply(lambda x: extract_names(x, top_k=3))         # keep top-3 genres
    df["keyword_list"] = df["keywords"].apply(lambda x: extract_names(x, top_k=10))    # keep top-10 keywords
    df["cast_list"] = df["cast"].apply(lambda x: extract_names(x, top_k=5))            # top-5 billed cast
    df["director"] = df["crew"].apply(get_director)

    # Count-style features
    df["n_genres"] = df["genre_list"].apply(len)
    df["n_keywords"] = df["keyword_list"].apply(len)
    df["n_top_cast"] = df["cast_list"].apply(len)
    df["has_director"] = df["director"].notna().astype(int)

    # Simplify lists into pipe-separated strings for OneHotEncoder
    # (this makes it easy to treat as a single categorical "bag" feature)
    df["genres_cat"] = df["genre_list"].apply(lambda xs: "|".join(xs) if xs else "UNKNOWN")
    df["keywords_cat"] = df["keyword_list"].apply(lambda xs: "|".join(xs) if xs else "UNKNOWN")
    df["top_cast_cat"] = df["cast_list"].apply(lambda xs: "|".join(xs) if xs else "UNKNOWN")
    df["director"] = df["director"].fillna("UNKNOWN")

    # Handle outliers lightly (optional, but helps stability)
    for col in ["popularity", "vote_count", "budget", "revenue"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if df[col].notna().any():
                df[col] = winsorize(df[col].fillna(df[col].median()))

    # Derived financial metrics
    df["roi"] = (df["revenue"] - df["budget"]) / df["budget"].replace(0, np.nan)
    df["roi"] = df["roi"].replace([np.inf, -np.inf], np.nan)

    # Log transforms for modeling
    df["log_budget"] = np.log1p(df["budget"].clip(lower=0))
    df["log_revenue"] = np.log1p(df["revenue"].clip(lower=0))

    return df


# In[17]:


# -----------------------------
# 4) Optional: merge extra sources (lightweight, safe)
# -----------------------------
def try_merge_extra_sources(df: pd.DataFrame, tmdb_alt: pd.DataFrame, collected: pd.DataFrame) -> pd.DataFrame:
    """
    Best-effort merges to enrich data. This is intentionally defensive because schemas vary.
    - If an 'id' column exists, merges on id.
    - Else if a 'title' column exists, attempts a title-based merge (lowercased), which can be noisy.

    If these datasets don’t match cleanly, this function still returns df unchanged.
    """
    out = df.copy()

    def normalize_title(s):
        if pd.isna(s):
            return ""
        return str(s).strip().lower()

    # Merge tmdb_alt
    if isinstance(tmdb_alt, pd.DataFrame) and len(tmdb_alt) > 0:
        alt = tmdb_alt.copy()
        if "id" in alt.columns:
            # avoid overwriting core fields
            keep_cols = [c for c in alt.columns if c not in out.columns or c in ["id"]]
            out = out.merge(alt[keep_cols], on="id", how="left")
        elif "title" in alt.columns and "title" in out.columns:
            alt["_title_norm"] = alt["title"].apply(normalize_title)
            out["_title_norm"] = out["title"].apply(normalize_title)
            keep_cols = [c for c in alt.columns if c not in out.columns]
            out = out.merge(alt[["_title_norm"] + keep_cols], on="_title_norm", how="left")
            out = out.drop(columns=["_title_norm"], errors="ignore")

    # Merge collected
    if isinstance(collected, pd.DataFrame) and len(collected) > 0:
        col = collected.copy()
        if "id" in col.columns:
            keep_cols = [c for c in col.columns if c not in out.columns or c in ["id"]]
            out = out.merge(col[keep_cols], on="id", how="left")
        elif "title" in col.columns and "title" in out.columns:
            col["_title_norm"] = col["title"].apply(normalize_title)
            out["_title_norm"] = out["title"].apply(normalize_title)
            keep_cols = [c for c in col.columns if c not in out.columns]
            out = out.merge(col[["_title_norm"] + keep_cols], on="_title_norm", how="left")
            out = out.drop(columns=["_title_norm"], errors="ignore")

    return out


# In[18]:


# -----------------------------
# 5) Feature sets + pipelines
# -----------------------------
NUM_FEATURES = [
    "log_budget",
    "runtime",
    "popularity",
    "vote_average",
    "vote_count",
    "release_year",
    "n_genres",
    "n_keywords",
    "n_top_cast",
    "has_director",
]

CAT_FEATURES = [
    "genres_cat",
    "keywords_cat",
    "top_cast_cat",
    "director",
]

TARGET_REVENUE = "log_revenue"   # regression target
TARGET_RISK = "is_loss"          # classification target


def make_ohe():
    try:
        # sklearn >= 1.2
        return OneHotEncoder(handle_unknown="ignore",
                             sparse_output=False,
                             min_frequency=5)
    except TypeError:
        # sklearn < 1.2
        return OneHotEncoder(handle_unknown="ignore",
                             sparse=False)

def make_preprocessor():
    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_ohe()),  # ← dense encoder
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUM_FEATURES),
            ("cat", categorical_pipe, CAT_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return pre

   


def make_revenue_model():
    # Strong baseline for tabular data; handles non-linearities well.
    return HistGradientBoostingRegressor(
        loss="squared_error",
        max_depth=6,
        learning_rate=0.06,
        max_iter=400,
        random_state=42
    )


def make_risk_model():
    # Predict probability that ROI < 0 (loss)
    return HistGradientBoostingClassifier(
        max_depth=5,
        learning_rate=0.06,
        max_iter=400,
        random_state=42
    )


# In[19]:


# -----------------------------
# 6) Train revenue + risk models
# -----------------------------
def prepare_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    # Keep rows with meaningful financial labels for training
    # (You can relax this later if you have stronger revenue data.)
    d = d[(d["budget"].fillna(0) > 0) & (d["revenue"].fillna(0) > 0)].copy()

    # Define risk label
    d["roi"] = (d["revenue"] - d["budget"]) / d["budget"]
    d["roi"] = d["roi"].replace([np.inf, -np.inf], np.nan)
    d["is_loss"] = (d["roi"] < 0).astype(int)

    # Ensure required columns exist
    for col in NUM_FEATURES + CAT_FEATURES + [TARGET_REVENUE, TARGET_RISK]:
        if col not in d.columns:
            d[col] = np.nan

    return d


def train_models(df_train: pd.DataFrame):
    pre = make_preprocessor()

    # Revenue pipeline
    revenue_pipe = Pipeline(steps=[
        ("pre", pre),
        ("model", make_revenue_model()),
    ])

    # Risk pipeline
    risk_pipe = Pipeline(steps=[
        ("pre", pre),
        ("model", make_risk_model()),
    ])

    X = df_train[NUM_FEATURES + CAT_FEATURES].copy()
    y_rev = df_train[TARGET_REVENUE].copy()
    y_risk = df_train[TARGET_RISK].copy()

    X_train, X_test, yrev_train, yrev_test, yrisk_train, yrisk_test = train_test_split(
        X, y_rev, y_risk, test_size=0.2, random_state=42
    )

    revenue_pipe.fit(X_train, yrev_train)
    risk_pipe.fit(X_train, yrisk_train)

    # --- quick eval ---
    pred_log_rev = revenue_pipe.predict(X_test)
    pred_rev = np.expm1(pred_log_rev)
    true_rev = np.expm1(yrev_test)

    mae = mean_absolute_error(true_rev, pred_rev)
    r2 = r2_score(yrev_test, pred_log_rev)  # on log-scale target

    risk_proba = risk_pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(yrisk_test, risk_proba)

    metrics = {
        "revenue_mae_$": float(mae),
        "revenue_r2_log": float(r2),
        "risk_auc": float(auc),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }

    return revenue_pipe, risk_pipe, metrics



# In[20]:


# -----------------------------
# 7) Greenlight Score (0–100)
# -----------------------------
def greenlight_score(
    budget: float,
    predicted_revenue: float,
    risk_prob_loss: float,
    market_fit: float,
    weights=(0.55, 0.30, 0.15),
):
    """
    Combine:
    - Expected ROI (scaled)
    - Risk (loss probability)
    - Market fit proxy (scaled)

    Returns score in [0, 100].
    """
    budget = max(float(budget or 0), 1.0)
    predicted_revenue = max(float(predicted_revenue or 0), 0.0)

    exp_roi = (predicted_revenue - budget) / budget  # can be negative

    # Scale ROI into 0..1 with a smooth squashing function
    # ROI ~ 0 => ~0.5 ; large positive => ->1 ; very negative => ->0
    roi_scaled = 1 / (1 + np.exp(-1.5 * exp_roi))

    # Risk: lower loss prob is better
    risk_scaled = 1 - np.clip(risk_prob_loss, 0, 1)

    # Market fit expected in 0..1
    market_fit_scaled = float(np.clip(market_fit, 0, 1))

    w_roi, w_risk, w_fit = weights
    score_0_1 = w_roi * roi_scaled + w_risk * risk_scaled + w_fit * market_fit_scaled
    return float(np.clip(score_0_1 * 100, 0, 100))


def market_fit_proxy(row: pd.Series) -> float:
    """
    Simple proxy (0..1) using popularity + votes.
    Replace with a proper market-fit classifier later.
    """
    pop = float(row.get("popularity", 0) or 0)
    votes = float(row.get("vote_count", 0) or 0)

    # normalize into rough 0..1 ranges
    pop_n = 1 - np.exp(-pop / 20.0)     # saturates
    votes_n = 1 - np.exp(-votes / 500)  # saturates

    return float(np.clip(0.65 * pop_n + 0.35 * votes_n, 0, 1))


def score_projects(df: pd.DataFrame, revenue_pipe, risk_pipe) -> pd.DataFrame:
    out = df.copy()

    X = out[NUM_FEATURES + CAT_FEATURES].copy()
    pred_log_rev = revenue_pipe.predict(X)
    out["pred_revenue"] = np.expm1(pred_log_rev)

    out["risk_prob_loss"] = risk_pipe.predict_proba(X)[:, 1]
    out["market_fit"] = out.apply(market_fit_proxy, axis=1)

    out["greenlight_score"] = out.apply(
        lambda r: greenlight_score(
            budget=r.get("budget", np.nan),
            predicted_revenue=r.get("pred_revenue", np.nan),
            risk_prob_loss=r.get("risk_prob_loss", 0.5),
            market_fit=r.get("market_fit", 0.5),
        ),
        axis=1
    )

    # Risk level buckets
    out["risk_level"] = pd.cut(
        out["risk_prob_loss"],
        bins=[-0.01, 0.33, 0.66, 1.01],
        labels=["Low", "Medium", "High"]
    )

    # ROI scenarios (Conservative / Expected / Upside)
    # (Simple multipliers; replace with distributional model / quantile reg later)
    out["rev_conservative"] = out["pred_revenue"] * 0.75
    out["rev_expected"] = out["pred_revenue"] * 1.00
    out["rev_upside"] = out["pred_revenue"] * 1.35

    out["roi_conservative"] = (out["rev_conservative"] - out["budget"]) / out["budget"].replace(0, np.nan)
    out["roi_expected"] = (out["rev_expected"] - out["budget"]) / out["budget"].replace(0, np.nan)
    out["roi_upside"] = (out["rev_upside"] - out["budget"]) / out["budget"].replace(0, np.nan)

    return out


# In[21]:


# -----------------------------
# 8) End-to-end run
# -----------------------------

def run_pipeline():
    tmdb_movies, tmdb_credits, tmdb_alt, collected = load_data()

    core = build_core_tmdb(tmdb_movies, tmdb_credits)
    df = try_merge_extra_sources(core, tmdb_alt, collected)

    train_df = prepare_training_frame(df)
    revenue_pipe, risk_pipe, metrics = train_models(train_df)
    scored = score_projects(df, revenue_pipe, risk_pipe)

    return scored, metrics

