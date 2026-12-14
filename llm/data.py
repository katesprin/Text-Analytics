"""Shared data split and the TF-IDF baseline, so every model is scored on identical reviews."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

CLASS_ORDER = ["Negative", "Neutral", "Positive"]
LABEL2ID = {c: i for i, c in enumerate(CLASS_ORDER)}
SEED = 42


def load_reviews(path) -> pd.DataFrame:
    """Cleaned reviews written by scripts/prepare_reviews.py, in a fixed row order."""
    df = pd.read_parquet(path)
    need = {"text", "text_clean", "rating_class"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df = df.reset_index(drop=True)
    df["label"] = df["rating_class"].map(LABEL2ID).astype(int)
    return df


def split_indices(df: pd.DataFrame, test_size: float = 0.2, seed: int = SEED):
    """80/20 stratified split: identical to the one used for the app's TF-IDF model."""
    idx = np.arange(len(df))
    return train_test_split(idx, test_size=test_size, random_state=seed, stratify=df["rating_class"].to_numpy())


def sample_indices(df: pd.DataFrame, pool: np.ndarray, n: int, seed: int = SEED) -> np.ndarray:
    """Stratified sample of n reviews from `pool`, keeping natural class proportions."""
    if n >= len(pool):
        return np.sort(pool)
    keep, _ = train_test_split(pool, train_size=n, random_state=seed, stratify=df["rating_class"].to_numpy()[pool])
    return np.sort(keep)


def tfidf_baseline(df: pd.DataFrame, train_idx, test_idx, tokens_col: str = "tokens"):
    """TF-IDF (idf = ln N/df, L2) + balanced logistic regression, as in the report.

    Returns class probabilities for test_idx (columns in CLASS_ORDER).
    """
    if tokens_col not in df:
        raise ValueError("df needs a token-list column; see llm.run.add_tokens")
    cv = CountVectorizer(analyzer=lambda toks: toks, min_df=5, max_df=0.5)
    X_counts = cv.fit_transform(df[tokens_col])          # vocabulary on all reviews, as in the notebook
    n = X_counts.shape[0]
    idf = np.log(n / np.asarray((X_counts > 0).sum(axis=0)).ravel())
    X = normalize((X_counts @ sparse.diags(idf)).tocsr())  # length scaling cancels under L2 norm
    y = df["label"].to_numpy()
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X[train_idx], y[train_idx])
    assert list(clf.classes_) == [0, 1, 2]
    return clf.predict_proba(X[test_idx])
