"""Build the review-analyzer artifacts from the cleaned reviews.

Reproduces the notebook's TF-IDF (idf = ln(N/df), min_df=5, max_df=0.5) + balanced logistic
regression (the best representation in RQ2) and the final LDA (K=18, seed 42), then saves
plain NumPy/JSON artifacts and aggregate tables for the Streamlit app. Raw review text is
not exported.

Usage (from the repository root, after scripts/prepare_reviews.py):
    python scripts/build_app_model.py --work-dir WORK
Writes app/model/* and app/data/*.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import simplemma
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel, LdaModel
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

_ap = argparse.ArgumentParser()
_ap.add_argument("--work-dir", type=Path, required=True)
WORK = _ap.parse_args().work_dir
OUT = Path(__file__).resolve().parents[1] / "app"
(OUT / "model").mkdir(parents=True, exist_ok=True)
(OUT / "data").mkdir(parents=True, exist_ok=True)
SEED = 42
CLASS_ORDER = ["Negative", "Neutral", "Positive"]
TIER_ORDER = ["Budget", "Mid-range", "Premium", "Unknown"]

# ---- tokenization: identical to notebook section 6 --------------------------------------------
STOP_WORDS = set(ENGLISH_STOP_WORDS)
HTML_RE = re.compile(r"<.*?>")
URL_RE = re.compile(r"http\S+|www\.\S+")
NONALNUM_RE = re.compile(r"[^a-zA-Z0-9\s]")


def heavy_tokenize(text):
    text = text.lower()
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = NONALNUM_RE.sub(" ", text)
    return [simplemma.lemmatize(t, lang="en") for t in text.split() if t not in STOP_WORDS and len(t) > 2]


t0 = time.time()
df = pd.read_parquet(WORK / "reviews_clean.parquet")
df["tokens"] = df["text"].apply(heavy_tokenize)
print(f"{len(df):,} reviews tokenized in {time.time() - t0:,.0f}s")

# ---- TF-IDF exactly as notebook section 10.1 -------------------------------------------------
cv = CountVectorizer(analyzer=lambda toks: toks, min_df=5, max_df=0.5)
X_counts = cv.fit_transform(df["tokens"])
vocab = cv.get_feature_names_out()
N = X_counts.shape[0]
doc_freq = np.asarray((X_counts > 0).sum(axis=0)).ravel()
idf = np.log(N / doc_freq)
doc_len = np.asarray(X_counts.sum(axis=1)).ravel().astype(float)
inv_len = np.divide(1.0, doc_len, out=np.zeros_like(doc_len), where=doc_len > 0)
X_tfidf = normalize((sparse.diags(inv_len) @ X_counts @ sparse.diags(idf)).tocsr())
print(f"TF-IDF: {X_tfidf.shape[0]:,} x {X_tfidf.shape[1]:,} terms")

y = df["rating_class"].to_numpy()
idx = np.arange(N)
tr, te = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=y)
clf = LogisticRegression(max_iter=2000, class_weight="balanced")
clf.fit(X_tfidf[tr], y[tr])
pred = clf.predict(X_tfidf[te])
metrics = {
    "n_reviews": int(N), "n_train": int(len(tr)), "n_test": int(len(te)), "n_terms": int(len(vocab)),
    "macro_f1": float(f1_score(y[te], pred, average="macro")),
    "accuracy": float(accuracy_score(y[te], pred)),
    "majority_class_accuracy": float((y[te] == "Positive").mean()),
    "per_class_f1": {c: float(v) for c, v in zip(clf.classes_, f1_score(y[te], pred, average=None, labels=clf.classes_))},
}
print(classification_report(y[te], pred, digits=3))

final = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X_tfidf, y)
assert list(final.classes_) == CLASS_ORDER
np.savez_compressed(OUT / "model" / "rating_model.npz", idf=idf.astype(np.float32),
                    coef=final.coef_.astype(np.float32), intercept=final.intercept_.astype(np.float32))
(OUT / "model" / "vocab.json").write_text(json.dumps(list(vocab)))

# ---- LDA exactly as notebook section 10.5 (final model, K = 18) ------------------------------
lda_df = df[df["n_tokens"] >= 5].reset_index(drop=True)
docs = lda_df["tokens"].tolist()
dictionary = Dictionary(docs)
dictionary.filter_extremes(no_below=20, no_above=0.5, keep_n=20_000)
corpus = [dictionary.doc2bow(d) for d in docs]
t0 = time.time()
K = 18
lda = LdaModel(corpus=corpus, id2word=dictionary, num_topics=K, passes=3, chunksize=2000,
               alpha="auto", eta="auto", random_state=SEED)
print(f"LDA K={K} on {len(corpus):,} reviews in {time.time() - t0:,.0f}s")

theta = np.zeros((len(corpus), K), dtype=np.float32)
for s in range(0, len(corpus), 5000):
    gamma, _ = lda.inference(corpus[s:s + 5000])
    theta[s:s + 5000] = gamma / gamma.sum(axis=1, keepdims=True)

rng = np.random.default_rng(SEED)
sel = np.sort(rng.choice(len(corpus), size=min(30_000, len(corpus)), replace=False))
cm = CoherenceModel(model=lda, texts=[docs[i] for i in sel], dictionary=dictionary,
                    coherence="c_npmi", topn=10, processes=1)
per_topic_npmi = cm.get_coherence_per_topic()

lam = lda.state.get_lambda()                                    # topics x terms, variational params
np.savez_compressed(OUT / "model" / "lda.npz", lam=lam.astype(np.float32), alpha=lda.alpha.astype(np.float32))
(OUT / "model" / "lda_vocab.json").write_text(json.dumps([dictionary[i] for i in range(len(dictionary))]))

# check that the app's NumPy inference matches gensim on a sample of documents
sys.path.insert(0, str(OUT))
from analyzer import lda_topic_mix  # noqa: E402

chk = rng.choice(len(corpus), 200, replace=False)
ours = np.array([lda_topic_mix(docs[i], lam, lda.alpha, {w: j for j, w in enumerate(dictionary[k] for k in range(len(dictionary)))}) for i in chk])
max_diff = float(np.abs(ours - theta[chk]).max())
print(f"NumPy vs gensim topic-mix max abs difference on 200 reviews: {max_diff:.4f}")

# ---- aggregate tables for the explorer --------------------------------------------------------
is_neg = (lda_df["rating_class"] == "Negative").to_numpy()
is_pos = (lda_df["rating_class"] == "Positive").to_numpy()
tn, tp = theta[is_neg], theta[is_pos]
diff = tn.mean(0) - tp.mean(0)
se = np.sqrt(tn.var(0, ddof=1) / len(tn) + tp.var(0, ddof=1) / len(tp))
topics = pd.DataFrame({
    "topic": np.arange(K),
    "top_words": [", ".join(w for w, _ in lda.show_topic(k, topn=10)) for k in range(K)],
    "npmi": np.round(per_topic_npmi, 4),
    "prevalence": theta.mean(0),
    "prev_negative": tn.mean(0), "prev_positive": tp.mean(0),
    "diff_neg_minus_pos": diff, "diff_ci_low": diff - 1.96 * se, "diff_ci_high": diff + 1.96 * se,
})
topics.to_csv(OUT / "data" / "topics.csv", index=False)

th = pd.DataFrame(theta, columns=[f"T{k}" for k in range(K)])
th["year"] = lda_df["review_year"].to_numpy()
th["price_tier"] = lda_df["price_tier"].to_numpy()
th["rating_class"] = lda_df["rating_class"].to_numpy()
by_year = th.groupby("year").mean(numeric_only=True)
by_year["n_reviews"] = th.groupby("year").size()
by_year.reset_index().to_csv(OUT / "data" / "topic_by_year.csv", index=False)
by_tier = th.groupby("price_tier").mean(numeric_only=True).reindex(TIER_ORDER)
by_tier["n_reviews"] = th.groupby("price_tier").size().reindex(TIER_ORDER)
by_tier.reset_index().to_csv(OUT / "data" / "topic_by_tier.csv", index=False)

mix = (df.groupby(["price_tier", "rating_class"]).size().unstack().reindex(TIER_ORDER)[CLASS_ORDER])
mix.reset_index().to_csv(OUT / "data" / "rating_by_tier.csv", index=False)
yr = df.groupby(["review_year", "rating_class"]).size().unstack()[CLASS_ORDER]
yr.reset_index().rename(columns={"review_year": "year"}).to_csv(OUT / "data" / "rating_by_year.csv", index=False)
mt = df.groupby(["machine_type", "rating_class"]).size().unstack()[CLASS_ORDER]
mt.reset_index().to_csv(OUT / "data" / "rating_by_machine_type.csv", index=False)

# most indicative words per class from the final model (for the explorer)
coef = pd.DataFrame(final.coef_.T, index=vocab, columns=CLASS_ORDER)
coef.to_csv(OUT / "data" / "word_weights.csv", index_label="word", float_format="%.4f")

metrics.update({"lda_k": K, "lda_reviews": int(len(corpus)), "lda_terms": int(len(dictionary)),
                "lda_mean_npmi": float(np.mean(per_topic_npmi)), "lda_numpy_vs_gensim_max_diff": max_diff,
                "years": [int(df["review_year"].min()), int(df["review_year"].max())]})
(OUT / "model" / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))
print(topics.sort_values("diff_neg_minus_pos", ascending=False)[["topic", "top_words", "diff_neg_minus_pos", "prevalence"]].to_string())
