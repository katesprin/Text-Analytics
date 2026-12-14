"""Inference for the espresso review analyzer: no gensim or scikit-learn needed at runtime.

- Tokenization is identical to the analysis notebook (section 6).
- Rating class: TF-IDF (idf = ln(N/df), L2-normalized) + multinomial logistic regression.
- Topics: variational inference for a fitted LDA model, the same E-step gensim uses.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import simplemma
from scipy.special import psi

CLASS_ORDER = ["Negative", "Neutral", "Positive"]
MODEL_DIR = Path(__file__).resolve().parent / "model"

# scikit-learn's English stop-word list, copied so the app does not need scikit-learn
STOP_WORDS = frozenset(json.loads((MODEL_DIR / "stop_words.json").read_text())) if (MODEL_DIR / "stop_words.json").exists() else frozenset()
HTML_RE = re.compile(r"<.*?>")
URL_RE = re.compile(r"http\S+|www\.\S+")
NONALNUM_RE = re.compile(r"[^a-zA-Z0-9\s]")


def tokenize(text: str) -> list[str]:
    """Lower-case, strip HTML/URLs/punctuation, drop stop words and short tokens, lemmatize."""
    text = text.lower()
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = NONALNUM_RE.sub(" ", text)
    return [simplemma.lemmatize(t, lang="en") for t in text.split() if t not in STOP_WORDS and len(t) > 2]


def _dirichlet_expectation(a: np.ndarray) -> np.ndarray:
    if a.ndim == 1:
        return psi(a) - psi(a.sum())
    return psi(a) - psi(a.sum(axis=1))[:, None]


def lda_topic_mix(tokens: list[str], lam: np.ndarray, alpha: np.ndarray, word_index: dict,
                  max_iter: int = 100, tol: float = 1e-3) -> np.ndarray:
    """Topic proportions for one document (variational E-step, as in gensim's LdaModel.inference)."""
    k = lam.shape[0]
    counts: dict[int, int] = {}
    for t in tokens:
        j = word_index.get(t)
        if j is not None:
            counts[j] = counts.get(j, 0) + 1
    if not counts:
        return np.full(k, np.nan)
    ids = np.fromiter(counts.keys(), dtype=int)
    cts = np.fromiter(counts.values(), dtype=float)
    exp_elog_beta = np.exp(_dirichlet_expectation(lam.astype(np.float64)))[:, ids]
    gamma = np.ones(k)
    exp_elog_theta = np.exp(_dirichlet_expectation(gamma))
    phinorm = exp_elog_theta @ exp_elog_beta + 1e-100
    for _ in range(max_iter):
        last = gamma
        gamma = alpha + exp_elog_theta * ((cts / phinorm) @ exp_elog_beta.T)
        exp_elog_theta = np.exp(_dirichlet_expectation(gamma))
        phinorm = exp_elog_theta @ exp_elog_beta + 1e-100
        if np.mean(np.abs(gamma - last)) < tol:
            break
    return gamma / gamma.sum()


@dataclass
class ReviewAnalyzer:
    vocab_index: dict
    vocab: list
    idf: np.ndarray
    coef: np.ndarray          # classes x terms
    intercept: np.ndarray
    lam: np.ndarray           # topics x LDA terms
    alpha: np.ndarray
    lda_index: dict

    @classmethod
    def load(cls, directory: Path = MODEL_DIR) -> "ReviewAnalyzer":
        vocab = json.loads((directory / "vocab.json").read_text())
        rm = np.load(directory / "rating_model.npz")
        lda = np.load(directory / "lda.npz")
        lda_vocab = json.loads((directory / "lda_vocab.json").read_text())
        return cls({w: i for i, w in enumerate(vocab)}, vocab, rm["idf"].astype(np.float64),
                   rm["coef"].astype(np.float64), rm["intercept"].astype(np.float64),
                   lda["lam"].astype(np.float64), lda["alpha"].astype(np.float64),
                   {w: i for i, w in enumerate(lda_vocab)})

    def _tfidf(self, tokens: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Known term indices and their L2-normalized TF-IDF weights."""
        counts: dict[int, int] = {}
        for t in tokens:
            j = self.vocab_index.get(t)
            if j is not None:
                counts[j] = counts.get(j, 0) + 1
        if not counts:
            return np.array([], dtype=int), np.array([])
        ids = np.fromiter(counts.keys(), dtype=int)
        w = np.fromiter(counts.values(), dtype=float) / len(tokens) * self.idf[ids]
        return ids, w / np.linalg.norm(w)

    def predict(self, text: str) -> dict:
        """Class probabilities, per-word contributions and topic mix for one review."""
        tokens = tokenize(text)
        ids, w = self._tfidf(tokens)
        logits = self.intercept + (self.coef[:, ids] @ w if len(ids) else 0.0)
        p = np.exp(logits - logits.max())
        p = p / p.sum()
        # contribution of each word to Positive-vs-Negative evidence
        contrib = {}
        if len(ids):
            pull = (self.coef[2, ids] - self.coef[0, ids]) * w
            contrib = {self.vocab[j]: float(c) for j, c in zip(ids, pull)}
        return {
            "tokens": tokens,
            "known_terms": int(len(ids)),
            "probabilities": dict(zip(CLASS_ORDER, p.tolist())),
            "predicted": CLASS_ORDER[int(np.argmax(p))],
            "word_pull": contrib,
            "topics": lda_topic_mix(tokens, self.lam, self.alpha, self.lda_index),
        }
