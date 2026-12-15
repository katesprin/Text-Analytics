"""Compare TF-IDF, a fine-tuned transformer and a zero-shot LLM on the same held-out reviews.

Usage (Colab with a GPU; see notebooks/llm_vs_tfidf.ipynb):
    python -m llm.run --reviews work/reviews_clean.parquet --out results/llm

Each step writes its predictions to --out and is skipped on a rerun if already done,
so an interrupted Colab session can resume.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from analyzer import tokenize  # noqa: E402  (same tokenizer as the notebook and app)

from llm import data, evaluate  # noqa: E402

LABELS = np.array(data.CLASS_ORDER)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviews", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ft-model", default="distilroberta-base")
    ap.add_argument("--zs-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--zs-sample", type=int, default=2000, help="test reviews scored by the zero-shot LLM")
    ap.add_argument("--zs-batch-size", type=int, default=16)
    ap.add_argument("--max-train", type=int, default=None, help="cap training rows (smoke tests only)")
    ap.add_argument("--max-test", type=int, default=None, help="cap test rows (smoke tests only)")
    ap.add_argument("--skip-finetune", action="store_true")
    ap.add_argument("--skip-zeroshot", action="store_true")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    info = {"python": platform.python_version(), "args": {k: str(v) for k, v in vars(a).items()}}

    # ---- data ---------------------------------------------------------------------------------
    df = data.load_reviews(a.reviews)
    log(f"{len(df):,} reviews")
    train_idx, test_idx = data.split_indices(df)
    # 5% of training reviews held out to pick the fine-tuning epoch; every model trains on the rest
    fit_idx, val_idx = data.split_indices(df.iloc[train_idx], test_size=0.05)
    fit_idx, val_idx = train_idx[fit_idx], train_idx[val_idx]
    if a.max_train:
        fit_idx = data.sample_indices(df, fit_idx, a.max_train)
        val_idx = data.sample_indices(df, val_idx, max(50, a.max_train // 10))
    if a.max_test:
        test_idx = data.sample_indices(df, test_idx, a.max_test)
    zs_idx = data.sample_indices(df, test_idx, a.zs_sample)
    y = df["label"].to_numpy()
    info.update(n_fit=len(fit_idx), n_val=len(val_idx), n_test=len(test_idx), n_zeroshot=len(zs_idx))
    pd.DataFrame({"row": test_idx, "label": y[test_idx], "in_zeroshot_sample": np.isin(test_idx, zs_idx)}
                 ).to_parquet(a.out / "test_rows.parquet", index=False)

    def cached(name):
        p = a.out / f"proba_{name}.npy"
        return np.load(p) if p.exists() else None

    probs = {}

    # ---- 1. TF-IDF + logistic regression -------------------------------------------------------
    probs["tfidf"] = cached("tfidf")
    if probs["tfidf"] is None:
        log("TF-IDF baseline")
        t0 = time.time()
        df["tokens"] = df["text"].map(tokenize)
        probs["tfidf"] = data.tfidf_baseline(df, fit_idx, test_idx)
        np.save(a.out / "proba_tfidf.npy", probs["tfidf"])
        info["tfidf_minutes"] = (time.time() - t0) / 60

    # ---- 2. fine-tuned transformer --------------------------------------------------------------
    if not a.skip_finetune:
        probs["finetuned"] = cached("finetuned")
        if probs["finetuned"] is None:
            import torch
            from llm import finetune as ft
            cfg = ft.FinetuneConfig(model_name=a.ft_model, epochs=a.epochs, max_length=a.max_length,
                                    batch_size=a.batch_size)
            log(f"fine-tuning {cfg.model_name} on {len(fit_idx):,} reviews "
                f"({ft.n_steps(len(fit_idx), cfg):,} steps, device {ft.default_device()})")
            t0 = time.time()
            text = df["text_clean"].tolist()
            model, tok, hist = ft.finetune([text[i] for i in fit_idx], y[fit_idx],
                                           [text[i] for i in val_idx], y[val_idx], cfg, log=log)
            probs["finetuned"] = ft.predict_proba(model, tok, [text[i] for i in test_idx], cfg, ft.default_device())
            np.save(a.out / "proba_finetuned.npy", probs["finetuned"])
            pd.DataFrame(hist).to_csv(a.out / "finetune_history.csv", index=False)
            info["finetune_minutes"] = (time.time() - t0) / 60
            info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ---- 3. zero-shot LLM -----------------------------------------------------------------------
    if not a.skip_zeroshot:
        probs["zeroshot"] = cached("zeroshot")
        if probs["zeroshot"] is None:
            from llm import zeroshot as zs
            cfg = zs.ZeroShotConfig(model_name=a.zs_model, batch_size=a.zs_batch_size)
            log(f"zero-shot {cfg.model_name} on {len(zs_idx):,} test reviews")
            t0 = time.time()
            model, tok, device = zs.load(cfg)
            stars = zs.predict_star_proba(model, tok, device, df["text"].iloc[zs_idx].tolist(), cfg, log=log)
            np.save(a.out / "proba_zeroshot_stars.npy", stars)
            probs["zeroshot"] = zs.stars_to_classes(stars)
            np.save(a.out / "proba_zeroshot.npy", probs["zeroshot"])
            info["zeroshot_minutes"] = (time.time() - t0) / 60

    # ---- evaluation ------------------------------------------------------------------------------
    names = {"tfidf": "TF-IDF + logistic regression", "finetuned": f"Fine-tuned {a.ft_model}",
             "zeroshot": f"Zero-shot {a.zs_model.split('/')[-1]}"}
    y_test = y[test_idx]
    # zs_idx is sorted by row number while test_idx is in split order: map each zero-shot row to its
    # position in the test arrays so that every comparison pairs predictions for the same review
    pos_in_test = {row: i for i, row in enumerate(test_idx)}
    zs_pos = np.array([pos_in_test[r] for r in zs_idx], dtype=int)
    assert (test_idx[zs_pos] == zs_idx).all()
    full_rows, sample_rows, boot_rows = [], [], []
    for k, p in probs.items():
        if p is None:
            continue
        pred = p.argmax(1)
        if k != "zeroshot":
            full_rows.append({"model": names[k], **evaluate.scores(y_test, pred)})
            evaluate.confusion(y_test, pred).to_csv(a.out / f"confusion_{k}.csv")
            sample_rows.append({"model": names[k], **evaluate.scores(y_test[zs_pos], pred[zs_pos])})
        else:
            sample_rows.append({"model": names[k], **evaluate.scores(y[zs_idx], pred)})
            evaluate.confusion(y[zs_idx], pred).to_csv(a.out / "confusion_zeroshot.csv")

    base_full = probs["tfidf"].argmax(1)
    if probs.get("finetuned") is not None:
        boot_rows.append({"comparison": "Fine-tuned − TF-IDF (full test set)",
                          **evaluate.paired_bootstrap(y_test, base_full, probs["finetuned"].argmax(1))})
    if probs.get("zeroshot") is not None:
        boot_rows.append({"comparison": "Zero-shot − TF-IDF (zero-shot sample)",
                          **evaluate.paired_bootstrap(y[zs_idx], base_full[zs_pos], probs["zeroshot"].argmax(1))})
        if probs.get("finetuned") is not None:
            boot_rows.append({"comparison": "Zero-shot − fine-tuned (zero-shot sample)",
                              **evaluate.paired_bootstrap(y[zs_idx], probs["finetuned"].argmax(1)[zs_pos],
                                                          probs["zeroshot"].argmax(1))})

    stars_path = a.out / "proba_zeroshot_stars.npy"
    if stars_path.exists() and "rating" in df:
        sp = np.load(stars_path)
        true_stars = df["rating"].to_numpy()[zs_idx].astype(int)
        pred_star = sp.argmax(1) + 1
        expected = sp @ np.arange(1, 6)
        info["zeroshot_star_level"] = {
            "exact_star_accuracy": float((pred_star == true_stars).mean()),
            "within_one_star": float((np.abs(pred_star - true_stars) <= 1).mean()),
            "mae_expected_stars": float(np.abs(expected - true_stars).mean()),
            "spearman_expected_vs_true": float(pd.Series(expected).corr(pd.Series(true_stars), method="spearman")),
        }

    full = pd.DataFrame(full_rows)
    sample = pd.DataFrame(sample_rows)
    boot = pd.DataFrame(boot_rows)
    full.to_csv(a.out / "results_full_test.csv", index=False)
    sample.to_csv(a.out / "results_zeroshot_sample.csv", index=False)
    boot.to_csv(a.out / "bootstrap_differences.csv", index=False)
    prev = json.loads((a.out / "run_info.json").read_text()) if (a.out / "run_info.json").exists() else {}
    (a.out / "run_info.json").write_text(json.dumps({**prev, **info}, indent=2))
    pd.set_option("display.width", 160)
    log("Full test set:\n" + full.round(4).to_string(index=False))
    log(f"Zero-shot sample ({len(zs_idx):,} reviews):\n" + sample.round(4).to_string(index=False))
    if len(boot):
        log("Paired bootstrap, macro-F1 differences:\n" + boot.round(4).to_string(index=False))
    return full, sample, boot


if __name__ == "__main__":
    main()
