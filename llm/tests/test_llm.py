"""Smoke tests with tiny randomly-initialized models: no downloads, runs on CPU in seconds."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm import data, evaluate, run, zeroshot  # noqa: E402


@pytest.fixture(scope="module")
def reviews(tmp_path_factory):
    rng = np.random.default_rng(0)
    good = ["great espresso, love it", "easy to use and clean", "saves money vs the coffee shop"]
    bad = ["stopped working after a month", "leaks water everywhere", "customer service never replied"]
    mid = ["okay for the price", "frother is weak but coffee is fine", "decent, nothing special"]
    rows = []
    for i in range(600):
        r = int(rng.choice([1, 2, 3, 4, 5], p=[.15, .1, .1, .2, .45]))
        pool = bad if r <= 2 else mid if r == 3 else good
        text = " ".join(rng.choice(pool, 2)) + f" machine {i}"
        rows.append({"text": text, "text_clean": text, "rating": r,
                     "rating_class": "Negative" if r <= 2 else "Neutral" if r == 3 else "Positive"})
    p = tmp_path_factory.mktemp("d") / "reviews.parquet"
    pd.DataFrame(rows).to_parquet(p)
    return p


@pytest.fixture(scope="module")
def tiny_models(tmp_path_factory, reviews):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import (PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, RobertaConfig,
                              RobertaForMaskedLM)
    d = tmp_path_factory.mktemp("models")
    texts = pd.read_parquet(reviews)["text"].tolist()
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=400, special_tokens=["<pad>", "<s>", "</s>", "<unk>", "<mask>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", bos_token="<s>", eos_token="</s>",
                                   unk_token="<unk>", mask_token="<mask>")
    enc = RobertaConfig(vocab_size=len(fast), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=300, pad_token_id=fast.pad_token_id,
                        type_vocab_size=1)
    RobertaForMaskedLM(enc).save_pretrained(d / "enc")
    fast.save_pretrained(d / "enc")
    fast.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
                          "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    lm = Qwen2Config(vocab_size=len(fast), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                     num_attention_heads=2, num_key_value_heads=1, pad_token_id=fast.pad_token_id,
                     tie_word_embeddings=True)
    Qwen2ForCausalLM(lm).save_pretrained(d / "lm")
    fast.save_pretrained(d / "lm")
    return d / "enc", d / "lm"


def test_split_is_stable_and_stratified(reviews):
    df = data.load_reviews(reviews)
    a1, b1 = data.split_indices(df)
    a2, b2 = data.split_indices(df)
    assert (a1 == a2).all() and (b1 == b2).all()
    assert len(set(a1) & set(b1)) == 0 and len(a1) + len(b1) == len(df)
    share = lambda idx: df["label"].iloc[idx].value_counts(normalize=True).sort_index()
    assert np.allclose(share(a1), share(b1), atol=0.03)


def test_stars_to_classes():
    p = np.array([[.1, .2, .3, .25, .15]])
    assert np.allclose(zeroshot.stars_to_classes(p), [[.3, .3, .4]])


def test_paired_bootstrap_identical_models_is_zero():
    y = np.array([0, 1, 2] * 30)
    r = evaluate.paired_bootstrap(y, y, y, n_boot=200)
    assert r["diff"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0


def test_full_pipeline_runs_and_resumes(reviews, tiny_models, tmp_path):
    enc, lm = tiny_models
    args = ["--reviews", str(reviews), "--out", str(tmp_path), "--ft-model", str(enc), "--zs-model", str(lm),
            "--epochs", "1", "--batch-size", "16", "--max-length", "64", "--zs-sample", "40", "--zs-batch-size", "8"]
    full, sample, boot = run.main(args)
    assert set(full["model"]) == {"TF-IDF + logistic regression", f"Fine-tuned {enc}"}
    assert len(sample) == 3 and len(boot) == 3
    assert full["macro_f1"].between(0, 1).all()
    # TF-IDF easily separates the synthetic classes
    assert full.loc[full["model"].str.startswith("TF-IDF"), "macro_f1"].item() > 0.9
    # each bootstrap point estimate must equal the difference of the scores in the tables
    m = sample.set_index("model")["macro_f1"]
    tf, fine, zero = m.iloc[0], m.iloc[1], m.iloc[2]
    b = boot.set_index("comparison")["diff"]
    assert np.isclose(b.iloc[0], full["macro_f1"].iloc[1] - full["macro_f1"].iloc[0])
    assert np.isclose(b.iloc[1], zero - tf)
    assert np.isclose(b.iloc[2], zero - fine)
    p = np.load(tmp_path / "proba_zeroshot.npy")
    assert p.shape == (40, 3) and np.allclose(p.sum(1), 1, atol=1e-5)
    info = json.loads((tmp_path / "run_info.json").read_text())
    assert "zeroshot_star_level" in info
    # second run reuses cached predictions
    mtime = (tmp_path / "proba_finetuned.npy").stat().st_mtime
    run.main(args)
    assert (tmp_path / "proba_finetuned.npy").stat().st_mtime == mtime
