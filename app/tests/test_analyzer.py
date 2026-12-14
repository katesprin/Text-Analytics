import json
import sys
from pathlib import Path

import numpy as np
import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from analyzer import CLASS_ORDER, ReviewAnalyzer, tokenize  # noqa: E402


@pytest.fixture(scope="module")
def an():
    return ReviewAnalyzer.load()


def test_tokenizer_matches_notebook_rules():
    toks = tokenize("The <b>machines</b> were LEAKING after 2 months! See www.example.com")
    assert toks == ["machine", "leak", "month"]


def test_artifacts_match_published_analysis():
    m = json.loads((APP / "model" / "metrics.json").read_text())
    assert m["n_reviews"] == 117_237           # cleaned reviews in the report
    assert m["n_terms"] == 10_124              # TF-IDF vocabulary in the report
    assert m["lda_k"] == 18
    assert abs(m["macro_f1"] - 0.648) < 0.01   # report: 0.648 (15-split CV)


def test_probabilities_are_valid(an):
    r = an.predict("Great espresso, easy to clean, love it")
    p = np.array([r["probabilities"][c] for c in CLASS_ORDER])
    assert np.isclose(p.sum(), 1) and (p >= 0).all()


@pytest.mark.parametrize("text,expected", [
    ("Stopped working after two months, customer service never replied, returning it.", "Negative"),
    ("Absolutely love this machine, makes perfect espresso and saves me money every day.", "Positive"),
])
def test_clear_cases(an, text, expected):
    assert an.predict(text)["predicted"] == expected


def test_topic_mix_is_a_distribution(an):
    mix = an.predict("The milk frother and steam wand make great lattes and cappuccinos")["topics"]
    assert np.isclose(mix.sum(), 1)
    labels = json.loads((APP / "data" / "topic_labels.json").read_text())
    assert labels[str(int(np.argmax(mix)))] == "Milk frothing & lattes"


def test_unknown_words_do_not_crash(an):
    r = an.predict("zzzz qqqq xxyyzz")
    assert r["known_terms"] == 0
    assert np.isnan(r["topics"]).all()


def test_no_review_text_is_shipped():
    for f in (APP / "data").iterdir():
        assert f.stat().st_size < 1_000_000, f"{f.name} is unexpectedly large"


def test_app_runs_end_to_end():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    at.text_area[0].set_value("The pump leaks water all over the counter and it stopped working.").run()
    assert not at.exception
    assert any("Negative" in m.value for m in at.markdown)
