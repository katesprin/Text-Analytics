"""Espresso Review Analyzer: interactive companion to the Text-Analytics project."""
import html
import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyzer import CLASS_ORDER, ReviewAnalyzer  # noqa: E402

st.set_page_config(page_title="Espresso Review Analyzer", page_icon="☕", layout="wide")
CLASS_COLORS = {"Negative": "#D9534F", "Neutral": "#9AA5B1", "Positive": "#2E9E5B"}
TIER_ORDER = ["Budget", "Mid-range", "Premium"]


@st.cache_resource
def load_analyzer() -> ReviewAnalyzer:
    return ReviewAnalyzer.load()


@st.cache_data
def load_tables():
    d = HERE / "data"
    labels = {int(k): v for k, v in json.loads((d / "topic_labels.json").read_text()).items()}
    topics = pd.read_csv(d / "topics.csv")
    topics["label"] = topics["topic"].map(labels)
    return {
        "labels": labels,
        "topics": topics,
        "by_year": pd.read_csv(d / "topic_by_year.csv"),
        "by_tier": pd.read_csv(d / "topic_by_tier.csv"),
        "rating_tier": pd.read_csv(d / "rating_by_tier.csv"),
        "rating_year": pd.read_csv(d / "rating_by_year.csv"),
        "weights": pd.read_csv(d / "word_weights.csv"),
        "metrics": json.loads((HERE / "model" / "metrics.json").read_text()),
    }


an = load_analyzer()
T = load_tables()
labels, metrics = T["labels"], T["metrics"]

st.title("☕ Espresso Review Analyzer")
st.caption(f"Built on {metrics['n_reviews']:,} Amazon reviews of 2,449 espresso machines (2000–2023). "
           "Paste a review to see how the model reads it, or explore what drives satisfaction.")

tab_try, tab_topics, tab_trends, tab_tiers, tab_about = st.tabs(
    ["Analyze a review", "What reviews talk about", "Trends over time", "Price tiers", "About"])

# ---------------------------------------------------------------------------------------------
EXAMPLES = {
    "Broke after warranty": "Worked fine for about four months, then it stopped heating. Customer service "
                            "made me ship it back at my own cost and it has been three weeks with no update.",
    "Happy home barista": "Makes a great shot with nice crema once you dial in the grind. Steam wand is strong "
                          "enough for latte art. Paid for itself in a couple of months of not going to the coffee shop.",
    "Mixed feelings": "The espresso is decent for the price, but the frother is weak, the drip tray is tiny "
                      "and it is louder than I expected.",
}

with tab_try:
    if "review_text" not in st.session_state:
        st.session_state.review_text = EXAMPLES["Broke after warranty"]
    st.write("Try an example or write your own (examples are invented, not real reviews):")
    cols = st.columns(len(EXAMPLES))
    for c, (name, text) in zip(cols, EXAMPLES.items()):
        if c.button(name, width="stretch"):
            st.session_state.review_text = text
    text = st.text_area("Review text", key="review_text", height=130)

    if len(text.split()) < 3:
        st.info("Type at least a few words.")
    else:
        r = an.predict(text)
        left, right = st.columns([1, 1.3])
        with left:
            st.subheader("Predicted rating")
            pred = r["predicted"]
            stars = {"Negative": "1–2 ★", "Neutral": "3 ★", "Positive": "4–5 ★"}[pred]
            st.markdown(f"<h3 style='color:{CLASS_COLORS[pred]};margin-top:0'>{pred} ({stars})</h3>",
                        unsafe_allow_html=True)
            probs = pd.DataFrame({"class": CLASS_ORDER, "probability": [r["probabilities"][c] for c in CLASS_ORDER]})
            st.altair_chart(
                alt.Chart(probs).mark_bar().encode(
                    x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title=None),
                    y=alt.Y("class:N", sort=CLASS_ORDER, title=None),
                    color=alt.Color("class:N", scale=alt.Scale(domain=CLASS_ORDER, range=list(CLASS_COLORS.values())),
                                    legend=None),
                    tooltip=[alt.Tooltip("probability:Q", format=".0%")],
                ).properties(height=130),
                width="stretch",
            )
            if r["known_terms"] < 3:
                st.warning("Few words in this review are in the model's vocabulary, so the prediction is uncertain.")

            pull = pd.Series(r["word_pull"]).sort_values()
            if len(pull):
                neg_words = [w for w, v in pull.items() if v < 0][:8]
                pos_words = [w for w, v in pull[::-1].items() if v > 0][:8]

                def chips(words, color):
                    return " ".join(f"<span style='background:{color}22;border:1px solid {color};border-radius:12px;"
                                    f"padding:2px 9px;margin:2px;display:inline-block'>{html.escape(w)}</span>"
                                    for w in words) or "<i>none</i>"
                st.markdown("**Words pulling toward a bad rating**<br>" + chips(neg_words, CLASS_COLORS["Negative"]),
                            unsafe_allow_html=True)
                st.markdown("**Words pulling toward a good rating**<br>" + chips(pos_words, CLASS_COLORS["Positive"]),
                            unsafe_allow_html=True)
                st.caption("Words are shown after lemmatization (e.g. *months* → *month*).")

        with right:
            st.subheader("Topics in this review")
            mix = r["topics"]
            if np.isnan(mix).all():
                st.info("Not enough topic words to estimate a topic mix.")
            else:
                tm = pd.DataFrame({"topic": [labels[k] for k in range(len(mix))], "share": mix})
                tm = tm.sort_values("share", ascending=False).head(5)
                tdiff = T["topics"].set_index("label")["diff_neg_minus_pos"]
                tm["usually"] = np.where(tdiff.reindex(tm["topic"]).to_numpy() > 0.01, "more common in bad reviews",
                                         np.where(tdiff.reindex(tm["topic"]).to_numpy() < -0.01,
                                                  "more common in good reviews", "neutral"))
                st.dataframe(
                    tm.rename(columns={"topic": "Topic", "share": "Share of this review",
                                       "usually": "Across all reviews, this topic is"}),
                    hide_index=True, width="stretch",
                    column_config={"Share of this review": st.column_config.ProgressColumn(
                        format="percent", min_value=0.0, max_value=1.0)},
                )
                st.caption("Topic shares come from the 18-topic LDA model; see the next tab for all topics.")
    st.caption(f"Model: TF-IDF + logistic regression, macro-F1 {metrics['macro_f1']:.2f} on "
               f"{metrics['n_test']:,} held-out reviews (always guessing 'Positive' would be right "
               f"{metrics['majority_class_accuracy']:.0%} of the time but score far lower on macro-F1). "
               "Neutral (3★) reviews are the hardest to recognise.")

# ---------------------------------------------------------------------------------------------
with tab_topics:
    st.subheader("18 topics found by LDA, and how they differ between bad and good reviews")
    tp = T["topics"].copy()
    tp["diff_pp"] = tp["diff_neg_minus_pos"] * 100
    tp["lo"] = tp["diff_ci_low"] * 100
    tp["hi"] = tp["diff_ci_high"] * 100
    order = tp.sort_values("diff_pp", ascending=False)["label"].tolist()
    base = alt.Chart(tp).encode(y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=280)))
    chart = (
        base.mark_rule(color="#555").encode(x="lo:Q", x2="hi:Q")
        + base.mark_point(filled=True, size=90).encode(
            x=alt.X("diff_pp:Q", title="Share in negative minus share in positive reviews (percentage points)"),
            color=alt.condition("datum.diff_pp > 0", alt.value(CLASS_COLORS["Negative"]),
                                alt.value(CLASS_COLORS["Positive"])),
            tooltip=["label", "top_words", alt.Tooltip("diff_pp:Q", format="+.1f", title="neg − pos (pp)"),
                     alt.Tooltip("prevalence:Q", format=".1%", title="share of all text")])
        + alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(strokeDash=[4, 4]).encode(x="x:Q")
    ).properties(height=520)
    st.altair_chart(chart, width="stretch")
    st.markdown("**Reading it:** bad reviews are about what failed and what happened next (customer service and "
                "warranty repairs, machines that stop working, leaks). Good reviews are general praise and savings "
                "versus coffee shops. Bars show 95% confidence intervals.")
    show = tp.sort_values("diff_pp", ascending=False)[["label", "top_words", "prevalence", "diff_pp", "npmi"]]
    st.dataframe(show.rename(columns={"label": "Topic", "top_words": "Top words", "prevalence": "Share of text",
                                      "diff_pp": "Neg − pos (pp)", "npmi": "Coherence (NPMI)"}),
                 hide_index=True, width="stretch",
                 column_config={"Share of text": st.column_config.NumberColumn(format="percent"),
                                "Neg − pos (pp)": st.column_config.NumberColumn(format="%+.1f"),
                                "Coherence (NPMI)": st.column_config.NumberColumn(format="%.3f")})

    st.subheader("Words most associated with each rating")
    w = T["weights"]
    c1, c2 = st.columns(2)
    for col, cls in zip((c1, c2), ("Negative", "Positive")):
        top = w.nlargest(20, cls)[["word", cls]].rename(columns={cls: "weight"})
        col.markdown(f"**{cls}**")
        col.altair_chart(alt.Chart(top).mark_bar(color=CLASS_COLORS[cls]).encode(
            x=alt.X("weight:Q", title="Model weight"), y=alt.Y("word:N", sort="-x", title=None)
        ).properties(height=420), width="stretch")

# ---------------------------------------------------------------------------------------------
with tab_trends:
    by_year = T["by_year"]
    by_year = by_year[by_year["n_reviews"] >= 300]
    st.subheader(f"How topics rose and fell, {int(by_year['year'].min())}–{int(by_year['year'].max())}")
    default = [6, 10, 13, 15, 2, 5]
    picked = st.multiselect("Topics", options=list(labels), default=default, format_func=lambda k: labels[k])
    if picked:
        long = by_year.melt(id_vars=["year"], value_vars=[f"T{k}" for k in picked], var_name="t", value_name="share")
        long["topic"] = long["t"].str[1:].astype(int).map(labels)
        st.altair_chart(alt.Chart(long).mark_line(point=True).encode(
            x=alt.X("year:O", title=None), y=alt.Y("share:Q", axis=alt.Axis(format="%"), title="Share of review text"),
            color=alt.Color("topic:N", legend=alt.Legend(orient="bottom", columns=2, labelLimit=300)),
            tooltip=["topic", "year", alt.Tooltip("share:Q", format=".1%")],
        ).properties(height=380), width="stretch")
    st.caption("Years with at least 300 reviews. General praise, capsule machines and 'stopped working' complaints "
               "grew over time, while technical espresso topics such as milk frothing slowly lost share "
               "(the report tests these trends formally).")

    ry = T["rating_year"].set_index("year")
    ry = ry[ry.sum(axis=1) >= 300]
    share = ry.div(ry.sum(axis=1), axis=0).reset_index().melt(id_vars="year", var_name="class", value_name="share")
    st.subheader("Rating mix by year")
    st.altair_chart(alt.Chart(share).mark_area().encode(
        x=alt.X("year:O", title=None), y=alt.Y("share:Q", stack="normalize", axis=alt.Axis(format="%"), title=None),
        color=alt.Color("class:N", scale=alt.Scale(domain=CLASS_ORDER, range=list(CLASS_COLORS.values())),
                        sort=CLASS_ORDER, title=None),
        order=alt.Order("class:N", sort="descending"),
        tooltip=["year", "class", alt.Tooltip("share:Q", format=".1%")],
    ).properties(height=260), width="stretch")

# ---------------------------------------------------------------------------------------------
with tab_tiers:
    st.subheader("Do cheaper machines get worse reviews?")
    rt = T["rating_tier"].set_index("price_tier").reindex(TIER_ORDER)
    neg = (rt["Negative"] / rt.sum(axis=1)).rename("negative_share").reset_index()
    st.altair_chart(alt.Chart(neg).mark_bar(color=CLASS_COLORS["Negative"]).encode(
        x=alt.X("price_tier:N", sort=TIER_ORDER, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("negative_share:Q", axis=alt.Axis(format="%"), title="Share of 1–2★ reviews"),
        tooltip=[alt.Tooltip("negative_share:Q", format=".1%")],
    ).properties(height=260, width=380), width="content")
    st.markdown("Price tiers are terciles of listed price among machines with a price (cut points $139.99 and "
                "$284.95). After adjusting for machine type and period, Premium reviews have lower odds of being "
                "negative than Budget (odds ratio 0.77, 95% CI 0.60–0.99). This is an association, not a causal effect.")

    st.subheader("Which topics are more common at each price level?")
    bt = T["by_tier"].set_index("price_tier").reindex(TIER_ORDER)
    rel = bt[[f"T{k}" for k in labels]].div(bt[[f"T{k}" for k in labels]].mean(axis=0), axis=1)
    heat = rel.reset_index().melt(id_vars="price_tier", var_name="t", value_name="ratio")
    heat["topic"] = heat["t"].str[1:].astype(int).map(labels)
    st.altair_chart(alt.Chart(heat).mark_rect().encode(
        x=alt.X("price_tier:N", sort=TIER_ORDER, title=None, axis=alt.Axis(labelAngle=0, orient="top", labelOverlap=False)),
        y=alt.Y("topic:N", title=None, axis=alt.Axis(labelLimit=280)),
        color=alt.Color("ratio:Q", scale=alt.Scale(scheme="redblue", domainMid=1, reverse=True),
                        title="vs. average"),
        tooltip=["topic", "price_tier", alt.Tooltip("ratio:Q", format=".2f", title="× average share")],
    ).properties(height=520, width=alt.Step(120)), width="content")
    st.caption("Ratio of each topic's share in a tier to its average across tiers (1.0 = average). Budget reviews "
               "talk more about filters, baskets and plastic parts; capsule machines dominate the mid-range; premium "
               "reviews are about grinding, cleaning and maintenance (super-automatic machines) and customer service.")

# ---------------------------------------------------------------------------------------------
with tab_about:
    m = metrics
    st.markdown(f"""
This app is an interactive companion to my project
**[Customer Satisfaction in Espresso Machine Reviews](https://github.com/katesprin/Text-Analytics)**
(STA 7935, Fall 2026). The [full report](https://github.com/katesprin/Text-Analytics/blob/main/reports/Nikitina_STA7935_Final_Report.pdf)
explains the methods and statistical tests.

**Data.** [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (McAuley Lab), Home & Kitchen:
{m['n_reviews']:,} English reviews of 2,449 espresso machines selected with five documented exclusion rules.
The app contains only model parameters and aggregate tables, not review text.

**Rating model.** Reviews are lower-cased, cleaned, stop-word filtered and lemmatized, then represented with
TF-IDF (idf = ln N/df, {m['n_terms']:,} terms) and classified with a class-balanced multinomial logistic
regression. TF-IDF matched or beat Word2Vec, fastText and GloVe in the project's repeated cross-validation.

| Held-out test ({m['n_test']:,} reviews) | Score |
|---|---|
| Macro-F1 | {m['macro_f1']:.3f} |
| Accuracy | {m['accuracy']:.3f} |
| F1 Negative / Neutral / Positive | {m['per_class_f1']['Negative']:.2f} / {m['per_class_f1']['Neutral']:.2f} / {m['per_class_f1']['Positive']:.2f} |

**Topic model.** LDA with K = {m['lda_k']} (chosen by NPMI coherence) on {m['lda_reviews']:,} reviews with at least
five content words. Topic names are my own summaries of each topic's top words.

**Limitations.** Amazon reviewers are self-selected; topics are statistical word patterns, not verified causes;
neutral 3★ reviews are hard to separate from mildly positive or negative ones.

Built by Kate Nikitina · [Source code](https://github.com/katesprin/Text-Analytics/tree/main/app)
""")
