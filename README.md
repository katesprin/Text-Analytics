# Customer Satisfaction in Espresso Machine Reviews

**Topic models, word embeddings and price tiers in 117,237 Amazon reviews**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white)
![gensim](https://img.shields.io/badge/gensim-4.4-4B8BBE)
![statsmodels](https://img.shields.io/badge/statsmodels-0.15-1f77b4)
![Colab](https://img.shields.io/badge/Run%20in-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Transformers-DistilRoBERTa%20%7C%20Qwen2.5-FFD21E?logo=huggingface&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-live%20app-FF4B4B?logo=streamlit&logoColor=white)

Star ratings tell you *how* satisfied customers are, not *why*. This project mines the text of Amazon reviews for 2,449 espresso machines to find which themes drive negative ratings, which text representation best predicts a review's rating, and how complaints differ between budget and premium machines.

🚀 **[Try the live app](https://coffee-review-analyzer.streamlit.app/)** · 📄 **[Read the full report (PDF)](reports/Nikitina_STA7935_Final_Report.pdf)** · 📓 **[Analysis notebook](notebooks/espresso_reviews_analysis.ipynb)** · 🌐 **[Notebook with all outputs (HTML)](reports/analysis_notebook.html)**

> Final project for STA 7935: Current Topics in Big Data Analytics, Fall 2026.

## Interactive app

**[coffee-review-analyzer.streamlit.app](https://coffee-review-analyzer.streamlit.app/)** turns the analysis into something you can try:

- **Analyze a review:** paste any review to get its predicted rating class, the words pushing it toward a good or bad rating, and its mix of the 18 topics
- **What reviews talk about:** every topic, with how much more common it is in negative than positive reviews (95% CIs) and the words most tied to each rating
- **Trends over time** and **price tiers:** topic and rating patterns from 2006 to 2023 and across Budget, Mid-range and Premium machines

<p align="center">
  <img src="figures/app_analyze.png" width="90%" alt="Review analyzer: predicted rating, influential words and topic mix">
</p>

The app reproduces the report's models exactly: the same 117,237 reviews, the same 10,124-term TF-IDF with logistic regression (macro-F1 0.649 on a 20% hold-out vs 0.648 in cross-validation) and the same K = 18 LDA topics. It ships only model parameters and aggregate tables, no review text, and runs without gensim or scikit-learn. See [Rebuilding the app](#rebuilding-the-app).

---

## Key findings

| Question | Answer |
|---|---|
| **What separates negative from positive reviews?** | Negative reviews are about what failed and what happened next: customer service and warranty repairs, machines that stop working and get returned, and leaks. Positive reviews are general praise and savings versus coffee shops. |
| **Which text representation predicts rating best?** | Plain TF-IDF (macro-F1 **0.648**). Skip-gram and fastText tied with it; CBOW and GloVe were significantly worse. No embedding beat TF-IDF. |
| **Do modern language models do better?** | Yes. A fine-tuned **DistilRoBERTa** reaches macro-F1 **0.738** on the same test reviews (+0.090, 95% CI [+0.083, +0.097]). A **zero-shot LLM** (Qwen2.5-1.5B) with no training beats TF-IDF too (+0.051), but almost never predicts 3★. [Details](#beyond-bag-of-words-transformers-and-llms) |
| **Do cheaper machines get worse reviews?** | Yes: 29.9% of Budget reviews are negative vs. 22.7% for Premium. After adjusting for machine type and period, the odds ratio is **0.77** [0.60, 0.99]. Failure and service complaints weigh *more* heavily at higher price tiers. These are associations, not causal effects. |
| **How have themes changed?** | Technical espresso topics (grinding, milk frothing, filters) declined from 2006 to 2023, while general praise, capsule machines and "stopped working" complaints rose. |

<p align="center">
  <img src="figures/rating_prediction_cv.png" width="48%" alt="Macro-F1 by text representation over 15 CV splits">
  <img src="figures/negative_share_by_tier.png" width="48%" alt="Negative review share by price tier">
</p>
<p align="center">
  <img src="figures/hot_cold_topics.png" width="96%" alt="Hot and cold topics, 2006 to 2023">
</p>

## Research questions

1. **RQ1:** Which themes distinguish Negative (1–2★) from Positive (4–5★) reviews, and which rise or fall over time?
2. **RQ2:** Which text representation best predicts the rating class (Negative / Neutral / Positive)?
3. **RQ3:** How are negative reviews and review themes associated with price tier, after accounting for machine type and period?

## Data

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (McAuley Lab), Home & Kitchen category: 3.7M products and 67.4M reviews, filtered down to espresso machines.

| Stage | Count |
|---|---|
| Candidate products (title or category mentions espresso machines) | 5,293 |
| In-scope machines after 5 documented exclusion rules | **2,449** |
| Reviews of in-scope machines | 125,291 |
| After removing duplicates, empty and non-English reviews | **117,237** |
| Rating mix | 66.1% Positive · 26.5% Negative · 7.3% Neutral |

Exclusion rules remove accessories, replacement parts, compatible-with listings, bundles and non-espresso brewers (moka pots, French presses, drip). Every keep/drop decision is written to an audit file. See [`data/README.md`](data/README.md) for download instructions; the raw data is not stored in this repository.

## Methods

**Text representations (RQ2)**
- TF-IDF with natural log (10,124 terms)
- Word2Vec skip-gram and CBOW, fastText, and a from-scratch GloVe (AdaGrad, 40 epochs), all trained on this corpus with identical settings (dim 100, window 5)
- Same multinomial logistic regression for every representation, evaluated on 15 identical splits (5-fold × 3 repeats)
- Nadeau–Bengio corrected confidence intervals, corrected resampled t-tests with Holm adjustment, Friedman test

**Topics (RQ1)**
- LDA with K ∈ {6, 10, 14, 18} chosen by NPMI coherence, plus topic diversity and cross-seed stability (Hungarian-matched Jaccard)
- Hot and cold topics via yearly linear trends (Griffiths & Steyvers, 2004) with Benjamini–Hochberg adjustment

**Price tiers (RQ3)**
- Tiers are price terciles among in-scope machines (cut points $139.99 and $284.95)
- Logistic and OLS regressions with machine-type and period controls, topic × tier interactions, and standard errors clustered by product

## Selected results

**Rating-class prediction** (mean over 15 CV splits, 59,999 reviews)

| Representation | Macro-F1 | 95% CI | Δ vs TF-IDF | p (Holm) |
|---|---|---|---|---|
| Majority class | 0.265 | – | – | – |
| **TF-IDF (ln)** | **0.648** | [0.644, 0.653] | – | – |
| Word2Vec skip-gram | 0.646 | [0.641, 0.651] | −0.002 | 0.615 |
| fastText | 0.646 | [0.639, 0.652] | −0.003 | 0.615 |
| Word2Vec CBOW | 0.634 | [0.627, 0.641] | −0.014 | 0.002 |
| GloVe | 0.616 | [0.610, 0.621] | −0.033 | <0.001 |

**Topics that differ most between negative and positive reviews** (LDA, K = 18)

| Topic | Top words | Neg − Pos (pp) |
|---|---|---|
| T6 | service, month, send, work, customer | +11.7 |
| T10 | work, do, just, try, return, stop | +11.3 |
| T17 | water, unit, leak, pump, tank | +5.4 |
| T3 | coffee, money, starbucks, shop, worth, save | −3.8 |
| T5 | espresso, great, easy, good, love | −20.0 |

<p align="center">
  <img src="figures/wordcloud_neg_vs_pos.png" width="96%" alt="Word clouds of negative vs positive reviews">
</p>

## Beyond bag-of-words: transformers and LLMs

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/katesprin/Text-Analytics/blob/main/notebooks/llm_vs_tfidf.ipynb)

RQ2 found that no word embedding beat TF-IDF. This extension asks whether **contextual language models** do, using the same 80/20 split (89,099 training and 23,448 test reviews):

- **Fine-tuned DistilRoBERTa** (82M parameters): reviews truncated to 256 tokens, 2 epochs, AdamW with warmup, class-weighted loss to match the balanced baseline, epoch chosen on a 5% validation split. 20 minutes on a free Colab T4.
- **Zero-shot Qwen2.5-1.5B-Instruct** (open, Apache-2.0): never trained on these reviews. It is asked how many stars the customer gave, and its probabilities for the digits 1–5 are read directly (no text parsing) and summed into the three classes. Scored on a stratified sample of 2,000 test reviews.

**Full test set (23,448 reviews)**

| Model | Macro-F1 | Accuracy | F1 Negative | F1 Neutral | F1 Positive |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.648 | 78.1% | 0.768 | 0.290 | 0.887 |
| **Fine-tuned DistilRoBERTa** | **0.738** | **86.7%** | **0.849** | **0.418** | **0.948** |

**All three models on the same 2,000 test reviews**

| Model | Macro-F1 | Accuracy | F1 Neutral |
|---|---|---|---|
| TF-IDF + logistic regression | 0.622 | 76.8% | 0.240 |
| **Fine-tuned DistilRoBERTa** | **0.709** | 85.7% | **0.344** |
| Zero-shot Qwen2.5-1.5B | 0.673 | **87.8%** | 0.229 |

**Paired bootstrap of macro-F1 differences** (2,000 resamples of reviews)

| Comparison | Difference | 95% CI |
|---|---|---|
| Fine-tuned − TF-IDF (full test set) | **+0.090** | [+0.083, +0.097] |
| Zero-shot − TF-IDF (2,000-review sample) | +0.051 | [+0.020, +0.084] |
| Zero-shot − fine-tuned (2,000-review sample) | −0.035 | [−0.066, −0.003] |

<p align="center">
  <img src="figures/llm_vs_tfidf.png" width="70%" alt="F1 by class for TF-IDF, fine-tuned DistilRoBERTa and zero-shot Qwen">
</p>
<p align="center">
  <img src="figures/llm_confusion_matrices.png" width="96%" alt="Confusion matrices for the three models">
</p>

**What this shows**
- **Context matters, but only when the model can learn from it.** Static embeddings (Word2Vec, GloVe) averaged over a review could not beat TF-IDF; a transformer fine-tuned on the same labelled reviews beats it clearly, with the biggest gain on the hardest class (Neutral F1 0.29 → 0.42).
- **A general LLM already understands reviews well with no training.** Zero-shot Qwen has the highest accuracy and catches the most negative reviews (87% recall), and its expected star rating correlates 0.83 with the true rating (Spearman). 95% of its star predictions are within one star.
- **But it avoids the middle.** It labels only 17% of 3★ reviews as neutral, splitting the rest between negative and positive, which caps its macro-F1. Fine-tuning teaches a model where this dataset draws the 3★ line.
- **Cost matters for deployment.** TF-IDF trains in seconds on a CPU and powers the [live app](https://coffee-review-analyzer.streamlit.app/); the transformer needs a GPU for 20 minutes but is 9 points better. That trade-off depends on how much a missed negative review costs.

Code: [`llm/`](llm/) (shared split, fine-tuning loop, zero-shot scoring, paired bootstrap; tested with tiny local models in `llm/tests/`) and [`notebooks/llm_vs_tfidf.ipynb`](notebooks/llm_vs_tfidf.ipynb). Results: [`results/llm/`](results/llm/).

## Repository structure

```
.
├── notebooks/
│   ├── espresso_reviews_analysis.ipynb   # end-to-end pipeline: selection → cleaning → models → tables
│   └── llm_vs_tfidf.ipynb                # fine-tuned transformer and zero-shot LLM (Colab GPU)
├── reports/
│   ├── Nikitina_STA7935_Final_Report.pdf # 8-page write-up
│   └── analysis_notebook.html            # executed notebook with all outputs
├── app/                                  # Streamlit review analyzer (live app)
│   ├── streamlit_app.py                  # UI
│   ├── analyzer.py                       # tokenization, rating model and LDA inference (NumPy only)
│   ├── model/                            # TF-IDF vocabulary, idf, logistic regression and LDA parameters
│   ├── data/                             # aggregate tables for the explorer tabs
│   ├── tests/                            # 9 pytest tests, including an end-to-end app run
│   └── requirements.txt
├── llm/                                  # fine-tuned transformer and zero-shot LLM vs TF-IDF (with tests)
├── results/llm/                          # metrics, confusion matrices and bootstrap results from the Colab run
├── scripts/                              # rebuild the app's model from the raw data
├── figures/                              # key figures exported from the notebook
├── data/
│   └── README.md                         # how to obtain the dataset
├── requirements.txt
├── LICENSE
└── README.md
```

## Reproducing the analysis

The notebook was built for Google Colab and reproduces every number, table and figure in the report.

1. Download `Home_and_Kitchen.jsonl.gz` and `meta_Home_and_Kitchen.jsonl.gz` from [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (public, no login).
2. Upload both files to a Google Drive folder.
3. Open [`notebooks/espresso_reviews_analysis.ipynb`](notebooks/espresso_reviews_analysis.ipynb) in Colab, set `DATA_DIR` in Section 0 to that folder, and choose **Runtime → Run all**.

The first run streams both files once and takes about an hour or more; intermediate results are cached to Drive, so reruns are fast. Random seed 42 is used throughout (LDA seeds 42, 43, 44).

To run locally instead, install the dependencies with `pip install -r requirements.txt`, remove the `google.colab` mount in Section 0, and point `DATA_DIR` at a local folder.

## Rebuilding the app

```bash
pip install -r app/requirements.txt pytest
pytest app/tests                            # 9 tests
streamlit run app/streamlit_app.py          # run locally
```

To regenerate `app/model` and `app/data` from scratch, run the notebook once in Colab (it caches `candidate_products.parquet` and `candidate_reviews.parquet` in `cache_v2/` on Drive), download that folder, then:

```bash
pip install -r scripts/requirements.txt     # pins pandas 2.2.3 like the notebook
python scripts/prepare_reviews.py --data-dir PATH_CONTAINING_cache_v2 --work-dir work
python scripts/build_app_model.py --work-dir work
```

`prepare_reviews.py` executes the notebook's own selection, cleaning and preprocessing cells, so the app is built from exactly the same 117,237 reviews as the report.

## Limitations

- Product selection is rule-based; a few edge cases remain (documented in the report).
- Only 23.3% of machines have a listed price, from a single 2023 snapshot, so tier results describe machines still on sale in 2023.
- K = 18 sits at the edge of the topic grid and has the lowest cross-seed stability; conclusions rest on topics with large effects.
- Price-tier results are associations. Reviewers are self-selected and price is entangled with machine type and expectations.

## Author

**Kate Nikitina** 

## References

Key methods: Blei et al. (2003) LDA · Mikolov et al. (2013) Word2Vec · Pennington et al. (2014) GloVe · Bojanowski et al. (2017) fastText · Röder et al. (2015) topic coherence · Nadeau & Bengio (2003) corrected resampled t-test · Hou et al. (2024) Amazon Reviews 2023. Full bibliography in the [report](reports/Nikitina_STA7935_Final_Report.pdf).

## License

Code is released under the [MIT License](LICENSE). The Amazon Reviews 2023 data is subject to its own terms; see [`data/README.md`](data/README.md).
