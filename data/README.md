# Data

The raw data is not included in this repository because of its size (several GB).

**Source:** [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), McAuley Lab, UC San Diego. Public, no login required.

**Files needed** (Home_and_Kitchen category):

| File | Contents |
|---|---|
| `meta_Home_and_Kitchen.jsonl.gz` | Item metadata, 3,735,584 products |
| `Home_and_Kitchen.jsonl.gz` | Reviews, 67,409,944 |

Place both files in one folder and set `DATA_DIR` in Section 0 of the notebook to that folder. The two files are joined on `parent_asin`.

**Citation**

> Yupeng Hou, Jiacheng Li, Zhankui He, An Yan, Xiusi Chen, and Julian McAuley. *Bridging Language and Items for Retrieval and Recommendation.* arXiv:2403.03952, 2024.
