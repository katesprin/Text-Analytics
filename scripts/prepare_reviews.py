"""Step 1 of rebuilding the app: reproduce the cleaned review set outside Colab.

Runs the analysis notebook's own data-preparation cells (product selection, price tiers,
review matching, cleaning, rating classes, preprocessing) with the Colab paths replaced.
The product-selection cells are taken from the executed notebook in
reports/analysis_notebook.html, which is the run behind the published numbers.

Usage (from the repository root, with the notebook's pinned pandas==2.2.3):
    python scripts/prepare_reviews.py --data-dir PATH --work-dir WORK

PATH must contain cache_v2/candidate_products.parquet and cache_v2/candidate_reviews.parquet,
which the notebook writes to Google Drive on its first run.
Writes WORK/reviews_clean.parquet (117,237 reviews) and WORK/machines.parquet (2,449 machines).
"""
import argparse
import difflib
import html
import json
import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "espresso_reviews_analysis.ipynb"
REPORT_HTML = ROOT / "reports" / "analysis_notebook.html"
CELLS = [4, 6, 8, 11, 13, 15, 17, 22, 24]     # notebook cell numbers
FROM_REPORT = {6, 8}                           # product selection: use the executed version


def report_code_cells() -> list[str]:
    raw = REPORT_HTML.read_text()
    blocks = re.findall(r'<div class="highlight[^"]*"><pre>(.*?)</pre>', raw, flags=re.S)
    return [html.unescape(re.sub(r"<[^>]+>", "", b)) for b in blocks]


def main(data_dir: Path, work: Path) -> None:
    nb = json.loads(NB.read_text())
    report = report_code_cells()
    (work / "outputs" / "figures").mkdir(parents=True, exist_ok=True)
    (work / "outputs" / "analysis").mkdir(parents=True, exist_ok=True)
    ns = {"__name__": "__nb__", "DATA_DIR": str(data_dir)}

    for i in CELLS:
        src = "".join(nb["cells"][i]["source"])
        if i in FROM_REPORT:
            src = max(report, key=lambda c: difflib.SequenceMatcher(None, c[:600], src[:600]).ratio())
        src = "\n".join(l for l in src.split("\n") if not l.strip().startswith("!"))
        src = src.replace("/content/outputs", str(work / "outputs")).replace("plt.show()", "plt.close('all')")
        t0 = time.time()
        print(f"\n######## notebook cell {i} ########", flush=True)
        exec(compile(src, f"cell{i}", "exec"), ns)
        print(f"[done in {time.time() - t0:,.0f}s]", flush=True)

    ns["df"].drop(columns=["tokens"]).to_parquet(work / "reviews_clean.parquet", index=False)
    ns["meta_df"].to_parquet(work / "machines.parquet", index=False)
    print(f"\nSaved {len(ns['df']):,} cleaned reviews and {len(ns['meta_df']):,} machines to {work}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    a = ap.parse_args()
    main(a.data_dir, a.work_dir)
