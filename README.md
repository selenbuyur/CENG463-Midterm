# CENG 463 Machine Learning — Take-Home Midterm

Selen Buyur · İzmir Institute of Technology · Fall 2026–2027 · Instructor: Prof. Dr. Aytuğ Onan

A complete supervised-learning study on two real UCI data sets:

| Question | Notebook | Data | Topic |
|---|---|---|---|
| Q1 | `notebooks/Q1_data_preparation_leakage.ipynb` | Adult | audit, stratified split, leakage-safe pipeline, controlled leakage demo |
| Q2 | `notebooks/Q2_classification_error_analysis.ipynb` | Adult | dummy, logistic regression, Categorical NB, k-NN; imbalance; error analysis |
| Q3 | `notebooks/Q3_regression_regularization.ipynb` | Auto MPG | OLS, Ridge, Lasso, polynomial and tree models; bias–variance; residuals |
| Q4 | `notebooks/Q4_trees_bagging_boosting.ipynb` | Adult | decision tree, random forest, AdaBoost, gradient boosting; feature importance |
| Q5 | `notebooks/Q5_robustness_selection.ipynb` | Adult | robustness, paired bootstrap, multi-criteria selection, single test evaluation |

The compiled report is `CENG463_Midterm_310201075.pdf` in this folder; its LaTeX source is in `report/`
(`main.tex`, `references.bib`, `figures/`). Repository: https://github.com/selenbuyur/CENG463-Midterm

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py                  # executes Q1 ... Q5 in order, saving outputs in place
python run_all.py Q4 Q5            # or only selected notebooks
cd report && latexmk -pdf main.tex # rebuild the report
```

* The notebooks must run in order: Q1 writes the fixed split (`data/splits/adult_split.csv`), Q2 and Q4 write the tuned
  settings (`results/q2_best_params.json`, `results/q4_best_params.json`) that Q4 and Q5 read.
* All randomness uses `SEED = 463` (`src/common.py`); re-running reproduces every number except wall-clock times.
* Approximate run times on 2 CPUs: Q1 0.5 min, Q2 9.5 min, Q3 5 min, Q4 43 min, Q5 4 min. Q4 caches its staged
  boosting curves in `results/cache/` on the first run; this folder is not included in the archive, so a fresh run of
  Q4 recomputes them (a later run with the cache present takes about 15 min; delete the folder to force a recomputation).
* The Adult **test partition is used only in Q5(e)**, after the candidates and the selection rule were written to
  `results/q5_frozen_candidates.json`.

## Layout

```
data/raw/            unchanged data files (see data/README.md for sources and SHA-256 checksums)
data/splits/         fixed partitions (Adult 29,274 / 9,758 / 9,758; Auto MPG 238 / 80 / 80)
src/common.py        constants, loading, cleaning, splitting, saving helpers
src/models.py        preprocessing builders and model pipelines (incl. zero-aware binning for Naive Bayes)
notebooks/           executed notebooks Q1–Q5
results/tables/      every table as CSV and LaTeX, plus environment_q*.json (software versions)
results/figures/     every figure as PNG and PDF
results/*.json       summaries, tuned settings, frozen Q5 configuration
report/              LaTeX source of the report (main.tex, references.bib, figures/)
```

## Environment

Python 3.13.18, NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, SciPy 1.18.1, Matplotlib 3.11.2 (pinned in
`requirements.txt`); Linux x86-64, Intel Xeon @ 2.30 GHz, 2 vCPUs, 7 GB RAM.

## Data

* Adult — Becker, B. & Kohavi, R. (1996). UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20
* Auto MPG — Quinlan, R. (1993). UCI Machine Learning Repository. https://doi.org/10.24432/C5859H

## AI assistance

The use of AI tools is disclosed in Section 8 (LLM Usage Disclosure) of the report.
