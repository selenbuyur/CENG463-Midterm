"""Shared configuration and helpers for the CENG 463 take-home midterm.

Every notebook imports this module so that paths, the random seed, column
definitions, data loading and the fixed train/validation/test partition are
defined in exactly one place.
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Reproducibility and paths
# ---------------------------------------------------------------------------
SEED = 463  # single global seed used for every split, CV shuffle and model

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
for _p in (SPLITS, TABLES, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Adult (Census Income) -- classification dataset for Q1, Q2, Q4, Q5
# ---------------------------------------------------------------------------
ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income",
]
ADULT_TARGET = "income_gt_50k"           # 1 if income > 50K, else 0
ADULT_NUMERIC = ["age", "education_num", "capital_gain", "capital_loss",
                 "hours_per_week"]
ADULT_CATEGORICAL = ["workclass", "marital_status", "occupation",
                     "relationship", "race", "sex", "native_country"]
# Removed by domain reasoning (decided in Q1a, before any model is fitted):
#   fnlwgt    -> census sampling weight, not an attribute of the person
#   education -> one-to-one duplicate of education_num
ADULT_DROPPED = ["fnlwgt", "education"]
ADULT_FEATURES = ADULT_NUMERIC + ADULT_CATEGORICAL
MISSING_TOKEN = "Missing"


def load_adult_raw() -> pd.DataFrame:
    """Read the raw UCI file exactly as distributed ('?' marks missing)."""
    df = pd.read_csv(DATA_RAW / "adult.csv", header=None, names=ADULT_COLUMNS,
                     na_values="?", skipinitialspace=True)
    for c in df.select_dtypes(exclude="number").columns:
        df[c] = df[c].astype("object").str.strip()
    return df


def clean_adult(raw: pd.DataFrame) -> pd.DataFrame:
    """Deterministic, label-free cleaning applied before splitting.

    * exact duplicate records are removed so that one record cannot appear in
      both the training and the evaluation partitions;
    * the binary target is created from the income column.
    No statistic is estimated from the data here, so this step cannot leak.
    """
    df = raw.drop_duplicates(keep="first").copy()
    df[ADULT_TARGET] = (df["income"] == ">50K").astype(int)
    df = df.drop(columns=["income"])
    return df


def make_adult_split(df: pd.DataFrame, seed: int = SEED):
    """Stratified 60/20/20 train/validation/test partition (row labels)."""
    idx = df.index.to_numpy()
    y = df[ADULT_TARGET].to_numpy()
    dev_idx, test_idx = train_test_split(idx, test_size=0.20, stratify=y,
                                         random_state=seed)
    y_dev = df.loc[dev_idx, ADULT_TARGET].to_numpy()
    train_idx, val_idx = train_test_split(dev_idx, test_size=0.25,
                                          stratify=y_dev, random_state=seed)
    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def save_adult_split(train_idx, val_idx, test_idx) -> Path:
    parts = pd.concat([
        pd.DataFrame({"row_id": train_idx, "partition": "train"}),
        pd.DataFrame({"row_id": val_idx, "partition": "validation"}),
        pd.DataFrame({"row_id": test_idx, "partition": "test"}),
    ])
    path = SPLITS / "adult_split.csv"
    parts.to_csv(path, index=False)
    return path


def load_adult_split():
    """Return X/y for train, validation and test using the saved partition.

    Feature columns are restricted to ADULT_FEATURES (fnlwgt and education are
    excluded for the reasons documented in Q1a).
    """
    df = clean_adult(load_adult_raw())
    parts = pd.read_csv(SPLITS / "adult_split.csv")
    out = {}
    for name in ("train", "validation", "test"):
        rows = parts.loc[parts.partition == name, "row_id"].to_numpy()
        sub = df.loc[rows]
        out[name] = (sub[ADULT_FEATURES].copy(), sub[ADULT_TARGET].copy())
    return out


# ---------------------------------------------------------------------------
# Auto MPG -- regression dataset for Q3
# ---------------------------------------------------------------------------
MPG_TARGET = "mpg"
MPG_NUMERIC = ["cylinders", "displacement", "horsepower", "weight",
               "acceleration", "model_year"]
MPG_CATEGORICAL = ["origin"]
MPG_DROPPED = ["name"]  # car model name: identifier, ~300 unique values


def load_mpg_raw() -> pd.DataFrame:
    return pd.read_csv(DATA_RAW / "auto_mpg.csv")


def make_mpg_split(df: pd.DataFrame, seed: int = SEED, n_strata: int = 5):
    """60/20/20 split stratified on quintiles of the continuous target.

    A continuous target cannot be stratified directly (Q1b), so mpg is binned
    into quantile strata; this keeps the target distribution similar in the
    three small partitions (398 cars in total).
    """
    idx = df.index.to_numpy()
    strata = pd.qcut(df[MPG_TARGET], q=n_strata, labels=False).to_numpy()
    dev_idx, test_idx = train_test_split(idx, test_size=0.20, stratify=strata, random_state=seed)
    dev_strata = pd.Series(strata, index=idx).loc[dev_idx].to_numpy()
    train_idx, val_idx = train_test_split(dev_idx, test_size=0.25, stratify=dev_strata, random_state=seed)
    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def save_mpg_split(train_idx, val_idx, test_idx) -> Path:
    parts = pd.concat([pd.DataFrame({"row_id": ix, "partition": n}) for n, ix in
                       [("train", train_idx), ("validation", val_idx), ("test", test_idx)]])
    path = SPLITS / "mpg_split.csv"
    parts.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Saving helpers
# ---------------------------------------------------------------------------
def save_table(df: pd.DataFrame, name: str, index: bool = False,
               float_format: str = "%.4f", caption: str | None = None) -> None:
    """Save a result table as CSV (for the repo) and LaTeX (for the report)."""
    df.to_csv(TABLES / f"{name}.csv", index=index)
    try:
        latex = df.to_latex(index=index, float_format=float_format.__mod__,
                            escape=True, caption=caption, label=f"tab:{name}")
        (TABLES / f"{name}.tex").write_text(latex, encoding="utf-8")
    except Exception as exc:  # LaTeX export is a convenience only
        print(f"[save_table] LaTeX export skipped for {name}: {exc}")


def save_fig(fig, name: str) -> None:
    """Save a figure as PNG (notebook/README) and PDF (LaTeX report)."""
    fig.savefig(FIGURES / f"{name}.png", dpi=160, bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")


def environment_summary() -> dict:
    import matplotlib
    import scipy
    import sklearn
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__, "seed": SEED,
    }
    try:
        import os
        info["cpu_count"] = os.cpu_count()
    except Exception:
        pass
    return info


def save_environment(tag: str) -> None:
    (TABLES / f"environment_{tag}.json").write_text(
        json.dumps(environment_summary(), indent=2), encoding="utf-8")


class Timer:
    """Context manager that measures wall-clock seconds."""
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0
