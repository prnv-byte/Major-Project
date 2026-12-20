"""Dataset loading, stratified splitting and a JSON-serialisable preprocessor.

The preprocessor is hand-written (not a pickled sklearn object) so that Phase 3
can apply the exact same transform on the user's device from a plain JSON file.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SEED = 42

GERMAN_COLUMNS = [
    "status_checking", "duration_months", "credit_history", "purpose", "credit_amount",
    "savings", "employment_since", "installment_rate", "personal_status_sex", "other_debtors",
    "residence_since", "property", "age", "other_installment_plans", "housing",
    "existing_credits", "job", "people_liable", "telephone", "foreign_worker", "target",
]
GERMAN_NUMERIC = ["duration_months", "credit_amount", "installment_rate", "residence_since",
                  "age", "existing_credits", "people_liable"]
GERMAN_CATEGORICAL = [c for c in GERMAN_COLUMNS[:-1] if c not in GERMAN_NUMERIC]

PIMA_COLUMNS = ["pregnancies", "glucose", "blood_pressure", "skin_thickness", "insulin",
                "bmi", "diabetes_pedigree", "age", "outcome"]
PIMA_ZERO_AS_MISSING = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]
PIMA_NUMERIC = PIMA_COLUMNS[:-1]


def load_financial(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """German Credit: whitespace-separated, class 1 = good, 2 = bad. Returns y with 1 = bad (high risk)."""
    df = pd.read_csv(path, sep=r"\s+", header=None, names=GERMAN_COLUMNS)
    if df.shape != (1000, 21):
        raise ValueError(f"Expected 1000x21 German Credit data, got {df.shape}")
    y = (df.pop("target") == 2).astype(int).to_numpy()
    return df, y


def load_medical(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Pima: 9 columns, with or without a header. Zeros in five columns become NaN (missing)."""
    raw = pd.read_csv(path, header=None)
    if not pd.api.types.is_numeric_dtype(raw.iloc[:, 0]):  # file has a header row
        raw = pd.read_csv(path)
    if raw.shape != (768, 9):
        raise ValueError(f"Expected 768x9 Pima data, got {raw.shape}")
    raw.columns = PIMA_COLUMNS
    raw = raw.astype(float)
    raw[PIMA_ZERO_AS_MISSING] = raw[PIMA_ZERO_AS_MISSING].replace(0.0, np.nan)
    y = raw.pop("outcome").astype(int).to_numpy()
    return raw, y


@dataclass(frozen=True)
class DomainSpec:
    loader: Callable[[Path], tuple[pd.DataFrame, np.ndarray]]
    raw_file: str
    numeric: list
    categorical: list


SPECS = {
    "financial": DomainSpec(load_financial, "model/data/financial/german.data",
                            GERMAN_NUMERIC, GERMAN_CATEGORICAL),
    "medical": DomainSpec(load_medical, "model/data/medical/pima-indians-diabetes.csv",
                          PIMA_NUMERIC, []),
}


def load_domain(domain: str) -> tuple[pd.DataFrame, np.ndarray]:
    spec = SPECS[domain]
    path = ROOT / spec.raw_file
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python model/download_data.py")
    return spec.loader(path)


def make_splits(y: np.ndarray) -> dict:
    """70/15/15 stratified split, seed 42. Returns index arrays."""
    idx = np.arange(len(y))
    train, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=SEED)
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


class Preprocessor:
    """Median imputation + standardisation for numeric columns, one-hot for categorical.

    fit() must only ever see training data (or the training part of a CV fold).
    """

    def __init__(self, numeric: list, categorical: list):
        self.numeric = list(numeric)
        self.categorical = list(categorical)
        self.median: dict = {}
        self.mean: dict = {}
        self.std: dict = {}
        self.categories: dict = {}

    def fit(self, X: pd.DataFrame) -> "Preprocessor":
        for c in self.numeric:
            med = float(X[c].median())
            filled = X[c].fillna(med)
            std = float(filled.std(ddof=0))
            self.median[c], self.mean[c] = med, float(filled.mean())
            self.std[c] = std if std > 0 else 1.0
        for c in self.categorical:
            self.categories[c] = sorted(X[c].dropna().unique().tolist())
        return self

    @property
    def feature_names(self) -> list:
        names = list(self.numeric)
        for c in self.categorical:
            names += [f"{c}={v}" for v in self.categories[c]]
        return names

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        cols = [((X[c].fillna(self.median[c]) - self.mean[c]) / self.std[c]).to_numpy(dtype=np.float32)
                for c in self.numeric]
        for c in self.categorical:  # unseen category -> all zeros
            cols += [(X[c] == v).to_numpy(dtype=np.float32) for v in self.categories[c]]
        return np.column_stack(cols).astype(np.float32)

    def to_dict(self) -> dict:
        return {"numeric": self.numeric, "categorical": self.categorical, "median": self.median,
                "mean": self.mean, "std": self.std, "categories": self.categories,
                "feature_names": self.feature_names}

    @classmethod
    def from_dict(cls, d: dict) -> "Preprocessor":
        p = cls(d["numeric"], d["categorical"])
        p.median, p.mean, p.std, p.categories = d["median"], d["mean"], d["std"], d["categories"]
        return p
