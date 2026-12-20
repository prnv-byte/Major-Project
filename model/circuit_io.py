"""Circuit input vector: what actually enters the circuit (option A: standardisation is inside it).

Numeric columns are in RAW units after median imputation; categorical columns are one-hot.
Imputation and one-hot encoding stay outside the circuit and are not covered by the proof.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_prep import Preprocessor


def raw_circuit_inputs(prep: Preprocessor, X: pd.DataFrame) -> np.ndarray:
    """Same column order as prep.transform(), but numeric columns are not standardised."""
    cols = [X[c].fillna(prep.median[c]).to_numpy(dtype=np.float32) for c in prep.numeric]
    for c in prep.categorical:
        cols += [(X[c] == v).to_numpy(dtype=np.float32) for v in prep.categories[c]]
    return np.column_stack(cols).astype(np.float32)
