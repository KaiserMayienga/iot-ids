"""Numeric/one-hot design matrix for neural models. Scaling stats come from stats_df only."""
import numpy as np, pandas as pd
from src.preprocess import CAT_COLS, NUM_COLS

def build_design(stats_df, vocab_df, frames):
    def numeric(f):
        return np.log1p(f[NUM_COLS].astype(float).clip(lower=0)).values
    mu = numeric(stats_df).mean(0)
    sd = numeric(stats_df).std(0) + 1e-6
    cat_ref = pd.get_dummies(vocab_df[CAT_COLS], dtype=float).columns
    def design(f):
        num = (numeric(f) - mu) / sd
        cat = (pd.get_dummies(f[CAT_COLS], dtype=float)
               .reindex(columns=cat_ref, fill_value=0.0).values)
        return np.hstack([num, cat]).astype(np.float32)
    return [design(f) for f in frames]
