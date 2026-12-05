"""Median single-flow and batch latency for saved LightGBM boosters, 1 thread."""
import glob, statistics, time
import numpy as np, lightgbm as lgb
from src.preprocess import load_clean, split, fit_encoder, to_matrix

df, feats = load_clean()
train, test = split(df)
X = to_matrix(test, feats, fit_encoder(train)).values.astype(np.float64)

print(f"{'model':<18}{'KB':>8}{'single ms (median)':>22}{'batch us/flow':>16}")
for p in sorted(glob.glob("models/lgbm_t*_l*.txt")):
    b = lgb.Booster(model_file=p)
    b.predict(X[:1], num_threads=1)
    reps = []
    for _ in range(7):
        t0 = time.perf_counter()
        for i in range(400):
            b.predict(X[i:i+1], num_threads=1)
        reps.append((time.perf_counter() - t0) / 400 * 1000)
    t0 = time.perf_counter(); b.predict(X, num_threads=1)
    batch = (time.perf_counter() - t0) / len(X) * 1e6
    import os
    print(f"{p.split('/')[-1][:-4]:<18}{os.path.getsize(p)/1024:>8.0f}{statistics.median(reps):>22.3f}{batch:>16.1f}")
