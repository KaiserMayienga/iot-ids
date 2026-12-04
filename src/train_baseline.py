"""LightGBM baseline: multiclass attack-type detection on ToN-IoT network flows."""
import argparse, json, os, time
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report, f1_score
from src.preprocess import (load_clean, split, fit_encoder, to_matrix,
                            TARGET_MULTI)

ap = argparse.ArgumentParser()
ap.add_argument("--use-dst-port", action="store_true",
                help="include dst_port (ablation; may leak)")
args = ap.parse_args()
tag = "with_dstport" if args.use_dst_port else "core"

df, feats = load_clean(use_dst_port=args.use_dst_port)
train, test = split(df)
enc = fit_encoder(train)
Xtr, Xte = to_matrix(train, feats, enc), to_matrix(test, feats, enc)
ytr, yte = train[TARGET_MULTI], test[TARGET_MULTI]
print(f"features ({len(feats)}): {feats}")
print(f"train {len(train)}  test {len(test)}")

model = LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=31,
                       class_weight="balanced", n_jobs=4, random_state=42,
                       verbose=-1)
t0 = time.time()
model.fit(Xtr, ytr)
train_s = time.time() - t0

pred = model.predict(Xte)
macro_f1 = f1_score(yte, pred, average="macro")
report = classification_report(yte, pred, digits=4)
print("\n" + report)

# Binary view: any non-normal prediction counts as an alert
true_normal = (yte == "normal").to_numpy()
alert = (pred != "normal")
fpr = float(alert[true_normal].mean())
attack_recall = float(alert[~true_normal].mean())

# Size and latency
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
mpath = f"models/lgbm_{tag}.txt"
model.booster_.save_model(mpath)
size_kb = os.path.getsize(mpath) / 1024
one = Xte.iloc[[0]]
model.predict(one)
t0 = time.perf_counter()
for i in range(200):
    model.predict(Xte.iloc[[i]])
single_ms = (time.perf_counter() - t0) / 200 * 1000
t0 = time.perf_counter()
model.predict(Xte)
batch_us = (time.perf_counter() - t0) / len(Xte) * 1e6

metrics = {
    "variant": tag, "n_features": len(feats), "macro_f1": round(macro_f1, 4),
    "false_positive_rate": round(fpr, 5), "attack_recall": round(attack_recall, 5),
    "model_size_kb": round(size_kb, 1), "train_seconds": round(train_s, 1),
    "latency_ms_single_flow": round(single_ms, 3),
    "latency_us_per_flow_batch": round(batch_us, 2),
}
print(json.dumps(metrics, indent=2))
with open(f"results/baseline_{tag}.json", "w") as f:
    json.dump(metrics, f, indent=2)
with open(f"results/baseline_{tag}_report.txt", "w") as f:
    f.write(report)
