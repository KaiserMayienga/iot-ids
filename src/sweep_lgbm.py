"""Size / accuracy / latency sweep for compact LightGBM models (core features, no IPs/ports)."""
import csv, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from src.preprocess import load_clean, split, fit_encoder, to_matrix, TARGET_MULTI

# (n_estimators, num_leaves, learning_rate), smallest first so partial results are useful
CONFIGS = [
    (25, 7, 0.2), (50, 7, 0.2), (50, 15, 0.2),
    (100, 7, 0.15), (100, 15, 0.15), (100, 31, 0.15),
    (200, 15, 0.1),
]

df, feats = load_clean(use_dst_port=False)
train, test = split(df)
enc = fit_encoder(train)
Xtr, Xte = to_matrix(train, feats, enc), to_matrix(test, feats, enc)
ytr, yte = train[TARGET_MULTI], test[TARGET_MULTI]
Xte_np = Xte.values.astype(np.float64)
true_normal = (yte == "normal").to_numpy()
labels = sorted(yte.unique())

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
out_csv = "results/lgbm_sweep.csv"
rows = []

for n_est, leaves, lr in CONFIGS:
    name = f"lgbm_t{n_est}_l{leaves}"
    model = LGBMClassifier(n_estimators=n_est, num_leaves=leaves, learning_rate=lr,
                           max_bin=63, class_weight="balanced", n_jobs=2,
                           random_state=42, verbose=-1)
    t0 = time.time()
    model.fit(Xtr, ytr)
    train_s = time.time() - t0

    pred = model.predict(Xte)
    per_class = f1_score(yte, pred, average=None, labels=labels)
    f1d = dict(zip(labels, per_class))
    alert = (pred != "normal")
    fpr = float(alert[true_normal].mean())
    recall = float(alert[~true_normal].mean())

    path = f"models/{name}.txt"
    booster = model.booster_
    booster.save_model(path)
    size_kb = os.path.getsize(path) / 1024

    booster.predict(Xte_np[:1])  # warm-up
    t0 = time.perf_counter()
    for i in range(300):
        booster.predict(Xte_np[i:i + 1])
    single_ms = (time.perf_counter() - t0) / 300 * 1000
    t0 = time.perf_counter()
    booster.predict(Xte_np)
    batch_us = (time.perf_counter() - t0) / len(Xte_np) * 1e6

    row = {
        "name": name, "trees": n_est, "leaves": leaves,
        "macro_f1": round(f1_score(yte, pred, average="macro"), 4),
        "mitm_f1": round(f1d["mitm"], 4), "ransomware_f1": round(f1d["ransomware"], 4),
        "fpr": round(fpr, 5), "attack_recall": round(recall, 5),
        "size_kb": round(size_kb, 1), "train_s": round(train_s, 1),
        "latency_ms_single": round(single_ms, 3), "latency_us_batch": round(batch_us, 2),
    }
    rows.append(row)
    print(row, flush=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=row.keys())
        w.writeheader(); w.writerows(rows)

# Pareto-style plot: size vs macro-F1, point labels show single-flow latency
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter([r["size_kb"] for r in rows], [r["macro_f1"] for r in rows])
for r in rows:
    ax.annotate(f'{r["trees"]}t/{r["leaves"]}l\n{r["latency_ms_single"]} ms',
                (r["size_kb"], r["macro_f1"]), fontsize=7,
                textcoords="offset points", xytext=(4, 4))
ax.axhline(0.9348, ls="--", lw=0.8)
ax.text(ax.get_xlim()[0], 0.9355, " reference: 300 trees / 31 leaves (9.7 MB)", fontsize=7)
ax.set_xscale("log")
ax.set_xlabel("Model size (KB, log scale)"); ax.set_ylabel("Macro-F1")
ax.set_title("Compact LightGBM: size vs accuracy (core features)")
fig.tight_layout(); fig.savefig("results/lgbm_sweep.png", dpi=150)
print("done -> results/lgbm_sweep.csv, results/lgbm_sweep.png")
