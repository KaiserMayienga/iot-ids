"""Confusion matrix + SHAP feature importance for LightGBM 100t/15l (core features)."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from lightgbm import LGBMClassifier
from sklearn.metrics import confusion_matrix
from src.preprocess import load_clean, split, fit_encoder, to_matrix, TARGET_MULTI

df, feats = load_clean()
train, test = split(df)
enc = fit_encoder(train)
Xtr, Xte = to_matrix(train, feats, enc), to_matrix(test, feats, enc)
ytr, yte = train[TARGET_MULTI], test[TARGET_MULTI]

model = LGBMClassifier(n_estimators=100, num_leaves=15, learning_rate=0.15, max_bin=63,
                       class_weight="balanced", n_jobs=2, random_state=42, verbose=-1)
model.fit(Xtr, ytr)
pred = model.predict(Xte)
labels = list(model.classes_)

# ---- confusion matrix (row-normalised, counts shown in CSV)
cm = confusion_matrix(yte, pred, labels=labels)
pd.DataFrame(cm, index=labels, columns=labels).to_csv("results/confusion_counts.csv")
cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(7.5, 6.5))
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
for i in range(len(labels)):
    for j in range(len(labels)):
        if cmn[i, j] >= 0.005:
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.5 else "black")
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title("LightGBM 100t/15l: row-normalised confusion matrix")
fig.colorbar(im, fraction=0.046); fig.tight_layout()
fig.savefig("results/confusion_matrix.png", dpi=150)
print("top confusions (true -> predicted, share of true class):")
off = [(labels[i], labels[j], cmn[i, j], cm[i, j]) for i in range(len(labels))
       for j in range(len(labels)) if i != j and cm[i, j] > 0]
for t, p, s, n in sorted(off, key=lambda r: -r[2])[:8]:
    print(f"  {t:>10} -> {p:<10} {s:.3f}  ({n} rows)")

# ---- SHAP
sample = Xte.sample(min(2000, len(Xte)), random_state=42)
sv = shap.TreeExplainer(model).shap_values(sample)
arr = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
if arr.shape[-1] != len(labels):            # (classes, n, features) layout
    arr = np.moveaxis(arr, 0, -1)
per_class = np.abs(arr).mean(0)             # features x classes
imp = pd.DataFrame(per_class, index=feats, columns=labels)
imp["ALL_CLASSES"] = imp.mean(1)
imp.sort_values("ALL_CLASSES", ascending=False).round(4).to_csv("results/shap_importance.csv")

order = imp["ALL_CLASSES"].sort_values()
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.barh(order.index, order.values)
ax.set_xlabel("Mean |SHAP| (averaged over classes)")
ax.set_title("Feature importance, LightGBM 100t/15l")
fig.tight_layout(); fig.savefig("results/shap_importance.png", dpi=150)

print("\noverall top features:", list(order.index[::-1][:5]))
for c in ("mitm", "ransomware"):
    print(f"top features for {c}:", list(imp[c].sort_values(ascending=False).index[:3]))
print("\nsaved confusion_matrix.png, confusion_counts.csv, shap_importance.png/.csv")
