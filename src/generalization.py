"""A) benign-only autoencoder anomaly detection; B) held-out-attack test with LightGBM."""
import os
import numpy as np, pandas as pd, torch, torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from src.preprocess import load_clean, split, fit_encoder, to_matrix, TARGET_MULTI
from src.features_nn import build_design

torch.set_num_threads(2); torch.manual_seed(42); np.random.seed(42)
os.makedirs("results", exist_ok=True)

df, feats = load_clean()
train, test = split(df)
y = test[TARGET_MULTI].values
is_norm = y == "normal"
attacks = sorted(a for a in set(y) if a != "normal")

# ------------------------------------------------------------------ A) autoencoder
norm_tr = train[train[TARGET_MULTI] == "normal"]
fit_part, val_part = train_test_split(norm_tr, test_size=0.1, random_state=42)
Xfit, Xval, Xte = build_design(fit_part, train, [fit_part, val_part, test])
d = Xfit.shape[1]
print(f"AE: train on {len(Xfit)} normal flows, val {len(Xval)}, input dim {d}")

ae = nn.Sequential(nn.Linear(d, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU(),
                   nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, d))
opt = torch.optim.Adam(ae.parameters(), lr=2e-3)
Xt = torch.from_numpy(np.ascontiguousarray(Xfit))
for ep in range(60):
    perm = torch.randperm(len(Xt)); tot = 0.0
    for s in range(0, len(Xt), 256):
        b = Xt[perm[s:s + 256]]
        opt.zero_grad()
        loss = ((ae(b) - b) ** 2).mean()
        loss.backward(); opt.step(); tot += loss.item() * len(b)
    if ep % 10 == 9:
        print(f"  epoch {ep+1}/60 loss {tot/len(Xt):.4f}", flush=True)

def errors(X):
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(X))
        return ((ae(x) - x) ** 2).mean(1).numpy()

err_val, err_te = errors(Xval), errors(Xte)
thr1, thr5 = np.quantile(err_val, 0.99), np.quantile(err_val, 0.95)
print(f"AE overall AUROC (normal vs any attack): {roc_auc_score(~is_norm, err_te):.4f}")
print(f"AE actual FPR on test normal: @1% thr {np.mean(err_te[is_norm] > thr1):.4f}, "
      f"@5% thr {np.mean(err_te[is_norm] > thr5):.4f}")

ae_rows = {}
for a in attacks:
    m = is_norm | (y == a)
    ae_rows[a] = {
        "ae_auroc": roc_auc_score(y[m] == a, err_te[m]),
        "ae_tpr_at_1pct_fpr": float(np.mean(err_te[y == a] > thr1)),
        "ae_tpr_at_5pct_fpr": float(np.mean(err_te[y == a] > thr5)),
    }

# ------------------------------------------------------------------ B) held-out attack
def make_lgbm():
    return LGBMClassifier(n_estimators=100, num_leaves=15, learning_rate=0.15, max_bin=63,
                          class_weight="balanced", n_jobs=2, random_state=42, verbose=-1)

enc0 = fit_encoder(train)
m0 = make_lgbm().fit(to_matrix(train, feats, enc0), train[TARGET_MULTI])
pred0 = m0.predict(to_matrix(test, feats, enc0))

rows = []
for a in attacks:
    tr_sub = train[train[TARGET_MULTI] != a]
    enc = fit_encoder(tr_sub)
    m = make_lgbm().fit(to_matrix(tr_sub, feats, enc), tr_sub[TARGET_MULTI])
    te_a = test[test[TARGET_MULTI] == a]
    te_n = test[test[TARGET_MULTI] == "normal"]
    held_flagged = float((m.predict(to_matrix(te_a, feats, enc)) != "normal").mean())
    held_fpr = float((m.predict(to_matrix(te_n, feats, enc)) != "normal").mean())
    rows.append({"attack": a, "n_test": len(te_a),
                 "seen_flagged": float((pred0[y == a] != "normal").mean()),
                 "heldout_flagged": held_flagged, "heldout_model_fpr": held_fpr,
                 **ae_rows[a]})
    print(f"  held out {a}: flagged {held_flagged:.3f}", flush=True)

out = pd.DataFrame(rows).round(4)
out.to_csv("results/generalization.csv", index=False)
print("\n" + out.to_string(index=False))
print("\nsaved results/generalization.csv")
