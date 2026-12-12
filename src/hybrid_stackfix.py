"""Stacking fix: single-model autoencoder errors everywhere (train and test)."""
import numpy as np, pandas as pd, torch, torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.model_selection import KFold
from src.preprocess import load_clean, split, fit_encoder, to_matrix, TARGET_MULTI
from src.features_nn import build_design

torch.set_num_threads(2); np.random.seed(42)
W = {"backdoor": 5, "ransomware": 5, "mitm": 5, "ddos": 5, "password": 5,
     "dos": 4, "injection": 4, "scanning": 3, "xss": 3}
FA_COST = 1.0
df, feats = load_clean()
train, test = split(df)
y_tr, y_te = train[TARGET_MULTI].values, test[TARGET_MULTI].values
attacks = sorted(W)
normal = y_te == "normal"
n_a = {a: int((y_te == a).sum()) for a in attacks}
norm_idx = np.where(y_tr == "normal")[0]
rng = np.random.default_rng(42)

Xtr_nn, Xte_nn = build_design(train.iloc[norm_idx], train, [train, test])
d = Xtr_nn.shape[1]

def train_ae(X, seed, epochs=40):
    torch.manual_seed(seed)
    ae = nn.Sequential(nn.Linear(d, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU(),
                       nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, d))
    opt = torch.optim.Adam(ae.parameters(), lr=2e-3)
    Xt = torch.from_numpy(np.ascontiguousarray(X))
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for s in range(0, len(Xt), 256):
            b = Xt[perm[s:s + 256]]
            opt.zero_grad(); ((ae(b) - b) ** 2).mean().backward(); opt.step()
    return ae

def recon_err(ae, X):
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(X))
        return ((ae(x) - x) ** 2).mean(1).numpy()

aes = []
id_tr = rng.integers(0, 3, len(train))      # attack rows: a random model
for k, (fit_i, hold_i) in enumerate(KFold(3, shuffle=True, random_state=42).split(norm_idx)):
    aes.append(train_ae(Xtr_nn[norm_idx[fit_i]], seed=k))
    id_tr[norm_idx[hold_i]] = k             # normal rows: the model that never saw them
    print(f"autoencoder fold {k+1}/3 done", flush=True)
id_te = rng.integers(0, 3, len(test))
ae_tr = np.stack([recon_err(a, Xtr_nn) for a in aes])[id_tr, np.arange(len(train))]
ae_te = np.stack([recon_err(a, Xte_nn) for a in aes])[id_te, np.arange(len(test))]
thr1 = np.quantile(ae_tr[norm_idx], 0.99)
thr5 = np.quantile(ae_tr[norm_idx], 0.95)

def lgbm():
    return LGBMClassifier(n_estimators=100, num_leaves=15, learning_rate=0.15, max_bin=63,
                          class_weight="balanced", n_jobs=2, random_state=42, verbose=-1)

def report(alert, name):
    rec = {a: alert[y_te == a].mean() for a in attacks}
    miss = sum(W[a] * (1 - rec[a]) * n_a[a] for a in attacks)
    return {"detector": name, "fpr": alert[normal].mean(),
            "attack_recall": alert[~normal].mean(),
            "cost_per_1000_test_mix": (miss + FA_COST * alert[normal].sum()) / len(y_te) * 1000}

enc = fit_encoder(train)
Xtr_t, Xte_t = to_matrix(train, feats, enc), to_matrix(test, feats, enc)
p_base = lgbm().fit(Xtr_t, y_tr).predict(Xte_t)
Xtr_s, Xte_s = Xtr_t.copy(), Xte_t.copy()
Xtr_s["ae_err"], Xte_s["ae_err"] = ae_tr, ae_te
p_stack = lgbm().fit(Xtr_s, y_tr).predict(Xte_s)
lg = p_base != "normal"
overall = pd.DataFrame([
    report(lg, "lgbm"), report(lg | (ae_te > thr1), "OR lgbm + AE@1%"),
    report(lg | (ae_te > thr5), "OR lgbm + AE@5%"),
    report(p_stack != "normal", "stacked (fixed)")]).round(4)
overall.to_csv("results/hybrid_stackfix_overall.csv", index=False)
print(overall.to_string(index=False), flush=True)

rows = []
for a in attacks:
    sub = np.where(y_tr != a)[0]
    enc_a = fit_encoder(train.iloc[sub])
    Xs = to_matrix(train.iloc[sub], feats, enc_a); Xs["ae_err"] = ae_tr[sub]
    ev = np.where((y_te == a) | normal)[0]
    Xe = to_matrix(test.iloc[ev], feats, enc_a); Xe["ae_err"] = ae_te[ev]
    m_p = lgbm().fit(Xs.drop(columns="ae_err"), y_tr[sub])
    m_s = lgbm().fit(Xs, y_tr[sub])
    pa = m_p.predict(Xe.drop(columns="ae_err")) != "normal"
    ps = m_s.predict(Xe) != "normal"
    hit, nrm = y_te[ev] == a, y_te[ev] == "normal"
    row = {"heldout_attack": a, "n_test": int(hit.sum())}
    for k, v in {"lgbm": pa, "OR@1%": pa | (ae_te[ev] > thr1),
                 "OR@5%": pa | (ae_te[ev] > thr5), "stacked": ps}.items():
        row[f"{k}_flagged"] = v[hit].mean()
        row[f"{k}_fpr"] = v[nrm].mean()
    rows.append(row); print(f"  held out {a} done", flush=True)
ho = pd.DataFrame(rows).round(4)
ho.to_csv("results/hybrid_stackfix_heldout.csv", index=False)
print(ho[["heldout_attack", "n_test", "lgbm_flagged", "OR@1%_flagged", "OR@5%_flagged",
          "stacked_flagged", "stacked_fpr"]].to_string(index=False))
