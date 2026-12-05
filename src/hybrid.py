"""Hybrid detectors: LightGBM + benign-only autoencoder (OR-rule, stacking, cascade)."""
import os
import numpy as np, pandas as pd, torch, torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.model_selection import KFold
from src.preprocess import load_clean, split, fit_encoder, to_matrix, TARGET_MULTI
from src.features_nn import build_design

torch.set_num_threads(2); np.random.seed(42)
os.makedirs("results", exist_ok=True)

# ---- Cost weights set by Caesar (OT-first view, 1-5: how bad is it to miss each attack)
W = {"backdoor": 5, "ransomware": 5, "mitm": 5, "ddos": 5, "password": 5,
     "dos": 4, "injection": 4, "scanning": 3, "xss": 3}
FA_COST = 1.0   # one false alarm costs the same as missing a weight-1 attack
PREV = 0.01     # assumed share of attack flows in real traffic (stress case)

df, feats = load_clean()
train, test = split(df)
y_tr, y_te = train[TARGET_MULTI].values, test[TARGET_MULTI].values
attacks = sorted(W)
normal = y_te == "normal"
n_a = {a: int((y_te == a).sum()) for a in attacks}
n_att = sum(n_a.values())
norm_idx = np.where(y_tr == "normal")[0]
att_idx = np.where(y_tr != "normal")[0]

# ---------- autoencoders, cross-fitted on normal training flows only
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

aes, ae_tr = [], np.zeros(len(train))
for k, (fit_i, hold_i) in enumerate(KFold(3, shuffle=True, random_state=42).split(norm_idx)):
    ae = train_ae(Xtr_nn[norm_idx[fit_i]], seed=k)
    aes.append(ae)
    ae_tr[norm_idx[hold_i]] = recon_err(ae, Xtr_nn[norm_idx[hold_i]])   # out-of-fold
    print(f"autoencoder fold {k+1}/3 done", flush=True)
ae_tr[att_idx] = np.mean([recon_err(a, Xtr_nn[att_idx]) for a in aes], 0)
ae_te = np.mean([recon_err(a, Xte_nn) for a in aes], 0)
thr1 = np.quantile(ae_tr[norm_idx], 0.99)
thr5 = np.quantile(ae_tr[norm_idx], 0.95)

# ---------- LightGBM, plain and stacked
def lgbm():
    return LGBMClassifier(n_estimators=100, num_leaves=15, learning_rate=0.15, max_bin=63,
                          class_weight="balanced", n_jobs=2, random_state=42, verbose=-1)

enc = fit_encoder(train)
Xtr_t, Xte_t = to_matrix(train, feats, enc), to_matrix(test, feats, enc)
base = lgbm().fit(Xtr_t, y_tr)
p_base = base.predict(Xte_t)
Xtr_s, Xte_s = Xtr_t.copy(), Xte_t.copy()
Xtr_s["ae_err"], Xte_s["ae_err"] = ae_tr, ae_te
stack = lgbm().fit(Xtr_s, y_tr)
p_stack = stack.predict(Xte_s)

# ---------- overall evaluation (binary view: alert = anything not "normal")
def summarize(alert, name):
    row = {"detector": name, "fpr": alert[normal].mean(), "attack_recall": alert[~normal].mean()}
    for a in attacks:
        row[a] = alert[y_te == a].mean()
    row["cost_weighted_recall"] = sum(W[a] * row[a] for a in attacks) / sum(W.values())
    miss_cost = sum(W[a] * (1 - row[a]) * n_a[a] for a in attacks)
    fp = float(alert[normal].sum())
    row["cost_per_1000_test_mix"] = (miss_cost + FA_COST * fp) / len(y_te) * 1000
    per_attack_miss = sum((n_a[a] / n_att) * W[a] * (1 - row[a]) for a in attacks)
    row["cost_per_1000_at_1pct_attacks"] = (PREV * per_attack_miss
                                            + (1 - PREV) * row["fpr"] * FA_COST) * 1000
    return row

lg_alert, st_alert = p_base != "normal", p_stack != "normal"
ae1, ae5 = ae_te > thr1, ae_te > thr5
overall = pd.DataFrame([
    summarize(lg_alert, "lgbm"),
    summarize(ae1, "autoencoder@1%"), summarize(ae5, "autoencoder@5%"),
    summarize(lg_alert | ae1, "OR lgbm + AE@1%"), summarize(lg_alert | ae5, "OR lgbm + AE@5%"),
    summarize(st_alert, "stacked (AE error as feature)"),
]).round(4)
overall.to_csv("results/hybrid_overall.csv", index=False)
print("\n=== overall (test split) ===")
print(overall.to_string(index=False))

# ---------- cascade: AE screens, LightGBM only runs on flows above t_low
casc = []
for q in (0.01, 0.05, 0.10):
    t_low = np.quantile(ae_tr[att_idx], q)      # q = share of training attacks allowed to be skipped
    passed = ae_te >= t_low
    alert = passed & lg_alert
    casc.append({"allowed_attack_skip": q, "share_sent_to_lgbm": round(passed.mean(), 4),
                 "share_skipped": round(1 - passed.mean(), 4),
                 "fpr": round(alert[normal].mean(), 4),
                 "attack_recall": round(alert[~normal].mean(), 4)})
casc = pd.DataFrame(casc)
casc.to_csv("results/hybrid_cascade.csv", index=False)
print("\n=== cascade ===")
print(casc.to_string(index=False))

# ---------- held-out attack test for plain LightGBM, OR-rule and stacking
rows = []
for a in attacks:
    sub = np.where(y_tr != a)[0]
    enc_a = fit_encoder(train.iloc[sub])
    Xs = to_matrix(train.iloc[sub], feats, enc_a); Xs["ae_err"] = ae_tr[sub]
    m_plain = lgbm().fit(Xs.drop(columns="ae_err"), y_tr[sub])
    m_stack = lgbm().fit(Xs, y_tr[sub])
    ev = np.where((y_te == a) | normal)[0]
    Xe = to_matrix(test.iloc[ev], feats, enc_a)
    Xe_s = Xe.copy(); Xe_s["ae_err"] = ae_te[ev]
    pa, ps = m_plain.predict(Xe) != "normal", m_stack.predict(Xe_s) != "normal"
    hit, nrm = (y_te[ev] == a), (y_te[ev] == "normal")
    sets = {"lgbm": pa, "OR@1%": pa | (ae_te[ev] > thr1), "OR@5%": pa | (ae_te[ev] > thr5),
            "stacked": ps}
    row = {"heldout_attack": a, "n_test": int(hit.sum())}
    for k, v in sets.items():
        row[f"{k}_flagged"] = v[hit].mean()
        row[f"{k}_fpr"] = v[nrm].mean()
    rows.append(row); print(f"  held out {a} done", flush=True)
ho = pd.DataFrame(rows).round(4)
ho.to_csv("results/hybrid_heldout.csv", index=False)
print("\n=== held-out attack: share flagged (and FPR on normal) ===")
print(ho.to_string(index=False))
print("\nsaved results/hybrid_overall.csv, hybrid_cascade.csv, hybrid_heldout.csv")
