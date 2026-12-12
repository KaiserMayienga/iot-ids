"""Live demo: replay flows through LightGBM + autoencoder safety net and print alerts."""
import argparse, os, time
import joblib, numpy as np, pandas as pd, torch, torch.nn as nn
from lightgbm import LGBMClassifier
from src.preprocess import (load_clean, split, fit_encoder, to_matrix,
                            TARGET_MULTI, CAT_COLS, NUM_COLS)

BUNDLE = "models/demo_bundle.joblib"
torch.set_num_threads(1)

def numeric(f):
    return np.log1p(f[NUM_COLS].astype(float).clip(lower=0)).values

def design(f, mu, sd, cat_ref):
    cat = (pd.get_dummies(f[CAT_COLS], dtype=float)
           .reindex(columns=cat_ref, fill_value=0.0).values)
    return np.hstack([(numeric(f) - mu) / sd, cat]).astype(np.float32)

def make_ae(d):
    return nn.Sequential(nn.Linear(d, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU(),
                         nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, d))

def build_bundle(unseen=None, path=BUNDLE):
    print("first run: training detectors (1-2 min)...", flush=True)
    df, feats = load_clean()
    train, _ = split(df)
    if unseen:
        train = train[train[TARGET_MULTI] != unseen]
    enc = fit_encoder(train)
    lg = LGBMClassifier(n_estimators=100, num_leaves=15, learning_rate=0.15, max_bin=63,
                        class_weight="balanced", n_jobs=2, random_state=42, verbose=-1)
    lg.fit(to_matrix(train, feats, enc), train[TARGET_MULTI])
    norm = train[train[TARGET_MULTI] == "normal"]
    fit_p = norm.sample(frac=0.9, random_state=42)
    val_p = norm.drop(fit_p.index)
    mu, sd = numeric(fit_p).mean(0), numeric(fit_p).std(0) + 1e-6
    cat_ref = pd.get_dummies(train[CAT_COLS], dtype=float).columns
    Xf = torch.from_numpy(design(fit_p, mu, sd, cat_ref))
    Xv = torch.from_numpy(design(val_p, mu, sd, cat_ref))
    torch.manual_seed(42)
    ae = make_ae(Xf.shape[1])
    opt = torch.optim.Adam(ae.parameters(), lr=2e-3)
    for _ in range(60):
        perm = torch.randperm(len(Xf))
        for s in range(0, len(Xf), 256):
            b = Xf[perm[s:s + 256]]
            opt.zero_grad(); ((ae(b) - b) ** 2).mean().backward(); opt.step()
    with torch.no_grad():
        ev = ((ae(Xv) - Xv) ** 2).mean(1).numpy()
    bundle = {"lg": lg, "enc": enc, "ae": ae.state_dict(), "d": Xf.shape[1],
              "mu": mu, "sd": sd, "cat_ref": cat_ref,
              "thr": {"low": float(np.quantile(ev, 0.99)), "high": float(np.quantile(ev, 0.95))}}
    os.makedirs("models", exist_ok=True)
    joblib.dump(bundle, path)
    return bundle

ap = argparse.ArgumentParser()
ap.add_argument("--dial", choices=["off", "low", "high"], default="low")
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--delay", type=float, default=0.2)
ap.add_argument("--attack-share", type=float, default=0.2)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--unseen", default=None,
                choices=["backdoor", "ddos", "dos", "injection", "mitm", "password",
                         "ransomware", "scanning", "xss"])
args = ap.parse_args()

BPATH = BUNDLE if not args.unseen else f"models/demo_bundle_no_{args.unseen}.joblib"
B = joblib.load(BPATH) if os.path.exists(BPATH) else build_bundle(args.unseen, BPATH)
lg, enc = B["lg"], B["enc"]
ae = make_ae(B["d"]); ae.load_state_dict(B["ae"]); ae.eval()
df, feats = load_clean()
_, test = split(df)
att = (test[test[TARGET_MULTI] == args.unseen] if args.unseen
       else test[test[TARGET_MULTI] != "normal"])
nrm = test[test[TARGET_MULTI] == "normal"]
n_att = int(args.n * args.attack_share)
flows = pd.concat([att.sample(n_att, random_state=args.seed),
                   nrm.sample(args.n - n_att, random_state=args.seed)])
flows = flows.sample(frac=1, random_state=args.seed)
Xl = to_matrix(flows, feats, enc).values.astype(np.float64)
Xn = design(flows, B["mu"], B["sd"], B["cat_ref"])
thr = B["thr"].get(args.dial)
classes = lg.classes_
RED, YEL, GRN, DIM, END = "\033[91m", "\033[93m", "\033[92m", "\033[90m", "\033[0m"
print(f"\nAutoencoder dial: {args.dial}" +
      (f" (threshold {thr:.4f})" if thr else " (supervised model only)"))
print(f"Replaying {args.n} recorded flows, about {int(args.attack_share * 100)}% attacks\n")
tp = fn = fp = tn = 0
lat = []
for k, true in enumerate(flows[TARGET_MULTI].values):
    t0 = time.perf_counter()
    pred = classes[int(np.argmax(lg.booster_.predict(Xl[k:k + 1])))]
    with torch.no_grad():
        x = torch.from_numpy(Xn[k:k + 1])
        err = float(((ae(x) - x) ** 2).mean())
    by_lg = pred != "normal"
    by_ae = thr is not None and err > thr
    alert = by_lg or by_ae
    lat.append((time.perf_counter() - t0) * 1000)
    why = "classifier" if by_lg else "autoencoder"
    if true != "normal" and alert:
        tp += 1; col, tag = GRN, "CAUGHT"
    elif true != "normal":
        fn += 1; col, tag = RED, "MISSED"
    elif alert:
        fp += 1; col, tag = YEL, "FALSE ALARM"
    else:
        tn += 1; col, tag = DIM, "ok"
    shown = f"ALERT ({why}: {pred if by_lg else 'unusual flow'})" if alert else "pass"
    print(f"{col}[{k + 1:>3}] true={true:<11} {shown:<38} {tag}{END}")
    time.sleep(args.delay)
print(f"\nCaught {tp}/{tp + fn} attacks | missed {fn} | false alarms {fp}/{fp + tn} normal flows")
print(f"Mean decision time {np.mean(lat):.2f} ms per flow (1 CPU thread, includes Python overhead)")
