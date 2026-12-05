"""Small MLP -> ONNX (fp32) -> INT8 dynamic quantization, evaluated like the LightGBM models."""
import json, os, statistics, time
import numpy as np, pandas as pd, torch, torch.nn as nn
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from sklearn.metrics import f1_score, classification_report
from src.preprocess import load_clean, split, TARGET_MULTI, CAT_COLS, NUM_COLS

torch.set_num_threads(2); torch.manual_seed(42); np.random.seed(42)
os.makedirs("models", exist_ok=True); os.makedirs("results", exist_ok=True)

df, feats = load_clean()
train, test = split(df)

# ---- features: log1p + standardize numerics, one-hot categoricals (fit on train only)
def numeric(frame):
    return np.log1p(frame[NUM_COLS].astype(float).clip(lower=0)).values
mu, sd = numeric(train).mean(0), numeric(train).std(0) + 1e-6
cat_ref = pd.get_dummies(train[CAT_COLS], dtype=float).columns

def design(frame):
    num = (numeric(frame) - mu) / sd
    cat = pd.get_dummies(frame[CAT_COLS], dtype=float).reindex(columns=cat_ref, fill_value=0.0).values
    return np.hstack([num, cat]).astype(np.float32)

classes = sorted(train[TARGET_MULTI].unique())
cidx = {c: i for i, c in enumerate(classes)}
Xtr, Xte = design(train), design(test)
ytr = train[TARGET_MULTI].map(cidx).values
yte = test[TARGET_MULTI].map(cidx).values
print(f"input dim {Xtr.shape[1]}, classes {len(classes)}")

# ---- model
class MLP(nn.Module):
    def __init__(self, d, k, hidden=(128, 64)):
        super().__init__()
        dims = [d, *hidden, k]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
    def forward(self, x):
        for i, l in enumerate(self.layers):
            x = l(x)
            if i < len(self.layers) - 1:
                x = torch.relu(x)
        return x

class MatMulForm(nn.Module):
    """Same network written with matmul+add so ONNX dynamic quantization can handle it."""
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, x):
        n = len(self.m.layers)
        for i, l in enumerate(self.m.layers):
            x = torch.matmul(x, l.weight.t()) + l.bias
            if i < n - 1:
                x = torch.relu(x)
        return x

model = MLP(Xtr.shape[1], len(classes))
counts = np.bincount(ytr, minlength=len(classes))
w = torch.tensor(len(ytr) / (len(classes) * counts), dtype=torch.float32)
loss_fn = nn.CrossEntropyLoss(weight=w)
opt = torch.optim.Adam(model.parameters(), lr=2e-3)
Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)

EPOCHS, BS = 80, 512
t0 = time.time()
for ep in range(EPOCHS):
    model.train()
    perm = torch.randperm(len(Xt))
    total = 0.0
    for s in range(0, len(Xt), BS):
        b = perm[s:s + BS]
        opt.zero_grad()
        loss = loss_fn(model(Xt[b]), yt[b])
        loss.backward(); opt.step()
        total += loss.item() * len(b)
    if ep % 5 == 4 or ep == 0:
        print(f"epoch {ep+1}/{EPOCHS} loss {total/len(Xt):.4f}", flush=True)
train_s = time.time() - t0

# ---- export
fp32_path, int8_path = "models/mlp2_fp32.onnx", "models/mlp2_int8.onnx"
model.eval()
torch.onnx.export(MatMulForm(model).eval(), torch.zeros(1, Xtr.shape[1]), fp32_path,
                  input_names=["x"], output_names=["logits"],
                  dynamic_axes={"x": {0: "n"}, "logits": {0: "n"}},
                  opset_version=17, dynamo=False)
quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)

# ---- evaluate
def evaluate(path, name):
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    run = lambda x: sess.run(None, {"x": x})[0]
    pred = run(Xte).argmax(1)
    names = np.array(classes)[pred]; truth = np.array(classes)[yte]
    macro = f1_score(truth, names, average="macro")
    f1s = dict(zip(classes, f1_score(truth, names, average=None, labels=classes)))
    alert = names != "normal"; normal = truth == "normal"
    run(Xte[:1])
    reps = []
    for _ in range(7):
        t = time.perf_counter()
        for i in range(400):
            run(Xte[i:i+1])
        reps.append((time.perf_counter() - t) / 400 * 1000)
    t = time.perf_counter(); run(Xte)
    batch_us = (time.perf_counter() - t) / len(Xte) * 1e6
    out = {"name": name, "size_kb": round(os.path.getsize(path) / 1024, 1),
           "macro_f1": round(macro, 4), "mitm_f1": round(float(f1s["mitm"]), 4),
           "ransomware_f1": round(float(f1s["ransomware"]), 4),
           "fpr": round(float(alert[normal].mean()), 5),
           "attack_recall": round(float(alert[~normal].mean()), 5),
           "latency_ms_single": round(statistics.median(reps), 3),
           "latency_us_batch": round(batch_us, 2)}
    print(out, flush=True)
    return out

results = [evaluate(fp32_path, "mlp2_fp32"), evaluate(int8_path, "mlp2_int8")]
for r in results:
    r["train_s"] = round(train_s, 1)
json.dump(results, open("results/mlp2_results.json", "w"), indent=2)
print("saved results/mlp2_results.json")
