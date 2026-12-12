
## Reproduce

Requires Linux with Python 3.12 (tested on Ubuntu with `uv`).

```bash
git clone https://github.com/KaiserMayienga/iot-ids.git && cd iot-ids
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install pandas numpy scikit-learn lightgbm matplotlib seaborn shap onnx onnxruntime jupyter pyarrow
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
mkdir -p data models results
# Download Train_Test_datasets.zip from the UNSW ToN-IoT page, then:
#   unzip it and copy Train_Test_Network.csv into data/
```

Run from the repository root:

| Command | Output |
|---|---|
| `python -m src.train_baseline` (`--use-dst-port` for the ablation) | reference LightGBM, `results/baseline_*.json` |
| `python -m src.sweep_lgbm` | `results/lgbm_sweep.csv/.png` |
| `python -m src.latency_check` | `results/latency_check.txt` |
| `python -m src.train_mlp`, `python -m src.train_mlp_v2` | `results/mlp_results.json`, `results/mlp2_results.json` |
| `python -m src.generalization` | `results/generalization.csv` |
| `python -m src.explain` | confusion matrix, SHAP figures and CSVs |
| `python -m src.hybrid`, `python -m src.hybrid_stackfix` | `results/hybrid_*.csv` |
| `python -m src.demo --dial high --unseen password --n 60 --attack-share 0.3` | replay demo |

`src/preprocess.py` holds the shared cleaning and splitting code. The data and trained models are not
stored in the repository.

## Reference

Moustafa, N. "A new distributed architecture for evaluating AI-based security systems at the edge:
Network TON_IoT datasets." *Sustainable Cities and Society*, 2021.
