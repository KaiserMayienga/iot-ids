"""Cleaning, feature selection and leak-aware splitting for ToN-IoT network data."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

DATA_PATH = Path("data/Train_Test_Network.csv")
TARGET_MULTI = "type"
TARGET_BIN = "label"
CAT_COLS = ["proto", "service", "conn_state"]
NUM_COLS = ["duration", "src_bytes", "dst_bytes", "missed_bytes",
            "src_pkts", "src_ip_bytes", "dst_pkts", "dst_ip_bytes"]
SEED = 42


def load_clean(path=DATA_PATH, use_dst_port=False):
    """Load, keep only compact flow features, drop duplicates. Returns (df, feature_list)."""
    df = pd.read_csv(path, low_memory=False)
    feats = CAT_COLS + NUM_COLS + (["dst_port"] if use_dst_port else [])
    df = df[feats + [TARGET_MULTI, TARGET_BIN]].copy()
    for c in CAT_COLS:
        df[c] = df[c].astype(str)
    for c in NUM_COLS + (["dst_port"] if use_dst_port else []):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"rows: {n0} -> {len(df)} after dropping {n0 - len(df)} duplicates")
    return df, feats


def split(df, test_size=0.2):
    """Stratified train/test split on the multiclass target."""
    return train_test_split(df, test_size=test_size, stratify=df[TARGET_MULTI],
                            random_state=SEED)


def fit_encoder(train_df):
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    enc.fit(train_df[CAT_COLS])
    return enc


def to_matrix(df, feats, enc):
    X = df[feats].copy()
    X[CAT_COLS] = enc.transform(df[CAT_COLS])
    return X
