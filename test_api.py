import json
import math
from pathlib import Path
import pandas as pd
import requests
import numpy as np


API_URL = "http://127.0.0.1:8001"
PARQUET_PATH = Path(__file__).resolve().parent / "model" / "cynera.parquet"

def sanitize_record(d: dict) -> dict:
    """Ubah NaN / Inf / tipe NumPy menjadi tipe Python standar yang JSON-serializable."""
    clean = {}
    for k, v in d.items():
        if v is None or pd.isna(v):
            clean[k] = None
        elif isinstance(v, (np.integer, int)):
            clean[k] = int(v)
        elif isinstance(v, (np.floating, float)):
            clean[k] = None if (math.isnan(v) or math.isinf(v)) else float(v)
        elif isinstance(v, (np.bool_, bool)):
            clean[k] = bool(v)
        else:
            clean[k] = v.item() if hasattr(v, "item") else v
    return clean


def main():
    # 1. Cek health
    r = requests.get(f"{API_URL}/")
    print("=== HEALTH CHECK ===")
    print(json.dumps(r.json(), indent=2))

    # 2. Ambil daftar fitur yang diharapkan API
    feat_cols = requests.get(f"{API_URL}/features").json()["feature_columns"]

    # 3. Load test_replay.parquet dan ambil 1 sampel per Label
    df = pd.read_parquet(PARQUET_PATH)
    samples = []
    if "Label" in df.columns:
        for label, group in df.groupby("Label"):
            samples.append((label, group.iloc[0]))
    else:
        samples.append(("Unknown", df.iloc[0]))

    # 4. Kirim ke /predict
    print("\n=== TEST PREDIKSI ===")
    for label_asli, row in samples:
        payload = {
            "features": sanitize_record({c: row[c] for c in feat_cols if c in row}),
            "explain": True,
            "top_n": 5,
        }
        res = requests.post(f"{API_URL}/predict", json=payload)
        print(f"\n[Label Asli: {label_asli}] Status: {res.status_code}")
        print(json.dumps(res.json(), indent=2))


if __name__ == "__main__":
    main()