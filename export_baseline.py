from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

df = pd.read_parquet("model/cynera.parquet")
df.columns = df.columns.str.strip()

feature_cols = [c for c in df.select_dtypes(include=np.number).columns if c != "Label"]
X = df[feature_cols].replace([np.inf, -np.inf], np.nan)
y_bin = (df["Label"].astype(str).str.strip() != "Benign").astype(int)

X_tr, _, y_tr, _ = train_test_split(X, y_bin, test_size=0.2, stratify=y_bin, random_state=42)

pipe_bin = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)),
]).fit(X_tr, y_tr)

mask_atk = df["Label"].astype(str).str.strip() != "Benign"
pipe_jenis = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)),
]).fit(X.loc[mask_atk], df.loc[mask_atk, "Label"].astype(str).str.strip())

joblib.dump(
    {
        "pipeline": pipe_bin,
        "attack_type_pipeline": pipe_jenis,
        "feature_columns": feature_cols,
        "threshold": 0.5,
        "time_columns_negative_to_nan": [],
    },
    Path("model/cic_ids2017_rf_v2.joblib"),
    compress=3,
)
print("Export selesai.")