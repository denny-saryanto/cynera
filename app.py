from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from typing import Dict, List, Optional
import uuid
import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
LOG_DIR = BASE_DIR / "logs"
STATIC_DIR = BASE_DIR / "static"
LOG_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

PARQUET_PATH = MODEL_DIR / "cynera.parquet"
JOBLIB_PATH = MODEL_DIR / "cic_ids2017_rf_v2.joblib"
ALERT_LOG_PATH = LOG_DIR / "cynera_alerts.json"
LOG_LOCK = threading.Lock()

if not PARQUET_PATH.exists():
    raise FileNotFoundError(f"File parquet tidak ditemukan: {PARQUET_PATH}")

df_parquet = pd.read_parquet(PARQUET_PATH)
df_parquet.columns = df_parquet.columns.str.strip()

artifact = joblib.load(JOBLIB_PATH) if JOBLIB_PATH.exists() else None
pipeline_biner = artifact["pipeline"] if artifact else None
pipeline_jenis = artifact["attack_type_pipeline"] if artifact else None
THRESHOLD: float = float(artifact["threshold"]) if artifact else 0.5
NEG_TO_NAN_COLS: List[str] = (
    artifact.get("time_columns_negative_to_nan", []) if artifact else []
)
FEATURE_COLUMNS: List[str] = (
    artifact["feature_columns"]
    if artifact
    else [c for c in df_parquet.select_dtypes(include=np.number).columns if c != "Label"]
)

explainer = shap.TreeExplainer(pipeline_biner.named_steps["model"]) if artifact else None

MITRE = {
    "FTP-Patator": ("T1110", "Brute Force"),
    "SSH-Patator": ("T1110", "Brute Force"),
    "PortScan": ("T1046", "Network Service Discovery"),
}

app = FastAPI(title="Cynera AI Inference API", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class FlowRequest(BaseModel):
    features: Dict[str, Optional[float]]
    source_ip: Optional[str] = "0.0.0.0"
    dest_ip: Optional[str] = "0.0.0.0"
    explain: bool = True
    top_n: int = 5
    write_alert_log: bool = True


def preprocess_single(raw_features: Dict[str, Optional[float]]) -> pd.DataFrame:
    row = {col: raw_features.get(col, np.nan) for col in FEATURE_COLUMNS}
    df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    df = df.replace([np.inf, -np.inf], np.nan)
    cols_to_mask = [c for c in NEG_TO_NAN_COLS if c in df.columns]
    if cols_to_mask:
        df[cols_to_mask] = df[cols_to_mask].mask(df[cols_to_mask] < 0)
    return df


def compute_shap_top_features(X: pd.DataFrame, top_n: int) -> List[dict]:
    if explainer is None:
        return []
    Xi = pd.DataFrame(
        pipeline_biner.named_steps["imputer"].transform(X),
        columns=FEATURE_COLUMNS,
        index=X.index,
    )
    sv = explainer.shap_values(Xi)
    if isinstance(sv, list):
        sv = sv[1]
    elif sv.ndim == 3:
        sv = sv[:, :, 1]
    urut = np.argsort(np.abs(sv[0]))[::-1][:top_n]
    return [
        {
            "feature": FEATURE_COLUMNS[i],
            "value": None if pd.isna(X.iloc[0, i]) else float(X.iloc[0, i]),
            "shap": round(float(sv[0, i]), 4),
        }
        for i in urut
    ]


def map_severity(score: float, is_attack: bool) -> str:
    if not is_attack:
        return "low"
    if score >= 0.90:
        return "critical"
    if score >= 0.75:
        return "high"
    return "medium"


def append_alert_log(alert_payload: dict) -> None:
    line = json.dumps(alert_payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    with LOG_LOCK:
        last_err: Optional[Exception] = None
        for attempt in range(5):
            try:
                with ALERT_LOG_PATH.open("a", encoding="utf-8") as f:
                    f.write(line)
                    f.flush()
                return
            except PermissionError as err:
                last_err = err
                time.sleep(0.05 * (attempt + 1))
        if last_err:
            raise last_err


@app.get("/")
def health_check():
    return {
        "status": "ok",
        "parquet_loaded": PARQUET_PATH.name,
        "rows": int(len(df_parquet)),
        "model_joblib_loaded": artifact is not None,
        "num_features": len(FEATURE_COLUMNS),
        "threshold": THRESHOLD,
        "alert_log_path": str(ALERT_LOG_PATH),
    }


@app.get("/features")
def get_features():
    return {"feature_columns": FEATURE_COLUMNS}


@app.post("/predict")
def predict(req: FlowRequest):
    if pipeline_biner is None or pipeline_jenis is None:
        raise HTTPException(
            status_code=503,
            detail="Model joblib belum ada di folder model/. Export cic_ids2017_rf_v2.joblib dulu.",
        )
    try:
        t0 = time.perf_counter()
        X = preprocess_single(req.features)
        skor = float(pipeline_biner.predict_proba(X)[0, 1])
        is_attack = skor >= THRESHOLD

        if is_attack:
            jenis = str(pipeline_jenis.predict(X)[0])
            prediction = "ATTACK"
            mitre_tuple = MITRE.get(jenis, ("", ""))
            mitre_info = {
                "technique_id": mitre_tuple[0],
                "technique_name": mitre_tuple[1],
            }
        else:
            jenis = None
            prediction = "BENIGN"
            mitre_info = None

        top_features = compute_shap_top_features(X, req.top_n) if req.explain else []
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        alert = {
            "alert_id": str(uuid.uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source": "cynera-ai",
            "rule_id": "100501",
            "prediction": prediction,
            "attack_type": jenis,
            "severity": map_severity(skor, is_attack),
            "threat_score": round(skor, 4),
            "threshold": THRESHOLD,
            "src_ip": req.source_ip,
            "dst_ip": req.dest_ip,
            "agent": {
                "id": "001",
                "name": "windows-cynera",
                "ip": "192.168.1.186",
            },
            "mitre_attack": mitre_info,
            "inference_time_ms": inference_ms,
            "explanation": {"top_features": top_features},
        }

        if is_attack and req.write_alert_log:
            append_alert_log(alert)

        return {
            "prediction": prediction,
            "attack_type": jenis,
            "threat_score": round(skor, 4),
            "threshold": THRESHOLD,
            "inference_time_ms": inference_ms,
            "mitre_attack": mitre_info,
            "explanation": {"top_features": top_features},
            "alert": alert,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/ui")
def serve_ui():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="File static/index.html belum dibuat.")
    return FileResponse(index_file)


@app.get("/sample")
def get_sample(label: Optional[str] = None):
    subset = df_parquet
    if label and "Label" in df_parquet.columns:
        filtered = df_parquet[df_parquet["Label"].astype(str).str.strip().str.lower() == label.lower()]
        if not filtered.empty:
            subset = filtered

    row = subset.sample(1).iloc[0]
    label_asli = str(row["Label"]).strip() if "Label" in row else "Unknown"

    features = {}
    for col in FEATURE_COLUMNS:
        val = row.get(col, None)
        if pd.isna(val):
            features[col] = None
        elif isinstance(val, (np.integer, int)):
            features[col] = int(val)
        elif isinstance(val, (np.floating, float)):
            features[col] = None if np.isinf(val) else float(val)
        else:
            features[col] = val.item() if hasattr(val, "item") else val

    return {"label_asli": label_asli, "features": features}


@app.get("/alerts")
def get_recent_alerts(limit: int = 20):
    if not ALERT_LOG_PATH.exists():
        return {"alerts": []}
    lines = ALERT_LOG_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()
    recent = []
    for line in reversed(lines):
        raw = line.strip()
        if not raw:
            continue
        try:
            recent.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
        if len(recent) >= limit:
            break
    return {"alerts": recent}