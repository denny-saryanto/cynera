from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List
import uuid
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
LOG_PATH = BASE_DIR / "logs" / "soar_executions.json"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

WHITELIST_IPS = {"127.0.0.1", "10.0.0.1", "192.168.1.1"}
PENDING_APPROVALS: Dict[str, dict] = {}
EXECUTED_ACTIONS: Dict[str, dict] = {}


class WazuhAlertEnvelope(BaseModel):
    rule: Dict[str, Any] = {}
    agent: Dict[str, Any] = {}
    data: Dict[str, Any] = {}


app = FastAPI(title="Cynera SOAR Webhook", version="1.0.0")


def append_soar_log(record: dict) -> None:
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def decide_playbook(severity: str, score: float, src_ip: str) -> Dict[str, Any]:
    if src_ip in WHITELIST_IPS:
        return {"tier": "whitelisted", "action": "allow_and_audit", "requires_hitl": False, "reversible": False}
    if severity == "critical" or score >= 0.90:
        return {"tier": "tier_3_critical", "action": "block_ip_and_isolate_host", "requires_hitl": True, "reversible": True}
    if severity == "high" or score >= 0.75:
        return {"tier": "tier_2_high", "action": "rate_limit_and_block_ip", "requires_hitl": False, "reversible": True}
    return {"tier": "tier_1_medium", "action": "notify_soc_and_monitor", "requires_hitl": False, "reversible": False}


@app.post("/webhook/wazuh")
def receive_alert(envelope: WazuhAlertEnvelope):
    payload = envelope.data if envelope.data else envelope.model_dump()
    alert_id = payload.get("alert_id") or str(uuid.uuid4())
    severity = str(payload.get("severity", "medium")).lower()
    score = float(payload.get("threat_score", 0.0))
    src_ip = str(payload.get("src_ip", "0.0.0.0"))

    plan = decide_playbook(severity, score, src_ip)
    action_id = str(uuid.uuid4())
    status = "pending_approval" if plan["requires_hitl"] else "executed"

    record = {
        "action_id": action_id,
        "alert_id": alert_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "src_ip": src_ip,
        "severity": severity,
        "threat_score": score,
        "playbook": plan,
        "status": status,
        "rolled_back": False,
    }

    if plan["requires_hitl"]:
        PENDING_APPROVALS[action_id] = record
    else:
        EXECUTED_ACTIONS[action_id] = record

    append_soar_log(record)
    return record


@app.post("/approvals/{action_id}/approve")
def approve_action(action_id: str, analyst: str = "soc_analyst"):
    rec = PENDING_APPROVALS.pop(action_id, None)
    if not rec:
        raise HTTPException(status_code=404, detail="Action tidak ditemukan di antrean HITL")
    rec["status"] = "executed"
    rec["approved_by"] = analyst
    rec["approved_at"] = datetime.now(timezone.utc).isoformat()
    EXECUTED_ACTIONS[action_id] = rec
    append_soar_log(rec)
    return rec


@app.post("/actions/{action_id}/rollback")
def rollback_action(action_id: str, reason: str = "false_positive"):
    rec = EXECUTED_ACTIONS.get(action_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Action tidak ditemukan")
    if not rec["playbook"].get("reversible"):
        raise HTTPException(status_code=400, detail="Tindakan ini tidak dapat di-rollback")
    rec["status"] = "rolled_back"
    rec["rolled_back"] = True
    rec["rollback_reason"] = reason
    rec["rolled_back_at"] = datetime.now(timezone.utc).isoformat()
    append_soar_log(rec)
    return rec