from __future__ import annotations
import os, sys
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
import hashlib, json, os, tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any
import numpy as np
from lab08_core import ShopParams

SCHEMA_VERSION = 1

class CheckpointError(Exception):
    pass

def _canonical_hash(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()

def save_checkpoint(path: str | Path, *, params: ShopParams, gamma: float, seed: int, alpha: float, alpha_half_life: float, epsilon: float, days_trained: int, current_stock: int, q_table: np.ndarray, rng_state: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    p_dict = asdict(params)
    p_dict["demand_probs"] = list(params.demand_probs)
    body = {
        "schema_version": SCHEMA_VERSION,
        "params": p_dict,
        "gamma": float(gamma),
        "seed": int(seed),
        "alpha": float(alpha),
        "alpha_half_life": float(alpha_half_life),
        "epsilon": float(epsilon),
        "days_trained": int(days_trained),
        "current_stock": int(current_stock),
        "q_table": np.where(np.isfinite(q_table), q_table, None).tolist(),
        "rng_state": rng_state,
    }
    envelope = {"checksum": _canonical_hash(body), "data": body}
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_ckpt_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(envelope, f, indent=2)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

def load_checkpoint(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    if not target.exists():
        raise CheckpointError(f"Checkpoint not found: {target}")
    try:
        envelope = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"Corrupted checkpoint JSON: {exc}") from exc
    if not isinstance(envelope, dict) or "checksum" not in envelope or "data" not in envelope:
        raise CheckpointError("Invalid checkpoint structure")
    body = envelope["data"]
    if _canonical_hash(body) != envelope["checksum"]:
        raise CheckpointError("Checkpoint checksum mismatch")
    if body.get("schema_version") != SCHEMA_VERSION:
        raise CheckpointError(f"Unsupported schema_version: {body.get('schema_version')}")
    p_raw = dict(body["params"])
    p_raw["demand_probs"] = tuple(p_raw["demand_probs"])
    params = ShopParams(**p_raw)
    q_arr = np.array([[-np.inf if v is None else float(v) for v in row] for row in body["q_table"]], dtype=np.float64)
    return {
        "params": params,
        "gamma": float(body["gamma"]),
        "seed": int(body["seed"]),
        "alpha": float(body["alpha"]),
        "alpha_half_life": float(body["alpha_half_life"]),
        "epsilon": float(body["epsilon"]),
        "days_trained": int(body["days_trained"]),
        "current_stock": int(body.get("current_stock", params.start_stock)),
        "q_table": q_arr,
        "rng_state": body["rng_state"],
    }
