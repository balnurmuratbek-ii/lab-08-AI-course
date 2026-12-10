from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from lab08_core import ShopParams, legal_mask

SCHEMA_VERSION = 1


class CheckpointError(Exception):
    """Raised when a checkpoint file is missing, corrupted, or incompatible."""


def _compute_checksum(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def params_from_dict(data: dict[str, Any]) -> ShopParams:
    return ShopParams(
        max_stock=int(data["max_stock"]),
        max_order=int(data["max_order"]),
        unit_price=float(data["unit_price"]),
        unit_cost=float(data["unit_cost"]),
        order_fee=float(data["order_fee"]),
        holding_cost=float(data["holding_cost"]),
        waste_cost=float(data["waste_cost"]),
        spoilage_rate=float(data["spoilage_rate"]),
        demand_probs=tuple(float(p) for p in data["demand_probs"]),
    )


def save_checkpoint(
    path: Path | str,
    *,
    params: ShopParams,
    gamma: float,
    seed: int,
    alpha: float,
    alpha_half_life: float,
    epsilon: float,
    days_trained: int,
    q_table: NDArray[np.float64],
    rng_state: dict[str, Any],
) -> None:
    """Atomically write a versioned, checksum-verified JSON checkpoint."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    # Convert -inf to null so output is strict RFC 8259 JSON
    serialized_q = [
        [None if np.isneginf(val) else float(val) for val in row]
        for row in q_table
    ]

    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "params": asdict(params),
        "gamma": float(gamma),
        "seed": int(seed),
        "alpha": float(alpha),
        "alpha_half_life": float(alpha_half_life),
        "epsilon": float(epsilon),
        "days_trained": int(days_trained),
        "q_table": serialized_q,
        "rng_state": rng_state,
    }
    envelope = {
        "checksum": _compute_checksum(body),
        "data": body,
    }

    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_ckpt_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(envelope, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def load_checkpoint(path: Path | str) -> dict[str, Any]:
    """Load and validate a checkpoint, raising CheckpointError on any tampering or schema issue."""
    target = Path(path)
    if not target.exists():
        raise CheckpointError(f"Checkpoint not found: {target}")

    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"Corrupted checkpoint JSON: {exc}") from exc

    if not isinstance(raw, dict) or "checksum" not in raw or "data" not in raw:
        raise CheckpointError("Invalid checkpoint structure: missing checksum or data envelope")

    body = raw["data"]
    if not isinstance(body, dict):
        raise CheckpointError("Invalid checkpoint data section")

    expected_checksum = _compute_checksum(body)
    if raw["checksum"] != expected_checksum:
        raise CheckpointError("Checkpoint checksum mismatch: file was altered or corrupted")

    if body.get("schema_version") != SCHEMA_VERSION:
        raise CheckpointError(
            f"Unsupported checkpoint schema_version={body.get('schema_version')}, expected {SCHEMA_VERSION}"
        )

    try:
        params = params_from_dict(body["params"])
        mask = legal_mask(params)
        raw_q = body["q_table"]
        if len(raw_q) != mask.shape[0] or any(len(r) != mask.shape[1] for r in raw_q):
            raise CheckpointError("Q-table shape does not match ShopParams dimensions")

        q_table = np.full(mask.shape, -np.inf, dtype=np.float64)
        for s in range(mask.shape[0]):
            for a in range(mask.shape[1]):
                val = raw_q[s][a]
                if mask[s, a]:
                    if val is None or not np.isfinite(float(val)):
                        raise CheckpointError(f"Non-finite Q-value at legal entry ({s}, {a})")
                    q_table[s, a] = float(val)
                else:
                    if val is not None:
                        raise CheckpointError(f"Illegal entry ({s}, {a}) must be null in checkpoint")

        days_trained = int(body["days_trained"])
        if days_trained < 0:
            raise CheckpointError("days_trained cannot be negative")

        return {
            "params": params,
            "gamma": float(body["gamma"]),
            "seed": int(body["seed"]),
            "alpha": float(body["alpha"]),
            "alpha_half_life": float(body["alpha_half_life"]),
            "epsilon": float(body["epsilon"]),
            "days_trained": days_trained,
            "q_table": q_table,
            "rng_state": body["rng_state"],
        }
    except CheckpointError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise CheckpointError(f"Malformed checkpoint fields: {exc}") from exc
