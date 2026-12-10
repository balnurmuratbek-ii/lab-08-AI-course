from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lab08_core import ShopParams, check_bellman_backup, check_q_learning, evaluate_policy, run_value_iteration
from shop_rl.cli import main
from shop_rl.rl import bellman_backup, choose_action, q_update
from shop_rl.storage import CheckpointError, load_checkpoint, save_checkpoint


def test_core_self_checks() -> None:
    check_bellman_backup(bellman_backup)
    check_q_learning(choose_action, q_update)


def test_value_iteration_converges_and_beats_zero_order() -> None:
    params = ShopParams(order_fee=1.5)
    res = run_value_iteration(params, 0.95, bellman_backup)
    opt_val = evaluate_policy(params, res.policy, 0.95)
    never_order = np.zeros(params.n_states, dtype=int)
    zero_val = evaluate_policy(params, never_order, 0.95)
    assert float(np.mean(opt_val)) > float(np.mean(zero_val))


def test_train_resume_and_evaluate_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ckpt = tmp_path / "agent.json"
    rc1 = main(["train", "--checkpoint", str(ckpt), "--days", "500", "--fee", "2.0", "--seed", "7"])
    assert rc1 == 0
    assert ckpt.exists()

    loaded1 = load_checkpoint(ckpt)
    assert loaded1["days_trained"] == 500
    assert loaded1["params"].order_fee == 2.0

    rc2 = main(["resume", "--checkpoint", str(ckpt), "--days", "300"])
    assert rc2 == 0
    loaded2 = load_checkpoint(ckpt)
    assert loaded2["days_trained"] == 800

    rc3 = main(["evaluate", "--checkpoint", str(ckpt)])
    assert rc3 == 0
    out = capsys.readouterr().out
    assert "Days trained: 800" in out
    assert "Value Iteration optimal value" in out


def test_resume_matches_uninterrupted_training(tmp_path: Path) -> None:
    ckpt_split = tmp_path / "split.json"
    ckpt_full = tmp_path / "full.json"

    assert main(["train", "--checkpoint", str(ckpt_split), "--days", "400", "--seed", "11"]) == 0
    assert main(["resume", "--checkpoint", str(ckpt_split), "--days", "600"]) == 0
    assert main(["train", "--checkpoint", str(ckpt_full), "--days", "1000", "--seed", "11"]) == 0

    s_split = load_checkpoint(ckpt_split)
    s_full = load_checkpoint(ckpt_full)
    assert np.allclose(s_split["q_table"], s_full["q_table"])


def test_missing_checkpoint_returns_nonzero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = tmp_path / "does_not_exist.json"
    rc = main(["resume", "--checkpoint", str(missing), "--days", "100"])
    assert rc == 1
    assert "Checkpoint not found" in capsys.readouterr().err


def test_corrupted_json_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(CheckpointError, match="Corrupted checkpoint JSON"):
        load_checkpoint(bad)


def test_checksum_tampering_rejected(tmp_path: Path) -> None:
    ckpt = tmp_path / "tamper.json"
    assert main(["train", "--checkpoint", str(ckpt), "--days", "100", "--seed", "1"]) == 0
    raw = json.loads(ckpt.read_text(encoding="utf-8"))
    raw["data"]["days_trained"] = 999999
    ckpt.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(CheckpointError, match="checksum mismatch"):
        load_checkpoint(ckpt)


def test_wrong_schema_version_rejected(tmp_path: Path) -> None:
    ckpt = tmp_path / "schema.json"
    assert main(["train", "--checkpoint", str(ckpt), "--days", "100", "--seed", "1"]) == 0
    raw = json.loads(ckpt.read_text(encoding="utf-8"))
    raw["data"]["schema_version"] = 99
    # Recompute valid checksum to isolate schema_version check
    from shop_rl.storage import _compute_checksum
    raw["checksum"] = _compute_checksum(raw["data"])
    ckpt.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(CheckpointError, match="Unsupported checkpoint schema_version"):
        load_checkpoint(ckpt)


def test_negative_days_rejected(tmp_path: Path) -> None:
    ckpt = tmp_path / "neg.json"
    rc = main(["train", "--checkpoint", str(ckpt), "--days", "-5"])
    assert rc == 2
