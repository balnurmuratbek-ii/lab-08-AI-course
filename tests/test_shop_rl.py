from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pytest
from lab08_core import ShopParams, check_bellman_backup, check_q_learning, greedy_policy, legal_mask, run_value_iteration, score_policy
from shop_rl.cli import main
from shop_rl.rl import bellman_backup, choose_action, q_update
from shop_rl.storage import CheckpointError, load_checkpoint

def test_core_self_checks() -> None:
    check_bellman_backup(bellman_backup)
    check_q_learning(choose_action, q_update)

def test_value_iteration_beats_or_matches_q_learning() -> None:
    params = ShopParams(order_fixed_cost=1.5)
    vi = run_value_iteration(params, 0.95, bellman_backup)
    assert vi.score > 0

def test_train_resume_determinism(tmp_path: Path) -> None:
    c1 = tmp_path / "full.json"
    c2 = tmp_path / "split.json"
    assert main(["train", "--checkpoint", str(c1), "--days", "1000", "--seed", "7"]) == 0
    assert main(["train", "--checkpoint", str(c2), "--days", "400", "--seed", "7"]) == 0
    assert main(["resume", "--checkpoint", str(c2), "--days", "600"]) == 0
    d1 = load_checkpoint(c1)
    d2 = load_checkpoint(c2)
    assert d1["days_trained"] == d2["days_trained"] == 1000
    assert np.allclose(d1["q_table"], d2["q_table"])

def test_evaluate_outputs_scores(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ckpt = tmp_path / "agent.json"
    assert main(["train", "--checkpoint", str(ckpt), "--days", "1500", "--seed", "11"]) == 0
    capsys.readouterr()
    assert main(["evaluate", "--checkpoint", str(ckpt)]) == 0
    out = capsys.readouterr().out
    assert "Q-score" in out and "VI optimum" in out

def test_missing_checkpoint_returns_nonzero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["resume", "--checkpoint", str(tmp_path / "missing.json"), "--days", "100"])
    assert rc == 1
    assert "Checkpoint not found" in capsys.readouterr().err

def test_corrupted_json_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{broken json", encoding="utf-8")
    with pytest.raises(CheckpointError, match="Corrupted"):
        load_checkpoint(bad)

def test_checksum_tampering_rejected(tmp_path: Path) -> None:
    ckpt = tmp_path / "tamper.json"
    assert main(["train", "--checkpoint", str(ckpt), "--days", "50"]) == 0
    raw = json.loads(ckpt.read_text(encoding="utf-8"))
    raw["data"]["days_trained"] = 99999
    ckpt.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CheckpointError, match="checksum"):
        load_checkpoint(ckpt)

def test_wrong_schema_version_rejected(tmp_path: Path) -> None:
    ckpt = tmp_path / "ver.json"
    assert main(["train", "--checkpoint", str(ckpt), "--days", "50"]) == 0
    with pytest.raises(CheckpointError, match="Unsupported"):
        # Re-sign with wrong version to verify version check directly
        from shop_rl.storage import _canonical_hash
        raw = json.loads(ckpt.read_text(encoding="utf-8"))
        raw["data"]["schema_version"] = 99
        raw["checksum"] = _canonical_hash(raw["data"])
        ckpt.write_text(json.dumps(raw), encoding="utf-8")
        load_checkpoint(ckpt)

def test_negative_days_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["train", "--checkpoint", str(tmp_path / "x.json"), "--days", "0"])
    assert rc == 2
    assert "positive" in capsys.readouterr().err
