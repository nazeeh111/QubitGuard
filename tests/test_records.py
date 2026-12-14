"""Recompute teaching claims from original records and controlled simulations."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from qubitguard import __version__, server
from qubitguard.checkpoints import checked_checkpoint
from qubitguard.records import LIMIT, compare_replay, inspect_shot, read_shot


ROOT = Path(__file__).resolve().parents[1]
TOGGLE = ROOT / "docs/presentation/selected-toggle.json"


def test_original_records_stand_alone_without_relabeling_a_logical_failure():
    original, report = read_shot(TOGGLE)
    assert report["parity_checked"] and not report["replayed"]
    assert report["reported_checkpoint_sha256"] is None
    assert "legacy" in report["recorded_identity"]
    assert len(report["active_detectors"]) == 6
    assert report["recoveries"]["neural"]["changes_from_standard"] == 3
    assert report["recoveries"]["neural"]["logical_xor"] == 1
    assert not report["recoveries"]["standard"]["matches_truth"]
    assert report["recoveries"]["neural"]["matches_truth"]
    _, failure = read_shot(TOGGLE.with_name("selected-failure.json"))
    assert failure["parity_checked"]
    assert not any(row["matches_truth"] for row in failure["recoveries"].values())
    assert original["shot"]["predictions"]["actual"] == report["simulated_truth"]


@pytest.mark.parametrize("change", [
    lambda s: s.update(seed=True),
    lambda s: s["detectors"][0].update(event=0),
    lambda s: s["detectors"][0].update(id=False),
    lambda s: s["detectors"].pop(),
    lambda s: s["injected_errors"].pop(),
    lambda s: s["injected_errors"][0].update(logical=True),
    lambda s: s["predictions"].update(actual=0),
    lambda s: s["predictions"].update(standard=False),
    lambda s: s["corrections"]["standard"][0].update(a=99),
    lambda s: s["corrections"]["correlated"].pop(),
    lambda s: s["success"].update(neural=False),
    lambda s: s["certificate"].update(neural=1),
    lambda s: s["predictions"].update(logical_toggle=0),
    lambda s: s["model"].update(threshold=.99),
    lambda s: s["provenance"].update(checkpoint_sha256="0"*64),
])
def test_saved_assertions_cannot_override_parity_or_logical_evidence(change):
    record = json.loads(TOGGLE.read_bytes())
    change(record["shot"])
    with pytest.raises(ValueError):
        inspect_shot(record)


@pytest.mark.parametrize("value", [b'{"shot":{},"shot":{}}', b'{"shot":NaN}', b"{}", b"[]", b" "*(LIMIT+1)])
def test_bad_input_preserved(tmp_path, value):
    path = tmp_path / "shot.json"
    path.write_bytes(value)
    with pytest.raises(ValueError):
        read_shot(path)
    assert path.read_bytes() == value


def test_fresh_replay_checks_more_than_algebra_and_excludes_timing():
    with TestClient(server.app) as client:
        shot = client.post('/api/simulate', json={"seed": 75}).json()
        saved = deepcopy(shot)
        saved["latency_us"] = {}
        assert compare_replay(saved, shot)["replayed"]
        for key in ("checkpoint_sha256", "summary_sha256"):
            damaged = deepcopy(saved)
            damaged["provenance"][key] = "0"*64
            with pytest.raises(ValueError, match="provenance"):
                compare_replay(damaged, shot)
        saved["detectors"][0]["x"] += 1
        with pytest.raises(ValueError, match="detectors"):
            compare_replay(saved, shot)
        z = client.post('/api/simulate', json={"basis":"z"}).json()
        record = dict(schema="qubitguard.shot/v1", software_version=__version__, shot=z)
        assert inspect_shot(record)["recoveries"]["neural"] is None
        assert z["provenance"]["checkpoint_sha256"] is None
        with pytest.raises(ValueError, match="Unexpected neural"):
            z["predictions"]["neural"] = 0
            inspect_shot(record)
        for invalid in ({"seed":True}, {"seed":"75"}, {"distance":4}, {"variant":"direct"}):
            assert client.post('/api/simulate', json=invalid).status_code == 422


def test_live_pair_substitution_and_same_clock_cache_invalidation(tmp_path, monkeypatch):
    dest = tmp_path / "artifacts"
    dest.mkdir()
    monkeypatch.setattr(server, "ROOT", tmp_path)
    name = "d3_residual_s17"

    def copy(source):
        for ext in (".json", ".pt"):
            shutil.copyfile(ROOT / "artifacts" / (source + ext), dest / (name + ext))

    copy(name)
    path = dest / (name + ".pt")
    meta = path.with_suffix(".json")
    original = path.stat().st_mtime_ns
    with TestClient(server.app) as client:
        request = lambda: client.post("/api/simulate", json={"seed":75})
        assert request().json()["provenance"]["checkpoint_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        original_meta = meta.read_bytes()
        for change in (
            lambda s: s.update(threshold=.1),
            lambda s: s["train_provenance"].reverse(),
            lambda s: s["validation_provenance"].reverse(),
            lambda s: s.pop("experiment_signature"),
            lambda s: s["training_config"].update(training_seeds=[29,43]),
            lambda s: s["train_provenance"][0].update(generator_sha256="0"*64),
            lambda s: s["validation_provenance"][0].update(seed=4),
            lambda s: s["validation_provenance"].pop(),
        ):
            changed = json.loads(original_meta)
            change(changed)
            meta.write_text(json.dumps(changed))
            assert request().status_code == 409
        meta.write_bytes(original_meta)
        assert request().status_code == 200
        for source in ("d3_direct_s17", "d5_residual_s17", "d3_residual_s29", "d3_residual_s17_single"):
            copy(source)
            os.utime(path, ns=(original, original))
            assert request().status_code == 409
        copy(name)
        assert request().status_code == 200

    shutil.copyfile(ROOT / "SHA256SUMS", tmp_path / "SHA256SUMS")
    metadata = meta.read_bytes()
    checked_checkpoint(path)
    meta.write_bytes(metadata + b" ")
    with pytest.raises(ValueError, match="release manifest"):
        checked_checkpoint(path)


def test_python_only_replay_explains_recovery():
    run = subprocess.run([sys.executable, "-S", "-m", "qubitguard.cli", "inspect", str(TOGGLE),
                          "--replay"], env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                         cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 2 and not run.stdout and "Traceback" not in run.stderr
    assert "pip install" in run.stderr and "omit --replay" in run.stderr


def test_runtime_fields_and_decoder_roster_are_complete():
    shot = server.simulate_at(server.ShotRequest(seed=75), ROOT)
    for change in (
        lambda s: s["provenance"].pop("stim_version"),
        lambda s: s["provenance"].update(torch_version=None, numpy_version=None, pymatching_version=None),
        lambda s: s["provenance"].update(numpy_version=" "),
        lambda s: s["model"].pop("seed"),
        lambda s: s["model"].update(seed=True),
        lambda s: s["corrections"].update(extra=[dict(a=2, b=None, logical=1)]),
        lambda s: s["certificate"].update(other=True),
        lambda s: s["success"].update(other=True),
    ):
        incomplete = deepcopy(shot)
        change(incomplete)
        with pytest.raises(ValueError):
            inspect_shot(dict(schema="qubitguard.shot/v1", software_version=__version__, shot=incomplete))


def test_portable_pair_uses_recorded_runtime(monkeypatch):
    import numpy as np
    import torch
    from qubitguard.checkpoints import model_for

    # The Linux CPU wheel and the training wheel can have different version tags.
    model_for.cache_clear()
    monkeypatch.setattr(torch, "__version__", "2.14.1+cpu")
    monkeypatch.setattr(np, "__version__", "2.5.5")
    checked_checkpoint(ROOT / "artifacts/d3_residual_s17_single.pt")
