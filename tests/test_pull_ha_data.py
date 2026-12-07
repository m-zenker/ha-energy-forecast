"""Tests for scripts/pull_ha_data.py: validated per-file pull rules, the per-basis forecast archive, captures."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import types
from unittest import mock

import pytest

from tests.smb_fake import SizedFakeSMBConnection

ROOT = pathlib.Path(__file__).resolve().parent.parent
FR = "a0d7b954_appdaemon/apps/energy_forecast"


@pytest.fixture
def pull(monkeypatch):
    monkeypatch.setenv("EM_SMB_USER", "u")
    monkeypatch.setenv("EM_SMB_PASSWORD", "p")
    cls = mock.MagicMock()
    monkeypatch.setitem(sys.modules, "smb", types.ModuleType("smb"))
    monkeypatch.setitem(sys.modules, "smb.SMBConnection", types.SimpleNamespace(SMBConnection=cls))
    spec = importlib.util.spec_from_file_location("pull_ha_data", ROOT / "scripts" / "pull_ha_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def run(fake, data_dir, *only):
        cls.return_value = fake
        return mod.main(["--data-dir", str(data_dir), *(["--only", *only] if only else [])])

    mod.run, mod.smb_cls = run, cls
    return mod


def _hist(rows: int, start_day: int = 1) -> bytes:
    lines = ["timestamp,gross_kwh"] + [f"2026-11-{start_day + i // 24:02d} {i % 24:02d}:00:00,0.5" for i in range(rows)]
    return ("\n".join(lines) + "\n").encode()


# ---------------------------------------------------------------- energy_history.csv


def test_history_regressed_reasons(pull):
    assert pull.history_regressed(_hist(100), _hist(100)) is None
    assert "rows" in pull.history_regressed(_hist(100), _hist(50))
    assert "last" in pull.history_regressed(_hist(100), _hist(95))  # fewer rows within 90 %, but ends earlier
    assert "first" in pull.history_regressed(_hist(48), _hist(48, start_day=2) + b"")  # starts later
    assert pull.history_regressed(b"", _hist(10)) is None  # nothing local yet


def test_history_regression_keeps_local(pull, tmp_path, capsys):
    fake = SizedFakeSMBConnection()
    fake.files[f"{FR}/energy_history.csv"] = _hist(50)
    (tmp_path / "energy_history.csv").write_bytes(_hist(100))
    assert pull.run(fake, tmp_path, "fixed") == 0
    assert (tmp_path / "energy_history.csv").read_bytes() == _hist(100)
    side = list(tmp_path.glob("energy_history.csv.remote-*"))
    assert len(side) == 1 and side[0].read_bytes() == _hist(50)
    assert "WARNING: remote energy_history.csv regressed" in capsys.readouterr().out


def test_history_compaction_replaces(pull, tmp_path):
    local = _hist(100).replace(b",0.5", b",0.50000000001")  # more bytes, same rows and span
    fake = SizedFakeSMBConnection()
    fake.files[f"{FR}/energy_history.csv"] = _hist(100)
    (tmp_path / "energy_history.csv").write_bytes(local)
    assert pull.run(fake, tmp_path, "fixed") == 0
    assert (tmp_path / "energy_history.csv").read_bytes() == _hist(100)
    assert (tmp_path / "energy_history.csv.prev").read_bytes() == local
    assert not list(tmp_path.glob("*.remote-*")) and not list(tmp_path.glob("*.part"))


def test_regime_log_smaller_keeps_local(pull, tmp_path, capsys):
    fake = SizedFakeSMBConnection()
    fake.files[f"{FR}/regime_log.jsonl"] = b'{"a":1}\n'
    (tmp_path / "regime_log.jsonl").write_bytes(b'{"a":1}\n{"a":2}\n')
    assert pull.run(fake, tmp_path, "fixed") == 0
    assert (tmp_path / "regime_log.jsonl").read_bytes() == b'{"a":1}\n{"a":2}\n'
    assert "WARNING: remote regime_log.jsonl regressed" in capsys.readouterr().out


def test_replace_files_overwritten_atomically(pull, tmp_path):
    fake = SizedFakeSMBConnection()
    fake.files[f"{FR}/sub_x.csv"] = b"short"
    fake.files[f"{FR}/notes.csv"] = b"ignored by the name filter"
    fake.files[f"{FR}/models/m.pkl"] = b"model"
    (tmp_path / "sub_x.csv").write_bytes(b"a much longer local file")
    assert pull.run(fake, tmp_path, "caches", "models") == 0
    assert (tmp_path / "sub_x.csv").read_bytes() == b"short"
    assert not (tmp_path / "notes.csv").exists()
    assert (tmp_path / "models" / "m.pkl").read_bytes() == b"model"
    assert not list(tmp_path.rglob("*.part"))


# ---------------------------------------------------------------- pred_history archive


def _ph(pred: dict, actuals: dict, bands: dict | None = None, basis: str = "target", **extra) -> dict:
    out = {"pred": pred, "actuals": actuals, "actuals_basis": basis, **extra}
    if bands is not None:
        out["bands"] = bands
    return out


def test_archive_keeps_history_beyond_window(pull):
    arch = _ph({"2026-10-01T00:00:00": 1.0}, {"2026-10-01T00:00:00": 1.1}, {})
    live = _ph({"2026-11-01T00:00:00": 2.0}, {"2026-11-01T00:00:00": 2.1}, {})
    got = pull.merge_pred_archive(arch, live)
    assert got["pred"] == {"2026-10-01T00:00:00": 1.0, "2026-11-01T00:00:00": 2.0}
    assert got["actuals"] == {"2026-10-01T00:00:00": 1.1, "2026-11-01T00:00:00": 2.1}


def test_archive_follows_eviction_inside_window(pull):
    arch = _ph(
        {"2026-11-01T00:00:00": 1.0, "2026-11-01T01:00:00": 1.0},
        {"2026-11-01T00:00:00": 1.1, "2026-11-01T01:00:00": 9.9},
        {},
    )
    live = _ph(
        {"2026-11-01T00:00:00": 1.0, "2026-11-01T01:00:00": 1.0},
        {"2026-11-01T00:00:00": 1.2},  # EV hour 01:00 evicted, 00:00 re-scored
        {},
    )
    got = pull.merge_pred_archive(arch, live)
    assert got["actuals"] == {"2026-11-01T00:00:00": 1.2}


def test_archive_tolerates_missing_and_extra_keys(pull):
    arch = _ph({"2026-10-01T00:00:00": 1.0}, {}, {"2026-10-01T00:00:00": [0.5, 1.5]})
    live = {"pred": {"2026-11-01T00:00:00": 2.0}, "actuals_basis": "target", "x": 1}  # no actuals, no bands
    got = pull.merge_pred_archive(arch, live)
    assert got["bands"] == {"2026-10-01T00:00:00": [0.5, 1.5]}
    assert got["x"] == 1 and got["actuals"] == {}
    assert pull.merge_pred_archive({}, live)["pred"] == {"2026-11-01T00:00:00": 2.0}


def test_archive_written_per_basis(pull, tmp_path):
    fake = SizedFakeSMBConnection()
    fake.files[f"{FR}/pred_history.json"] = json.dumps(_ph({"2026-11-01T00:00:00": 2.0}, {}, {})).encode()
    assert pull.run(fake, tmp_path, "fixed") == 0
    assert pull.archive_name("target") == "pred_history_archive_target.json"
    arch = json.loads((tmp_path / "pred_history_archive_target.json").read_text())
    assert arch["pred"] == {"2026-11-01T00:00:00": 2.0}
    assert json.loads((tmp_path / "pred_history.json").read_text())["pred"] == {"2026-11-01T00:00:00": 2.0}


# ---------------------------------------------------------------- captures


def _capture(fake, kind, cid, ref=False):
    base = f"{FR}/captures/{kind}"
    fake.files[f"{base}/{cid}.pkl.gz"] = b"pkl"
    if ref:
        fake.files[f"{base}/{cid}.ref/model.pkl"] = b"ref"
    fake.files[f"{base}/{cid}.json"] = b"{}"


def test_captures_incremental_with_subdirs(pull, tmp_path):
    fake = SizedFakeSMBConnection()
    _capture(fake, "retrain", "c1", ref=True)
    _capture(fake, "predict", "p1")
    assert pull.run(fake, tmp_path, "captures") == 0
    assert (tmp_path / "captures/retrain/c1.ref/model.pkl").read_bytes() == b"ref"
    assert (tmp_path / "captures/predict/p1.json").exists()
    fake.retrieved.clear()
    assert pull.run(fake, tmp_path, "captures") == 0
    assert fake.retrieved == []


def test_capture_without_sidecar_refetched(pull, tmp_path):
    fake = SizedFakeSMBConnection()
    _capture(fake, "predict", "p1")
    _capture(fake, "retrain", "c1")
    (tmp_path / "captures/predict").mkdir(parents=True)
    (tmp_path / "captures/predict/p1.pkl.gz").write_bytes(b"partial")  # interrupted: no sidecar
    assert pull.run(fake, tmp_path, "captures") == 0
    assert (tmp_path / "captures/predict/p1.pkl.gz").read_bytes() == b"pkl"
    assert (tmp_path / "captures/predict/p1.json").exists()


def test_only_captures_exit_1_on_unlistable_folder(pull, tmp_path):
    fake = SizedFakeSMBConnection()
    _capture(fake, "retrain", "c1")  # no predict/ folder on HA
    assert pull.run(fake, tmp_path, "captures") == 1


def test_only_captures_exit_1_on_skip(pull, tmp_path):
    fake = SizedFakeSMBConnection()
    _capture(fake, "retrain", "c1")
    _capture(fake, "predict", "p1")
    del fake.files[f"{FR}/captures/predict/p1.pkl.gz"]  # sidecar listed, payload missing -> SKIP
    assert pull.run(fake, tmp_path, "captures") == 1


# ---------------------------------------------------------------- CLI


def test_missing_credentials_exit_2(pull, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("EM_SMB_PASSWORD")
    assert pull.main(["--data-dir", str(tmp_path)]) == 2
    assert "NO-CREDENTIAL" in capsys.readouterr().err


def test_connection_failure_exit_3(pull, tmp_path):
    pull.smb_cls.side_effect = OSError("unreachable")
    assert pull.main(["--data-dir", str(tmp_path)]) == 3


def test_capture_with_partial_ref_refetched(pull, tmp_path):
    fake = SizedFakeSMBConnection()
    base = f"{FR}/captures/retrain"
    fake.files[f"{base}/c1.pkl.gz"] = b"pkl"
    fake.files[f"{base}/c1.ref/a.pkl"] = b"aaa"
    fake.files[f"{base}/c1.ref/b.pkl"] = b"bbbb"
    fake.files[f"{base}/c1.json"] = b"{}"
    _capture(fake, "predict", "p1")
    local = tmp_path / "captures/retrain"
    (local / "c1.ref").mkdir(parents=True)
    (local / "c1.ref/a.pkl").write_bytes(b"aaa")  # b.pkl missing: copy was interrupted
    (local / "c1.json").write_bytes(b"{}")
    (local / "c1.pkl.gz").write_bytes(b"pkl")
    assert pull.run(fake, tmp_path, "captures") == 0
    assert (local / "c1.ref/b.pkl").read_bytes() == b"bbbb"


def test_capture_with_empty_pre_not_refetched(pull, tmp_path):
    fake = SizedFakeSMBConnection()
    _capture(fake, "retrain", "c1")
    fake.empty_dirs.add(f"{FR}/captures/retrain/c1.pre")  # fresh install: .pre exists but is empty
    _capture(fake, "predict", "p1")
    assert pull.run(fake, tmp_path, "captures") == 0
    fake.retrieved.clear()
    assert pull.run(fake, tmp_path, "captures") == 0
    assert not [p for p in fake.retrieved if p.endswith(".pkl.gz")]


def test_corrupt_pred_history_keeps_local(pull, tmp_path, capsys):
    good = json.dumps(_ph({"2026-11-01T00:00:00": 2.0}, {}, {})).encode()
    (tmp_path / "pred_history.json").write_bytes(good)
    fake = SizedFakeSMBConnection()
    fake.files[f"{FR}/pred_history.json"] = b'{"pred": {"2026-11'
    fake.files[f"{FR}/regime_log.jsonl"] = b"{}\n"
    assert pull.run(fake, tmp_path, "fixed") == 0
    assert (tmp_path / "pred_history.json").read_bytes() == good
    assert list(tmp_path.glob("pred_history.json.remote-*"))
    assert "WARNING: remote pred_history.json" in capsys.readouterr().out
    assert (tmp_path / "regime_log.jsonl").exists()
