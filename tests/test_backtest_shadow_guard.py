"""backtest.shadow_guard: version check before a shadow run, HA notification after it."""

import gzip
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from energy_forecast import capture
from sklearn.base import clone

from backtest import capture_replay, shadow, shadow_guard
from tests.test_backtest_capture_replay import NOW, _make_captures

TOKEN = "s3cret-token"
REPO = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": f"{REPO}/apps:{REPO}"}


@pytest.fixture
def sent(monkeypatch):
    """Collects (service, body) of every request; nothing leaves the test."""
    monkeypatch.setenv("EM_HA_TOKEN", TOKEN)
    calls = []

    def urlopen(req, timeout):
        assert req.get_header("Authorization") == f"Bearer {TOKEN}" and timeout == 10
        prefix = "http://homeassistant:8123/api/services/persistent_notification/"
        assert req.full_url.startswith(prefix)
        calls.append((req.full_url.removeprefix(prefix), json.loads(req.data)))
        return MagicMock()

    monkeypatch.setattr(shadow_guard.urllib.request, "urlopen", urlopen)
    return calls


@pytest.fixture
def log(tmp_path):
    path = tmp_path / "run.log"
    path.write_text("".join(f"line {i}\n" for i in range(1, 9)))
    return path


def _capture(root, stamp: str, **versions) -> None:
    d = root / "predict"
    d.mkdir(parents=True, exist_ok=True)
    meta = {"capture_id": stamp, "ts_utc": stamp, "versions": {**capture.library_versions(), **versions}}
    (d / f"{stamp}.json").write_text(json.dumps(meta))
    (d / f"{stamp}.pkl.gz").write_bytes(b"")


def test_check_passes_on_equal_versions_and_without_captures(tmp_path):
    assert shadow_guard.main(["check", str(tmp_path)]) == 0
    _capture(tmp_path, "20261210T000000")
    assert shadow_guard.main(["check", str(tmp_path)]) == 0


def test_check_uses_the_newest_predict_capture(tmp_path):
    _capture(tmp_path, "20261209T000000", sklearn="98.1.0")
    _capture(tmp_path, "20261210T000000")
    assert shadow_guard.main(["check", str(tmp_path)]) == 0


def test_check_fails_on_changed_sklearn(tmp_path, capsys):
    _capture(tmp_path, "20261209T000000")
    _capture(tmp_path, "20261210T000000", sklearn="99.0.0")
    assert shadow_guard.main(["check", str(tmp_path)]) == 3
    assert "sklearn 99.0.0 -> " in capsys.readouterr().out


@pytest.mark.parametrize(
    "code, notification_id, text",
    [
        (1, "hef_shadow", "a capture failed or the pull failed"),
        (2, "hef_shadow_parity", "did not reproduce"),
        (3, "hef_shadow", "library versions"),
        (137, "hef_shadow", "out of memory"),
        (9, "hef_shadow", "unexpected exit code 9"),
    ],
)
def test_report_creates_one_notification(sent, log, code, notification_id, text):
    assert shadow_guard.main(["report", str(code), str(log)]) == 0
    ((service, body),) = sent
    assert service == "create" and body["notification_id"] == notification_id
    assert text in body["message"]
    assert "line 4\nline 5\nline 6\nline 7\nline 8" in body["message"] and "line 3" not in body["message"]


def test_report_of_a_good_run_dismisses_only_the_failure_notification(sent, log):
    """A good run must not hide an earlier parity failure: only the owner dismisses that one."""
    assert shadow_guard.main(["report", "0", str(log)]) == 0
    assert sent == [("dismiss", {"notification_id": "hef_shadow"})]


def test_report_works_without_a_log(sent, tmp_path):
    assert shadow_guard.main(["report", "1", str(tmp_path / "none.log")]) == 0
    assert len(sent) == 1


@pytest.mark.parametrize("token", [None, "", "  "])
def test_report_without_token_sends_nothing(sent, log, monkeypatch, capsys, token):
    monkeypatch.delenv("EM_HA_TOKEN")
    if token is not None:
        monkeypatch.setenv("EM_HA_TOKEN", token)
    assert shadow_guard.main(["report", "1", str(log)]) == 0
    assert sent == [] and "EM_HA_TOKEN not set, no alert sent" in capsys.readouterr().out


@pytest.mark.parametrize(
    "error, shown",
    [
        (urllib.error.URLError("no route"), "no route"),
        (urllib.error.HTTPError("u", 401, "Unauthorized", None, None), "401"),
        (ValueError(f"Invalid header value b'Bearer {TOKEN}'"), "ValueError"),  # what http.client raises
    ],
)
def test_report_survives_ha_down_and_hides_token(sent, log, monkeypatch, capsys, error, shown):
    monkeypatch.setattr(shadow_guard.urllib.request, "urlopen", MagicMock(side_effect=error))
    assert shadow_guard.main(["report", "1", str(log)]) == 0
    out = "".join(capsys.readouterr())
    assert "no alert sent" in out and shown in out and TOKEN not in out


# ── parity failure: rounding difference or real? ─────────────────────────────


@pytest.fixture(scope="module")
def shadow_run(tmp_path_factory):
    """One finished shadow run with parity PASS: (captures, out)."""
    tmp = tmp_path_factory.mktemp("guard")
    root = _make_captures(tmp / "captures", with_physics=True, pre_state="before")
    status = shadow.run(root, tmp / "out", ("base",), NOW + pd.Timedelta(hours=10), NOW.normalize())
    assert list(status["parity"].values()) == ["PASS"]
    return root, tmp / "out"


@pytest.fixture
def failed_run(shadow_run, tmp_path):
    """A copy of the run whose status says parity FAIL: (captures, out, predict id)."""
    root = shutil.copytree(shadow_run[0], tmp_path / "captures")
    out = shutil.copytree(shadow_run[1], tmp_path / "out")
    (cid,) = _status(out)["parity"]
    _status(out, parity={cid: "FAIL"})
    (ref,) = (root / "retrain").glob("*.ref")
    for path in _base_dir(out).glob("physics_*.json"):  # live keeps these with the model, _make_captures elsewhere
        shutil.copy2(path, ref)
    return root, out, cid


def _status(out, **changes):
    path = out / "status.json"
    status = json.loads(path.read_text()) | changes
    path.write_text(json.dumps(status))
    return status


def _base_dir(out):
    (path,) = (out / "models" / "base").iterdir()
    return path


def _change_base(monkeypatch, out, value):
    """Make the runner's own model forecast *value* more than live in one hour (NaN: no value)."""
    real, base = capture_replay.replay_predict, _base_dir(out)

    def replay(root, predict_id, model_dir, **kw):
        preds = real(root, predict_id, model_dir, **kw)
        if model_dir == base:
            preds.loc[5, "predicted_kwh"] += value
        return preds

    monkeypatch.setattr(capture_replay, "replay_predict", replay)


def _write_hashed(path, data: bytes):
    path.write_bytes(data)
    path.with_name(f"{path.name}.sha256").write_text(hashlib.sha256(data).hexdigest())


def _edit_meta(out, change):
    path = _base_dir(out) / "meta.pkl"
    meta = pickle.loads(path.read_bytes())
    change(meta)
    _write_hashed(path, pickle.dumps(meta))


def _report(log, root, out, code=2, started=0):
    return shadow_guard.main(
        ["report", str(code), str(log), "--captures", str(root), "--out", str(out), "--started", str(started)]
    )


def _alert(sent) -> str:
    """Message of the parity alert, which must be the only request."""
    ((service, body),) = sent
    assert service == "create" and body["notification_id"] == "hef_shadow_parity"
    return body["message"]


def test_rounding_difference_sends_no_parity_alert(sent, log, failed_run, monkeypatch, capsys):
    root, out, cid = failed_run
    _change_base(monkeypatch, out, 0.65)
    noisy = lambda meds: {k: v * (1 + 1e-15) for k, v in meds.items()}  # noqa: E731
    _edit_meta(out, lambda m: m.update(feature_medians=noisy(m["feature_medians"]), last_mae=9.9))
    assert _report(log, root, out) == 0
    assert sent == [("dismiss", {"notification_id": "hef_shadow"})]
    printed = capsys.readouterr().out
    assert f"parity FAIL {cid}: rounding difference, max 0.65 kWh/h" in printed and "no parity alert" in printed
    assert _status(out)["parity"] == {cid: "FAIL"}  # the origin stays out of the scoring


def _nudge(values):
    key = next(k for k, v in values.items() if v and v == v)
    values[key] *= 1 + 1e-6


@pytest.mark.parametrize(
    "key, change",
    [
        ("feature_medians", lambda m: _nudge(m["feature_medians"])),
        ("feature_medians", lambda m: m["feature_medians"].popitem()),
        ("feature_medians_by_how", lambda m: _nudge(next(iter(m["feature_medians_by_how"].values())))),
        ("tau_hours", lambda m: m.update(tau_hours=(m["tau_hours"] or 10.0) + 0.1)),
        ("log_transform", lambda m: m.update(log_transform=not m["log_transform"])),
        ("weather_tail", lambda m: m.pop("weather_tail")),
        ("added", lambda m: m.update(added=1)),
    ],
)
def test_other_saved_training_values_still_alert(sent, log, failed_run, key, change):
    root, out, _ = failed_run
    _edit_meta(out, change)
    _report(log, root, out)
    assert f"(meta.pkl: {key})" in _alert(sent)


@pytest.mark.parametrize("name", shadow_guard.STATE_FILES)
def test_other_state_file_still_alerts(sent, log, failed_run, name):
    root, out, _ = failed_run
    path = _base_dir(out) / name
    if path.exists():
        path.unlink()
    else:
        path.write_text("{}")
    _report(log, root, out)
    assert f"({name})" in _alert(sent)


def _refit(path, rows=lambda X, y, w: (X, y, w), params=None):
    """Replace a saved model by one fitted on *rows* of made-up data."""
    model = pickle.loads(path.read_bytes())
    names = model.booster_.feature_name()
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, len(names))), columns=names)
    y, w = X.iloc[:, 0].to_numpy() + rng.normal(size=400), np.ones(400)
    X, y, w = rows(X, y, w)
    _write_hashed(path, pickle.dumps(clone(model).set_params(**(params or {})).fit(X, y, sample_weight=w)))


def _one_target(X, y, w):
    y[7] += 1e-3
    return X, y, w


def _one_weight(X, y, w):
    w[7] = 0.999
    return X, y, w


def _one_feature_peak(X, y, w):
    X.iloc[X.iloc[:, 3].argmax(), 3] += 0.01
    return X, y, w


@pytest.mark.parametrize("name", shadow_guard.MODEL_FILES[:2])
@pytest.mark.parametrize(
    "change, reason",
    [
        ({}, None),
        ({"params": {"learning_rate": 0.06}}, "settings"),
        ({"params": {"random_state": 1}}, "settings"),
        ({"rows": _one_feature_peak}, "feature ranges"),
        ({"rows": lambda X, y, w: (X[:-1], y[:-1], w[:-1])}, "first tree"),
        ({"rows": _one_weight}, "first tree"),
    ],
)
def test_model_trained_differently_is_found(failed_run, name, change, reason):
    root, out, _ = failed_run
    (ref,) = (root / "retrain").glob("*.ref")
    _refit(ref / name)
    _refit(_base_dir(out) / name, **change)
    assert shadow_guard._training_difference(_base_dir(out), ref) == (reason and f"{name}: {reason}")


def test_one_other_target_value_is_found(failed_run):
    root, out, _ = failed_run
    (ref,) = (root / "retrain").glob("*.ref")
    _refit(ref / "energy_model.pkl")
    _refit(_base_dir(out) / "energy_model.pkl", rows=_one_target)
    assert shadow_guard._training_difference(_base_dir(out), ref) == "energy_model.pkl: first tree"


TREES = {"params": {"n_estimators": 7}}


@pytest.mark.parametrize(
    "changed, reason",
    [
        (shadow_guard.MODEL_FILES, "7 trees, live has 5; possibly rounding, possibly another input"),
        *(((name,), "7 trees, live has 5") for name in shadow_guard.MODEL_FILES),
    ],
)
def test_another_number_of_trees_is_possibly_rounding_only_in_all_models(failed_run, changed, reason):
    """Live trains all three models with the same number, so rounding cannot change just one of them."""
    root, out, _ = failed_run
    (ref,) = (root / "retrain").glob("*.ref")
    for name in shadow_guard.MODEL_FILES:
        _refit(ref / name, params={"n_estimators": 5})
        _refit(_base_dir(out) / name, params={"n_estimators": 7 if name in changed else 5})
    assert shadow_guard._training_difference(_base_dir(out), ref) == f"{changed[0]}: {reason}"


def test_possibly_rounding_reaches_the_alert(sent, log, failed_run, monkeypatch):
    root, out, _ = failed_run
    reason = "energy_model.pkl: 7 trees, live has 5; possibly rounding, possibly another input"
    monkeypatch.setattr(shadow_guard, "_training_difference", lambda base, ref: reason)
    _report(log, root, out)
    assert reason in _alert(sent)


@pytest.mark.parametrize("changed", ["energy_model.pkl", "energy_model_q90.pkl"])
def test_a_real_change_is_named_before_the_number_of_trees(failed_run, changed):
    root, out, _ = failed_run
    (ref,) = (root / "retrain").glob("*.ref")
    for name in {"energy_model.pkl", changed}:
        _refit(ref / name, params={"n_estimators": 5})
        rows = {"rows": _one_weight} if name == changed else {}
        _refit(_base_dir(out) / name, **TREES, **rows)
    assert shadow_guard._training_difference(_base_dir(out), ref) == f"{changed}: first tree"


@pytest.mark.parametrize("value", [1.1, -1.1, float("nan")])
def test_too_large_a_difference_still_alerts(sent, log, failed_run, monkeypatch, value):
    root, out, _ = failed_run
    _change_base(monkeypatch, out, value)
    _report(log, root, out)
    assert "more than rounding explains" in _alert(sent)


@pytest.mark.parametrize("hours, value", [(slice(None), 0.01), (5, float("nan"))])
def test_forecast_live_model_cannot_reproduce_still_alerts(sent, log, failed_run, hours, value):
    root, out, cid = failed_run
    payload, _ = capture.load_capture(root, "predict", cid)
    payload["model_predictions"].loc[hours, "predicted_kwh"] += value
    with gzip.open(root / "predict" / f"{cid}.pkl.gz", "wb") as fh:
        pickle.dump(payload, fh)
    _report(log, root, out)
    assert "does not reproduce the forecast either" in _alert(sent)


@pytest.mark.parametrize(
    "missing, reason",
    [("ref", "live's own model was not captured"), ("model", "not checked"), ("status", "parity not checked")],
)
def test_parity_failure_that_cannot_be_checked_still_alerts(sent, log, failed_run, missing, reason):
    root, out, _ = failed_run
    if missing == "ref":
        (ref,) = (root / "retrain").glob("*.ref")
        shutil.rmtree(ref)
    elif missing == "model":
        (_base_dir(out) / "energy_model.pkl").unlink()
    else:
        (out / "status.json").write_text("{")
    assert _report(log, root, out) == 0
    assert reason in _alert(sent)


def test_status_of_an_earlier_run_is_not_used(sent, log, failed_run):
    """Exit 2 without a new status.json, e.g. a usage error, is not a rounding difference."""
    root, out, _ = failed_run
    _report(log, root, out, started=(out / "status.json").stat().st_mtime + 1)
    assert "wrote no status" in _alert(sent)


def test_exit_2_without_a_failed_capture_alerts(sent, log, failed_run):
    root, out, cid = failed_run
    _status(out, parity={cid: "PASS"})
    _report(log, root, out)
    _alert(sent)


@pytest.mark.parametrize("real_first", [True, False])
def test_one_real_failure_among_rounding_differences_alerts(sent, log, failed_run, real_first):
    root, out, cid = failed_run
    ids = ["20000101T000000Z", cid] if real_first else [cid, "20000101T000000Z"]
    _status(out, parity=dict.fromkeys(ids, "FAIL"))
    _report(log, root, out)
    _alert(sent)


@pytest.mark.parametrize("problem", [{"errors": {"x": "boom"}}, {"pull_exit": 1}])
def test_rounding_difference_does_not_hide_another_problem(sent, log, failed_run, problem):
    root, out, _ = failed_run
    _status(out, **problem)
    _report(log, root, out)
    ((service, body),) = sent
    assert service == "create" and body["notification_id"] == "hef_shadow"


def test_many_failures_alert_without_checking_each(sent, log, failed_run, monkeypatch):
    root, out, _ = failed_run
    monkeypatch.setattr(shadow_guard, "rounding_only", MagicMock(side_effect=AssertionError("must not run")))
    _status(out, parity={str(i): "FAIL" for i in range(shadow_guard.MAX_EXPLAINED + 1)})
    _report(log, root, out)
    assert "11 parity failures, too many to check" in _alert(sent)


def test_guard_works_when_the_backtest_code_cannot_be_imported(tmp_path):
    """The run fails on such an error, so the guard must not fail on it too."""
    code = (
        "import sys; sys.modules.update({'backtest.shadow': None, 'backtest.capture_replay': None,"
        " 'energy_forecast.model': None}); from backtest import shadow_guard as g;"
        " g._post = lambda service, body: print(service, body['notification_id']);"
        f" sys.exit(g.main(['report', sys.argv[1], '{tmp_path}/log', '--captures', '{tmp_path}', '--out', '{tmp_path}',"
        " '--started', '0']))"
    )
    (tmp_path / "status.json").write_text(json.dumps({"parity": {"x": "FAIL"}}))
    for exit_code, sent_id in (("1", "hef_shadow"), ("2", "hef_shadow_parity")):
        res = subprocess.run([sys.executable, "-c", code, exit_code], cwd=REPO, env=ENV, capture_output=True, text=True)
        assert res.returncode == 0 and f"create {sent_id}" in res.stdout, res.stderr
