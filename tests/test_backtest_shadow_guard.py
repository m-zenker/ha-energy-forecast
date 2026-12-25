"""backtest.shadow_guard: version check before a shadow run, HA notification after it."""

import gzip
import hashlib
import json
import pickle
import shutil
import urllib.error
from unittest.mock import MagicMock

import pandas as pd
import pytest
from energy_forecast import capture

from backtest import shadow, shadow_guard
from tests.test_backtest_capture_replay import NOW, _make_captures

TOKEN = "s3cret-token"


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
    return root, out, cid


def _status(out, **changes):
    path = out / "status.json"
    status = json.loads(path.read_text()) | changes
    path.write_text(json.dumps(status))
    return status


def _base_dir(out):
    (path,) = (out / "models" / "base").iterdir()
    return path


def _scale_base(monkeypatch, out, kwh):
    """Make forecasts of the runner's own model differ from live by *kwh* in one hour."""
    real, base = shadow_guard.cr.replay_predict, _base_dir(out)

    def replay(root, predict_id, model_dir, **kw):
        preds = real(root, predict_id, model_dir, **kw)
        if model_dir == base:
            preds.loc[5, "predicted_kwh"] += kwh
        return preds

    monkeypatch.setattr(shadow_guard.cr, "replay_predict", replay)


def _edit_medians(out, change):
    path = _base_dir(out) / "meta.pkl"
    meta = pickle.loads(path.read_bytes())
    change(meta["feature_medians"])
    path.write_bytes(pickle.dumps(meta))
    path.with_name("meta.pkl.sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest())


def _report(log, root, out, code=2):
    return shadow_guard.main(["report", str(code), str(log), "--captures", str(root), "--out", str(out)])


def test_rounding_difference_sends_no_parity_alert(sent, log, failed_run, monkeypatch, capsys):
    root, out, cid = failed_run
    _scale_base(monkeypatch, out, 0.127)
    _edit_medians(out, lambda m: m.update({k: v * (1 + 1e-15) for k, v in m.items()}))
    assert _report(log, root, out) == 0
    assert sent == [("dismiss", {"notification_id": "hef_shadow"})]
    printed = capsys.readouterr().out
    assert f"parity FAIL {cid}: rounding difference, max 0.127 kWh/h" in printed and "no parity alert" in printed
    assert _status(out)["parity"] == {cid: "FAIL"}  # the origin stays out of the scoring


def _changed_value(medians):
    key = next(k for k, v in medians.items() if v and v == v)
    medians[key] *= 1 + 1e-6


@pytest.mark.parametrize(
    "change, reason",
    [(_changed_value, "other feature values"), (lambda m: m.popitem(), "other features than live")],
)
def test_other_training_input_still_alerts(sent, log, failed_run, monkeypatch, change, reason):
    root, out, _ = failed_run
    _scale_base(monkeypatch, out, 0.127)
    _edit_medians(out, change)
    _report(log, root, out)
    ((service, body),) = sent
    assert service == "create" and body["notification_id"] == "hef_shadow_parity" and reason in body["message"]


def test_too_large_a_difference_still_alerts(sent, log, failed_run, monkeypatch):
    root, out, _ = failed_run
    _scale_base(monkeypatch, out, 0.6)
    _report(log, root, out)
    assert "more than rounding explains" in sent[0][1]["message"]


def test_forecast_live_model_cannot_reproduce_still_alerts(sent, log, failed_run):
    root, out, cid = failed_run
    path = root / "predict" / f"{cid}.pkl.gz"
    payload, _ = capture.load_capture(root, "predict", cid)
    payload["model_predictions"]["predicted_kwh"] += 0.01
    with gzip.open(path, "wb") as fh:
        pickle.dump(payload, fh)
    _report(log, root, out)
    assert (
        sent[0][1]["notification_id"] == "hef_shadow_parity"
        and "not reproduce the forecast either" in sent[0][1]["message"]
    )


@pytest.mark.parametrize("missing", ["ref", "model", "status"])
def test_parity_failure_that_cannot_be_checked_still_alerts(sent, log, failed_run, missing):
    root, out, _ = failed_run
    if missing == "ref":
        (ref,) = (root / "retrain").glob("*.ref")
        shutil.rmtree(ref)
    elif missing == "model":
        shutil.rmtree(_base_dir(out))
    else:
        (out / "status.json").write_text("{")
    assert _report(log, root, out) == 0
    ((service, body),) = sent
    assert service == "create" and body["notification_id"] == "hef_shadow_parity"


def test_one_real_failure_among_rounding_differences_alerts(sent, log, failed_run):
    root, out, cid = failed_run
    _status(out, parity={cid: "FAIL", "20000101T000000Z": "FAIL"})
    _report(log, root, out)
    assert sent[0][1]["notification_id"] == "hef_shadow_parity"


@pytest.mark.parametrize("problem", [{"errors": {"x": "boom"}}, {"pull_exit": 1}])
def test_rounding_difference_does_not_hide_another_problem(sent, log, failed_run, problem):
    root, out, _ = failed_run
    _status(out, **problem)
    _report(log, root, out)
    ((service, body),) = sent
    assert service == "create" and body["notification_id"] == "hef_shadow"


@pytest.mark.parametrize("name", shadow_guard.MODEL_FILES)
@pytest.mark.parametrize("setting, value", [("learning_rate", 0.06), ("random_state", 1)])
def test_other_model_settings_still_alert(sent, log, failed_run, name, setting, value):
    root, out, _ = failed_run
    path = _base_dir(out) / name
    model = pickle.loads(path.read_bytes())
    model.set_params(**{setting: value})
    path.write_bytes(pickle.dumps(model))
    _report(log, root, out)
    assert sent[0][1]["notification_id"] == "hef_shadow_parity" and f"({setting})" in sent[0][1]["message"]


def test_other_number_of_training_rows_still_alerts(sent, log, failed_run, monkeypatch):
    root, out, _ = failed_run
    real, base = shadow_guard._training, _base_dir(out)
    extra = lambda p: {"training rows": 7} if p.parent == base else {}  # noqa: E731
    monkeypatch.setattr(shadow_guard, "_training", lambda p: real(p) | extra(p))
    _report(log, root, out)
    assert "(training rows)" in sent[0][1]["message"]


def test_many_failures_alert_without_checking_each(sent, log, failed_run, monkeypatch):
    root, out, _ = failed_run
    monkeypatch.setattr(shadow_guard, "rounding_only", MagicMock(side_effect=AssertionError("must not run")))
    _status(out, parity={str(i): "FAIL" for i in range(shadow_guard.MAX_EXPLAINED + 1)})
    _report(log, root, out)
    assert "11 parity failures, too many to check" in sent[0][1]["message"]
