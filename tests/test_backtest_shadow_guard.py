"""backtest.shadow_guard: version check before a shadow run, HA notification after it."""

import json
import urllib.error
from unittest.mock import MagicMock

import pytest
from energy_forecast import capture

from backtest import shadow_guard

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
