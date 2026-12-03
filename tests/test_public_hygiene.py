"""Public-repo leak guard (scripts/check_public_hygiene.py): unit tests of the rules, and the whole tracked tree.

This repo is public. The same checker runs as the `public-hygiene` pre-commit hook; this test is the CI backstop.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("check_public_hygiene", ROOT / "scripts" / "check_public_hygiene.py")
hyg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hyg)


@pytest.mark.parametrize(
    "rule,text",
    [
        ("credential_default", 'USER = os.getenv("EM_SMB_USER", "someone")'),
        ("credential_default", "pw = os.environ.get('EM_SMB_PASSWORD', 'x')"),
        ("credential_default", 'SMB_USER = os.getenv("SMB_USER", "someone")'),
        ("credential_default", 'key = os.getenv("SRG_API_KEY", "abc")'),
        ("credential_default", '"SMB_USER = os.getenv(\\"SMB_USER\\", \\"someone\\")\\n",'),  # notebook JSON
        ("token", "TOKEN = 'eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9abc'"),
        ("private_ip", "host: 192.168.4.17"),
        ("private_ip", "url = 'http://10.0.0.5:8123'"),
        ("email", "contact: someone@example.org"),
    ],
)
def test_rules_hit(rule, text):
    assert any(v.endswith(rule) for v in hyg.check_file("x.py", text, []))


def test_placeholder_ip_and_noreply_allowed():
    assert hyg.check_file("README.md", "client_host: 192.168.1.x\nCo-Authored-By: a <noreply@x.com>", []) == []


def test_jupyter_home_path_allowed():
    assert hyg.check_file("x.py", "/home/jovyan/my_envs/x/bin/python -m pytest", []) == []


def test_non_credential_defaults_allowed():
    assert hyg.check_file("x.py", 'URL = os.environ.get("EM_HA_URL", "http://homeassistant:8123")', []) == []
    assert hyg.check_file("x.py", 'tz = os.getenv("TZ", "Europe/Zurich")', []) == []


@pytest.mark.parametrize(
    "path,bad",
    [
        ("scripts/a.pkl", True),
        ("scripts/sub/out.txt", True),
        ("backtest/rows.csv", True),
        ("data/x.csv", True),
        ("apps/apps.yaml", True),
        ("foo/b.pkl.gz", True),
        ("tests/fixtures/c.pkl", False),
        ("tests/fixtures/composite_golden.json", False),
        ("scripts/pull_ha_data.py", False),
        ("apps/energy_forecast/energy_forecast.py", False),
    ],
)
def test_forbidden_paths(path, bad):
    assert bool(hyg.FORBIDDEN_PATH.search(path)) is bad


def test_denylist_literal_hits(tmp_path):
    (tmp_path / ".hygiene-denylist").write_text("# comment\nsecret-literal\n\n")
    deny = hyg.load_denylist(tmp_path)
    assert deny == ["secret-literal"]
    assert hyg.check_file("x.py", "a = 'secret-literal'", deny) == ["x.py:1: denylist"]
    assert hyg.load_denylist(tmp_path / "missing") == []


def test_main_reports_and_exits_1(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ok.py").write_text("x = 1\n")
    (tmp_path / "bad.py").write_text('u = os.getenv("EM_SMB_USER", "who")\n')
    assert hyg.main(["ok.py"]) == 0
    assert hyg.main(["ok.py", "bad.py"]) == 1
    assert "bad.py:1: credential_default" in capsys.readouterr().out


def test_tracked_tree_clean():
    try:
        files = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        if os.environ.get("CI"):
            pytest.fail("git ls-files unavailable in CI: the public-hygiene guard cannot run")
        pytest.skip("git not available")
    cwd = os.getcwd()
    try:
        os.chdir(ROOT)
        assert hyg.main([f for f in files if (ROOT / f).is_file()]) == 0
    finally:
        os.chdir(cwd)


def test_denylist_read_from_main_worktree(tmp_path):
    main = tmp_path / "main"
    main.mkdir()
    run = lambda *a: subprocess.run(["git", *a], cwd=main, check=True, capture_output=True)  # noqa: E731
    run("init", "-q")
    run("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "i")
    run("worktree", "add", "-q", str(main / "wt"), "-b", "wt")
    (main / ".hygiene-denylist").write_text("main-only-literal\n")
    (main / "wt" / ".hygiene-denylist").write_text("wt-literal\n")
    assert sorted(hyg.load_denylist(main / "wt")) == ["main-only-literal", "wt-literal"]


@pytest.mark.parametrize(
    "path,bad",
    [
        ("scripts/local/one_off.py", True),
        ("scripts/x.npz", True),
        ("backtest/plot.png", True),
        ("scripts/README.md", False),
        ("backtest/README.md", False),
        ("backtest/shadow_nightly.sh", False),
        ("backtest/experiments/cycle_energy.py", False),
    ],
)
def test_code_dirs_allow_only_code(path, bad):
    assert bool(hyg.FORBIDDEN_PATH.search(path)) is bad
