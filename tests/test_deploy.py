"""Characterization tests for scripts/deploy.py (apps.yaml patching), plus import without pysmb (CI has none)."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

from tests.smb_fake import SizedFakeSMBConnection

ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture
def deploy(monkeypatch):
    monkeypatch.setitem(sys.modules, "smb", None)  # no pysmb: the module must still import
    monkeypatch.setitem(sys.modules, "smb.SMBConnection", None)
    monkeypatch.setitem(sys.modules, "smb.smb_structs", None)
    spec = importlib.util.spec_from_file_location("hef_deploy", ROOT / "scripts" / "deploy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


REPO_YAML = "other_app:\n  module: x\n\nenergy_forecast:\n  module: energy_forecast\n  class: EnergyForecast\n\nnext_app:\n  a: 1\n"


def test_import_without_pysmb(deploy):
    assert callable(deploy.patch_apps_yaml)


def test_extract_yaml_block_stops_at_next_top_level_key(deploy):
    block = deploy._extract_yaml_block(REPO_YAML, "energy_forecast")
    assert block == "energy_forecast:\n  module: energy_forecast\n  class: EnergyForecast\n\n"
    assert deploy._extract_yaml_block(REPO_YAML, "missing") == ""


def test_patch_apps_yaml_appends_missing_block_only(deploy, tmp_path, monkeypatch):
    repo = tmp_path / "apps.yaml"
    repo.write_text(REPO_YAML)
    monkeypatch.setattr(deploy, "REPO_APPS_YAML", repo)
    fake = SizedFakeSMBConnection()
    remote = f"{deploy.AD_BASE}/apps.yaml"
    fake.files[remote] = b"em_app:\n  module: em\n"
    deploy.patch_apps_yaml(fake)
    assert (
        fake.files[remote]
        == b"em_app:\n  module: em\n\nenergy_forecast:\n  module: energy_forecast\n  class: EnergyForecast\n\n"
    )
    before = fake.files[remote]
    deploy.patch_apps_yaml(fake)  # present now: byte-identical
    assert fake.files[remote] == before
