"""Model files of two training runs are never mixed, and a rollback finds the newest snapshot that works."""

from __future__ import annotations

import pickle
import shutil

import pandas as pd
import pytest
from energy_forecast import capture, storage
from energy_forecast import model as model_mod
from energy_forecast.model import EnergyForecastModel, _write_hash

from tests.test_local_review_corrections import _forecast, _frames
from tests.test_model import _make_cycle_df

QUANTILE_FILES = ("energy_model_q10.pkl", "energy_model_q90.pkl")
PROFILE = (0.5, 1.5, 0.8)


def _train(m: EnergyForecastModel, factor: float = 1.0, **kwargs) -> None:
    """Train on the usual frames; another *factor* gives another model and other appliance profiles."""
    energy, weather = _frames()
    energy["gross_kwh"] *= factor
    start = str(energy["timestamp"].min())
    washer = _make_cycle_df([v * factor for v in PROFILE], n_cycles=12, period_hours=24, start=start)
    washer = washer[washer["timestamp"] < energy["timestamp"].max()].reset_index(drop=True)
    options = {"enable_regimes": True, "regime_count": 2, "weight_halflife_days": 0, **kwargs}
    m.train(energy, weather, None, sub_sensors_dict={"washer": washer}, **options)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Model folders after the first, second and third training of one installation."""
    folder = tmp_path_factory.mktemp("runs") / "models"
    m, copies = EnergyForecastModel(folder), []
    with pytest.MonkeyPatch.context() as mp:
        for n in range(3):
            mp.setattr(model_mod, "datetime", _clock(n))
            _train(m, 1.0 + 0.2 * n)
            copies.append(shutil.copytree(folder, folder.parent / f"after-{n + 1}"))
    return copies


def _clock(n: int):
    """A datetime class whose UTC time differs per training, so each one gets its own snapshot folder."""
    from datetime import datetime, timedelta

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + timedelta(minutes=n)

    Clock.min = datetime.min
    return Clock


@pytest.fixture
def d(runs, tmp_path):
    """Folder after the third training: two snapshots."""
    return shutil.copytree(runs[2], tmp_path / "m")


def _copy(names, source, target) -> None:
    for name in names:
        for file in (name, f"{name}.sha256"):
            if (source / file).exists():
                shutil.copy2(source / file, target / file)


def _snapshots(d) -> list:
    return sorted((d / "archive").iterdir())


def _files(d) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in d.iterdir() if p.is_file()}


# ── Files of two runs ────────────────────────────────────────────────────────


def test_complete_training_has_no_failures(d):
    m = EnergyForecastModel(d)
    assert m.load_failures == {}
    assert m.predict_intervals(_forecast(_frames()[1]), None) is not None


def test_stop_between_saves_gives_no_bands(d, monkeypatch):
    m = EnergyForecastModel(d)

    def stop(self):
        raise KeyboardInterrupt

    monkeypatch.setattr(EnergyForecastModel, "_save_quantile_models", stop)
    with pytest.raises(KeyboardInterrupt):
        _train(m, 2.0)
    served = EnergyForecastModel(d)
    assert served.model is not None
    assert served.predict_intervals(_forecast(_frames()[1]), None) is None
    assert {"q10", "q90"} <= set(served.load_failures)
    assert served.retrain_reasons()


@pytest.mark.parametrize("name, part", [("energy_model.pkl", "model"), ("clusterer.pkl", "clusterer")])
def test_stop_before_metadata_forces_retrain(d, runs, name, part):
    """The part is from the newer run, the metadata still from the older one."""
    older = shutil.copytree(runs[1], d.parent / "older")
    _copy([name], d, older)
    assert (older / name).read_bytes() != (runs[1] / name).read_bytes()
    served = EnergyForecastModel(older)
    assert "another training run" in served.load_failures[part]
    assert served.model is not None  # the main model comes from the snapshot
    assert served.retrain_reasons()


def test_failed_quantiles_leave_no_entry(d, monkeypatch):
    m = EnergyForecastModel(d)

    def broken(*args, **kwargs):
        raise RuntimeError("no quantiles")

    monkeypatch.setattr(model_mod, "_build_quantile_model", broken)
    _train(m, 2.0)
    files = pickle.loads((d / "meta.pkl").read_bytes())["files"]
    assert "energy_model.pkl" in files
    assert not set(files) & {*QUANTILE_FILES, "energy_model_interval_correction.json"}
    served = EnergyForecastModel(d)
    assert served.load_failures == {}
    assert served.predict_intervals(_forecast(_frames()[1]), None) is None


def test_old_metadata_loads(d, runs):
    """Files saved by an older version have no list: they load as before, whatever run they are from."""
    _without_file_list(d)
    _copy(QUANTILE_FILES, runs[0], d)
    assert EnergyForecastModel(d).load_failures == {}


def test_files_still_have_their_hash_files(d):
    """An older version checks these after a downgrade."""
    for name in ("energy_model.pkl", "meta.pkl", *QUANTILE_FILES):
        assert model_mod._verify_hash(d / name)
        assert (d / f"{name}.sha256").exists()


def test_training_without_day_types_leaves_no_foreign_part(d):
    _train(EnergyForecastModel(d), 2.0, enable_regimes=False)
    assert EnergyForecastModel(d).load_failures == {}


def test_day_types_without_result_leave_no_foreign_part(d, monkeypatch):
    """Otherwise the old file would force a retrain at every start."""
    from energy_forecast import clustering

    monkeypatch.setattr(clustering.DailyProfileClusterer, "fit", lambda self, *a, **k: None)
    _train(EnergyForecastModel(d), 2.0)
    assert EnergyForecastModel(d).load_failures == {}


def test_full_disk_keeps_the_old_model_file(d, monkeypatch):
    before = (d / "energy_model.pkl").read_bytes()

    def full(*args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(storage.os, "replace", full)
    with pytest.raises(OSError, match="No space"):
        _train(EnergyForecastModel(d), 2.0)
    assert (d / "energy_model.pkl").read_bytes() == before


def test_skipped_training_keeps_signatures(d, monkeypatch):
    m = EnergyForecastModel(d)
    before, file = m._appliance_signatures, (d / "appliance_signatures.json").read_bytes()
    assert before
    monkeypatch.setattr(model_mod, "MIN_TRAINING_ROWS", 10_000)
    _train(m, 2.0)
    assert m._appliance_signatures is before
    assert (d / "appliance_signatures.json").read_bytes() == file


def test_damaged_signatures_keep_copy(d):
    (d / "appliance_signatures.json").write_text('{"washer": {')
    storage.take_damage_reports()
    assert EnergyForecastModel(d)._appliance_signatures == {}
    assert len(storage.take_damage_reports()) == 1


def test_capture_leaves_out_copies_and_temporary_files(d, tmp_path):
    for name in ("physics_schedule.json.damaged-20260101-000000", ".meta.pkl.0f.tmp", "old.json.tmp"):
        (d / name).write_text("x")
    (d / ".rollback").mkdir()
    root = tmp_path / "captures"
    capture_id = capture.write_capture(root, "retrain", {}, {}, pd.Timestamp("2026-06-01", tz="UTC"))
    capture.attach_reference(root, capture_id, d)
    copied = {p.name for p in (root / "retrain" / f"{capture_id}.ref").iterdir()}
    assert "meta.pkl" in copied
    assert not [name for name in copied if "damaged" in name or name.endswith(".tmp") or name == ".rollback"]


# ── Rollback ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("damage", ["garbage", "foreign"])
def test_rollback_skips_damaged_snapshot(d, runs, damage):
    m = EnergyForecastModel(d)
    older, newest = _snapshots(d)
    if damage == "garbage":
        (newest / "energy_model.pkl").write_bytes(b"\x80")
    else:  # readable, but from another run than the metadata next to it
        _copy(["energy_model.pkl"], d, newest)
    assert m.rollback_model() is True
    assert (d / "energy_model.pkl").read_bytes() == (older / "energy_model.pkl").read_bytes()
    assert m.load_failures == {}


def test_rollback_all_damaged_changes_nothing(d):
    m = EnergyForecastModel(d)
    model, before = m.model, _files(d)
    for snapshot in _snapshots(d):
        (snapshot / "meta.pkl").unlink()
    assert m.rollback_model() is False
    assert m.model is model
    assert _files(d) == before


def test_rollback_with_damaged_quantile_file_has_no_bands(d):
    m = EnergyForecastModel(d)
    (_snapshots(d)[-1] / QUANTILE_FILES[0]).write_bytes(b"\x80")
    assert m.rollback_model() is True
    assert m.model is not None
    assert m.predict_intervals(_forecast(_frames()[1]), None) is None
    assert m.health_problems()


def test_rollback_restores_signatures(d, runs):
    m = EnergyForecastModel(d)
    second = EnergyForecastModel(runs[1])._appliance_signatures
    assert m._appliance_signatures["washer"]["total_kwh"] != second["washer"]["total_kwh"]
    assert m.rollback_model() is True
    assert m._appliance_signatures == second
    assert EnergyForecastModel(d)._appliance_signatures == second


def test_rollback_snapshot_without_signatures_keeps_current(d):
    """Snapshots made by older versions have none."""
    m = EnergyForecastModel(d)
    before = m._appliance_signatures
    (_snapshots(d)[-1] / "appliance_signatures.json").unlink(missing_ok=True)
    assert m.rollback_model() is True
    assert m._appliance_signatures == before


# ── A save that fails or stops ───────────────────────────────────────────────


class Stop(BaseException):
    """The app is killed: no error handling runs."""


def _save_until(m, monkeypatch, step: int, error: BaseException) -> tuple[bool, bool]:
    """Save, and fail at the given write; return whether that write was reached and whether the save failed."""
    real, n = storage.atomic_write, 0

    def write(path, content):
        nonlocal n
        n += 1
        if n == step:
            raise error
        real(path, content)

    with monkeypatch.context() as mp:
        mp.setattr(storage, "atomic_write", write)
        try:
            m._save({"washer": {}})
        except type(error):
            return True, True
    return n >= step, False


def _without_file_list(d) -> None:
    """Metadata as older versions wrote it."""
    meta = pickle.loads((d / "meta.pkl").read_bytes())
    del meta["files"]
    (d / "meta.pkl").write_bytes(pickle.dumps(meta))
    _write_hash(d / "meta.pkl")


@pytest.mark.parametrize("old_version", [False, True])
@pytest.mark.parametrize("error", [OSError("disk full"), Stop()], ids=["error", "stop"])
def test_interrupted_save_still_has_a_model(d, runs, tmp_path, monkeypatch, error, old_version):
    if old_version:
        _without_file_list(d)
    other = EnergyForecastModel(shutil.copytree(runs[0], tmp_path / "other")).model
    before = _files(d)
    monkeypatch.setattr(model_mod, "datetime", _clock(10))  # later than the snapshots of the fixture
    step = 0
    while True:
        step += 1
        folder = shutil.copytree(d, tmp_path / f"step{step}")
        m = EnergyForecastModel(folder)
        m.model, m.last_mae = other, 123.0
        reached, failed = _save_until(m, monkeypatch, step, error)
        if not reached:
            break
        served = EnergyForecastModel(folder)
        assert served.model is not None, step
        assert served.last_mae in (123.0, EnergyForecastModel(d).last_mae)
        assert (served.last_mae == 123.0) == (pickle.dumps(served.model) == pickle.dumps(other)), step
        if isinstance(error, OSError) and failed:
            assert {k: v for k, v in _files(folder).items() if "archive" not in k} == before, step
            assert len(_snapshots(folder)) == len(_snapshots(d)), step
    assert step > 6


def test_start_from_a_snapshot_still_asks_for_a_retrain(d):
    (d / "energy_model.pkl").write_bytes(b"damaged")
    served = EnergyForecastModel(d)
    assert served.model is not None
    assert any("snapshot" in reason for reason in served.retrain_reasons())
    _train(served, 1.5)
    assert served.retrain_reasons() == []


def test_failed_saves_keep_the_snapshots(d, monkeypatch):
    usable = [s.name for s in _snapshots(d)]
    m = EnergyForecastModel(d)
    for n in range(4):
        monkeypatch.setattr(model_mod, "datetime", _clock(10 + n))
        assert _save_until(m, monkeypatch, 5, OSError("disk full")) == (True, True)
    assert [s.name for s in _snapshots(d)] == usable
    assert m.rollback_model()


def test_unusable_set_is_not_archived(d):
    m = EnergyForecastModel(d)
    (d / "energy_model.pkl").write_bytes(b"damaged")
    before = _snapshots(d)
    m._save()
    assert _snapshots(d) == before


def test_full_disk_at_the_first_save_after_an_update_keeps_the_model(d, monkeypatch):
    """Neither the archive nor the new files can be written: the old metadata must stay."""
    _without_file_list(d)
    m = EnergyForecastModel(d)

    def full(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(model_mod.shutil, "copy2", full)
    monkeypatch.setattr(storage, "atomic_write", full)
    with pytest.raises(OSError):
        m._save({"washer": {}})
    monkeypatch.undo()
    served = EnergyForecastModel(d)
    assert served.model is not None and served.load_failures == {}


def test_failed_archive_copy_leaves_no_folder(d, monkeypatch):
    before = _snapshots(d)
    m = EnergyForecastModel(d)
    with monkeypatch.context() as mp:
        mp.setattr(model_mod.shutil, "copy2", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
        m._save()
    assert _snapshots(d) == before


@pytest.mark.parametrize("error", [OSError("disk full"), Stop()], ids=["error", "stop"])
def test_second_metadata_write_cannot_lose_the_model(d, monkeypatch, error):
    """The band files are complete by then, and the main model was already saved."""
    real = storage.atomic_write
    for step in (1, 2):
        m, n = EnergyForecastModel(d), 0
        m._files = pickle.loads((d / "meta.pkl").read_bytes())["files"]  # as at the end of a training

        def write(path, content, step=step):
            nonlocal n
            n += 1
            if n == step:
                raise error
            real(path, content)

        with monkeypatch.context() as mp:
            mp.setattr(storage, "atomic_write", write)
            with pytest.raises(type(error)):
                m._save_meta()
        assert EnergyForecastModel(d).load_failures == {}, step
