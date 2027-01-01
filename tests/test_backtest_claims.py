"""Claims table behind published findings: pairing, dropped days, sign, and careful wording."""

import numpy as np
import pandas as pd
import pytest

from backtest.claims import common_rows, compare, registered_arms, wording

DAY0 = pd.Timestamp("2026-01-12")  # Monday


def _rows(arm: str, offset: float, days: int = 3) -> pd.DataFrame:
    """Day-ahead rows: one origin per target day, at 00:00 the day before; the load is a constant 2 kWh/h."""
    out = []
    for d in range(days):
        day = DAY0 + pd.Timedelta(days=d)
        ts = pd.date_range(day, periods=24, freq="h")
        out.append(
            pd.DataFrame(
                {"arm": arm, "origin": day - pd.Timedelta(days=1), "ts": ts, "lead": range(24, 48), "p50": 2.0 + offset}
            )
        )
    rows = pd.concat(out, ignore_index=True)
    return rows.assign(lo=rows["p50"] - 1, hi=rows["p50"] + 1, cutoff=rows["origin"])


def _actual(days: int = 3) -> pd.Series:
    idx = pd.date_range(DAY0 - pd.Timedelta(days=14), DAY0 + pd.Timedelta(days=days), freq="h", inclusive="left")
    return pd.Series(2.0, index=idx)


def _temp() -> pd.Series:
    return pd.Series(5.0, index=pd.date_range(DAY0 - pd.Timedelta(days=14), periods=30, freq="D"))


def _compare(actual: pd.Series) -> pd.DataFrame:
    rows = pd.concat([_rows("base", 1.0), _rows("chronos2", 0.5)], ignore_index=True)
    return compare(rows, actual, _temp(), DAY0).set_index("metric")


@pytest.mark.parametrize(
    ("lo", "hi", "blocks", "want"),
    [
        (-4.1, 13.9, 12, "no clear difference"),
        (0.0, 5.0, 12, "no clear difference"),
        (-25.7, -7.2, 4, "suggestive"),
        (-25.7, -7.2, 9, "suggestive"),
        (-25.7, -7.2, 10, "clear"),
        (7.2, 25.7, 10, "clear"),
    ],
)
def test_wording(lo, hi, blocks, want):
    assert wording(lo, hi, blocks) == want


def test_common_rows_keeps_only_shared_origin_and_hour():
    base = _rows("base", 1.0)
    other = _rows("chronos2", 0.5)
    base, other = base[base["ts"] < DAY0 + pd.Timedelta(days=2)], other[other["ts"] >= DAY0 + pd.Timedelta(days=1)]
    out = common_rows(base, other)
    assert set(out["origin"]) == {DAY0}
    assert out.groupby("arm").size().to_dict() == {"base": 24, "chronos2": 24}


def test_compare_drops_and_counts_a_day_with_missing_meter_hours():
    actual = _actual()
    actual[DAY0 + pd.Timedelta(days=1) : DAY0 + pd.Timedelta(days=1, hours=2)] = np.nan
    out = _compare(actual)
    assert out.loc["mae3", "days"] == 2
    assert out.loc["mae3", "days_dropped"] == 1


def test_compare_sign_and_absolute_kwh():
    out = _compare(_actual())
    assert out.loc["mae3", "pct"] == pytest.approx(-50)
    assert out.loc["mae3", "base"] == pytest.approx(3)
    assert out.loc["abs_bias", "base"] == pytest.approx(24)
    assert out.loc["bias", "arm"] == pytest.approx(12)
    assert out.loc["mae3", "naive"] == pytest.approx(0)
    assert out.loc["mae3", "blocks"] == 1


def test_compare_gives_no_relative_change_for_signed_bias():
    out = _compare(_actual())
    assert out.loc["bias", ["pct", "lo", "hi", "wording"]].isna().all()


def test_registered_arms_include_bolt_and_the_average_of_both_models():
    out = registered_arms(_rows("base", 1.0), _rows("chronos2", 0.5), _rows("bolt", -1.0))
    assert list(out) == ["chronos2", "bolt", "ens"]
    ens = out["ens"][out["ens"]["arm"] == "ens"]
    assert ens["p50"].unique() == pytest.approx([2.75])
    assert all(set(rows["arm"]) == {"base", arm} for arm, rows in out.items())


def test_compare_ignores_days_before_since_and_counts_iso_weeks():
    rows = pd.concat([_rows("base", 1.0, days=9), _rows("chronos2", 0.5, days=9)], ignore_index=True)
    rows.loc[rows["ts"] < DAY0 + pd.Timedelta(days=1), "p50"] = 99.0
    out = compare(rows, _actual(days=9), _temp(), DAY0 + pd.Timedelta(days=1)).set_index("metric")
    assert out.loc["mae3", "days"] == 8
    assert out.loc["mae3", "blocks"] == 2
    assert out.loc["mae3", "base"] == pytest.approx(3)


def test_compare_shows_a_missing_baseline_day_instead_of_skipping_it():
    actual = _actual()
    actual[actual.index < DAY0 - pd.Timedelta(days=1)] = np.nan
    out = _compare(actual)
    assert out.loc["mae3", "days"] == 3
    assert np.isnan(out.loc["mae3", "naive"])
    assert out.loc["mae3", "base"] == pytest.approx(3)


def test_registered_arms_keep_only_shared_rows():
    out = registered_arms(_rows("base", 1.0), _rows("chronos2", 0.5), _rows("bolt", -1.0, days=2))
    assert out["bolt"].groupby("arm").size().to_dict() == {"base": 48, "bolt": 48}
