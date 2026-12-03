#!/usr/bin/env python3
"""Pull hef's runtime data from HA via Samba into the local data/ directory (read-only on HA).

Usage: python -I scripts/pull_ha_data.py [--data-dir DIR] [--only {fixed,caches,models,captures} ...]

The data directory defaults to the main checkout's data/, even when run from a worktree such as
`.worktrees/train` (see `_share.default_data_dir`). Rules per file:
  * energy_history.csv: replaced (HA's weekly compaction legitimately rewrites it), unless it regressed (fewer than
    90 % of the local rows, a later first or an earlier last timestamp). A regressed remote never replaces the
    local copy: it is saved as `<name>.remote-<UTC ts>` and a WARNING is printed. The replaced local file is kept
    as `<name>.prev`.
  * regime_log.jsonl: append-only, so a smaller remote counts as regressed (same handling).
  * pred_history.json: replaced (HA keeps 30 days), then merged into `pred_history_archive_<basis>.json`, which
    keeps older hours. Inside live's window, live is authoritative, so evicted actuals leave the archive too.
  * apps.yaml, cache CSVs, models/: replaced.
  * captures/{retrain,predict}/: incremental; the sidecar `.json` is written last and marks a capture complete.
All local writes go to `.part` first and are then moved into place with os.replace.

Exit: 0 ok (WARNING lines may still be printed), 1 a capture folder could not be listed or a capture was skipped,
2 NO-CREDENTIAL, 3 connection failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "apps")]  # works under `python -I`

import _share  # noqa: E402

SCRIPT_META = {
    "lifecycle": "pull",
    "purpose": "copy hef's history, caches, models and live captures; keep a long-term forecast archive",
    "reads": "Samba addon_configs (listPath, retrieveFile)",
    "writes": "data/ of the main checkout (or --data-dir); atomic, regressed history never replaces local",
    "creds": ["EM_SMB_USER", "EM_SMB_PASSWORD"],
    "cadence": "weekly (/pm A.9); captures every 6 h (backtest/shadow_nightly.sh)",
    "live_writes": False,
}

GROUPS = ("fixed", "caches", "models", "captures")
CACHE_PREFIXES = ("sub_", "ev_", "heating_active_", "climate_", "dhw_", "physics_")
CACHE_NAMES = ("solar_production.csv", "grid_export.csv", "battery_charge.csv", "battery_discharge.csv")
MODEL_SUFFIXES = (".pkl", ".sha256", ".json")
PRED_SECTIONS = ("pred", "actuals", "bands")
MIN_ROW_SHARE = 0.9


def _ts_now() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _csv_span(data: bytes) -> tuple[int, str, str] | None:
    """(rows, first, last) of a CSV whose first column is a timestamp; None when it has no data rows."""
    stamps = [line.split(",", 1)[0][:19] for line in data.decode(errors="replace").splitlines()[1:] if line.strip()]
    return (len(stamps), min(stamps), max(stamps)) if stamps else None


def history_regressed(local: bytes, remote: bytes) -> str | None:
    """Why the remote energy history is worse than the local copy, or None."""
    old, new = _csv_span(local), _csv_span(remote)
    if old is None:
        return None
    if new is None or new[0] < MIN_ROW_SHARE * old[0]:
        return f"rows {new[0] if new else 0} < {MIN_ROW_SHARE:.0%} of {old[0]}"
    if new[1] > old[1]:
        return f"first timestamp {new[1]} later than {old[1]}"
    if new[2] < old[2]:
        return f"last timestamp {new[2]} earlier than {old[2]}"
    return None


def archive_name(basis: str) -> str:
    return f"pred_history_archive_{basis}.json"


def merge_pred_archive(archive: dict, live: dict) -> dict:
    """Archive + live pred_history. Keys before live's window come from the archive; inside it live is
    authoritative (an evicted or re-scored actual follows live). Missing sections count as {}."""
    keys = [k for s in ("pred", "actuals") for k in (live.get(s) or {})]
    start = min(keys) if keys else None
    out = {k: v for k, v in archive.items() if k not in PRED_SECTIONS}
    out.update({k: v for k, v in live.items() if k not in PRED_SECTIONS})
    for s in PRED_SECTIONS:
        old = {k: v for k, v in (archive.get(s) or {}).items() if start is None or k < start}
        out[s] = {**old, **(live.get(s) or {})}
    return out


def _store_checked(name: str, local: Path, data: bytes, reason: str | None, warnings: list[str]) -> None:
    if reason:
        side = local.with_name(f"{name}.remote-{_ts_now()}")
        side.write_bytes(data)
        msg = f"WARNING: remote {name} regressed ({reason}) - local copy kept, remote saved as {side.name}"
        print(msg)
        warnings.append(msg)
        return
    if local.exists():
        _share.write_atomic(local.with_name(f"{name}.prev"), local.read_bytes())
    _share.write_atomic(local, data)
    print(f"  downloaded {name} ({len(data):,} bytes)")


def pull_fixed(conn, data: Path, warnings: list[str]) -> None:
    for name in ("energy_history.csv", "regime_log.jsonl", "pred_history.json", "apps.yaml"):
        remote = f"{_share.AD_BASE}/apps.yaml" if name == "apps.yaml" else f"{_share.FORECAST_REMOTE}/{name}"
        try:
            blob = _share.retrieve(conn, remote)
        except Exception as exc:  # noqa: BLE001 - one missing file must not stop the others
            print(f"  SKIP {name}: {exc}")
            continue
        local = data / name
        old = local.read_bytes() if local.exists() else b""
        if name == "energy_history.csv":
            _store_checked(name, local, blob, history_regressed(old, blob), warnings)
        elif name == "regime_log.jsonl":
            reason = f"{len(blob)} bytes < local {len(old)}" if len(blob) < len(old) else None
            _store_checked(name, local, blob, reason, warnings)
        elif name == "pred_history.json":
            try:
                live = json.loads(blob)
            except ValueError as exc:
                _store_checked(name, local, blob, f"not valid JSON: {exc}", warnings)
                continue
            _share.write_atomic(local, blob)
            print(f"  downloaded {name} ({len(blob):,} bytes)")
            _archive_pred(data, live)
        else:
            _share.write_atomic(local, blob)
            print(f"  downloaded {name} ({len(blob):,} bytes)")


def _archive_pred(data: Path, live: dict) -> None:
    path = data / archive_name(live.get("actuals_basis") or "unknown")
    archive = json.loads(path.read_text()) if path.exists() else {}
    merged = merge_pred_archive(archive, live)
    _share.write_atomic(path, json.dumps(merged, sort_keys=True).encode())
    print(f"  archived {len(merged['pred'])} forecast hours in {path.name}")


def pull_caches(conn, data: Path) -> None:
    entries = _share.list_entries(conn, _share.FORECAST_REMOTE)
    if entries is None:
        print("  Could not list the remote energy_forecast directory")
        return
    names = [
        n
        for n, _s, is_dir in entries
        if not is_dir and n.endswith(".csv") and (n.startswith(CACHE_PREFIXES) or n in CACHE_NAMES)
    ]
    for name in names:
        blob = _share.retrieve(conn, f"{_share.FORECAST_REMOTE}/{name}")
        _share.write_atomic(data / name, blob)
        print(f"  downloaded {name} ({len(blob):,} bytes)")
    if not names:
        print("  (no cache CSVs found)")


def pull_models(conn, data: Path) -> None:
    entries = _share.list_entries(conn, _share.MODELS_REMOTE)
    if entries is None:
        print("  Could not list the remote models/ directory")
        return
    for name in (n for n, _s, is_dir in entries if not is_dir and n.endswith(MODEL_SUFFIXES)):
        blob = _share.retrieve(conn, f"{_share.MODELS_REMOTE}/{name}")
        _share.write_atomic(data / "models" / name, blob)
        print(f"  downloaded models/{name} ({len(blob):,} bytes)")


def _capture_complete(local: Path, cid: str, listing: dict[str, list[tuple[str, int]]]) -> bool:
    """Complete = sidecar and payload present, and every remote file of the .ref/.pre folders present locally with
    the remote size. A copy interrupted mid-folder, or taken while HA was still filling the folder, is fetched
    again."""
    if not (local / f"{cid}.json").exists() or not (local / f"{cid}.pkl.gz").exists():
        return False
    for d, files in listing.items():
        if not (local / d).is_dir():
            return False
        if any(not (local / d / f).is_file() or (local / d / f).stat().st_size != size for f, size in files):
            return False
    return True


def pull_captures(conn, data: Path) -> bool:
    """Incrementally copy live input captures. False when a folder cannot be listed or a capture was skipped."""
    ok = True
    for kind in ("retrain", "predict"):
        remote = f"{_share.CAPTURES_REMOTE}/{kind}"
        entries = _share.list_entries(conn, remote)
        if entries is None:
            print(f"  ERROR: cannot list captures/{kind}/ on HA")
            ok = False
            continue
        names = {n for n, _s, _d in entries}
        local = data / "captures" / kind
        local.mkdir(parents=True, exist_ok=True)
        new = 0
        for sidecar in sorted(n for n in names if n.endswith(".json")):
            cid = sidecar[: -len(".json")]
            # .ref = post-retrain reference, .pre = pre-train model snapshot (since alpha-38)
            subdirs = [f"{cid}{ext}" for ext in (".ref", ".pre") if f"{cid}{ext}" in names]
            listing = {
                d: [(f, size) for f, size, is_dir in _share.list_entries(conn, f"{remote}/{d}") or [] if not is_dir]
                for d in subdirs
            }
            if _capture_complete(local, cid, listing):
                continue
            try:
                _share.write_atomic(local / f"{cid}.pkl.gz", _share.retrieve(conn, f"{remote}/{cid}.pkl.gz"))
                for d, files in listing.items():
                    (local / d).mkdir(parents=True, exist_ok=True)  # also when empty, so it counts as complete
                    for f, _size in files:
                        _share.write_atomic(local / d / f, _share.retrieve(conn, f"{remote}/{d}/{f}"))
                _share.write_atomic(local / f"{cid}.json", _share.retrieve(conn, f"{remote}/{cid}.json"))  # last
                new += 1
            except Exception as exc:  # noqa: BLE001 - one broken capture must not stop the rest
                print(f"  SKIP captures/{kind}/{cid}: {exc}")
                ok = False
        print(f"  captures/{kind}: {new} new")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=None, help="default: the main checkout's data/")
    ap.add_argument("--only", nargs="+", choices=GROUPS, help="subset of the groups (default: all)")
    a = ap.parse_args(argv)
    data = a.data_dir or _share.default_data_dir()
    groups = a.only or GROUPS
    try:
        conn = _share.connect("pull-script")
    except _share.NoCredential as exc:
        print(exc, file=sys.stderr)
        return 2
    except _share.ShareError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3
    data.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    ok = True
    try:
        if "fixed" in groups:
            pull_fixed(conn, data, warnings)
        if "caches" in groups:
            pull_caches(conn, data)
        if "models" in groups:
            pull_models(conn, data)
        if "captures" in groups:
            ok = pull_captures(conn, data)
    finally:
        conn.close()
    print(f"Files saved to: {data}" + (f" ({len(warnings)} WARNING)" if warnings else ""))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
