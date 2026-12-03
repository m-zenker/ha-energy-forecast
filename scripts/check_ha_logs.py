#!/usr/bin/env python3
"""Fetch AppDaemon logs from the HA Supervisor API and check for errors/warnings.

Credentials loaded from environment variables:
  EM_HA_TOKEN     — Home Assistant long-lived access token
"""

import datetime
import os
import pathlib
import re
import sys
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "apps")]  # works under `python -I`

import _share  # noqa: E402

SCRIPT_META = {
    "lifecycle": "check",
    "purpose": "append new AppDaemon log errors/warnings to logs/ha_errors.md",
    "reads": "HA add-on logs (REST proxy)",
    "writes": "logs/ha_errors.md and logs/.watermark of the main checkout",
    "creds": ["EM_HA_TOKEN"],
    "live_writes": False,
}

HA_URL = "http://homeassistant:8123/api/hassio/addons/a0d7b954_appdaemon/logs"
TOKEN = os.getenv("EM_HA_TOKEN")

LOG_DIR = _share.default_data_dir().parent / "logs"
LOG_FILE = LOG_DIR / "ha_errors.md"
WATERMARK_FILE = LOG_DIR / ".watermark"

FILTER_TERMS = ("error", "warning", "exception", "traceback", "critical")

# Matches the leading timestamp on AppDaemon log lines, e.g.:
#   2026-03-26 20:37:42.202194
#   2026-03-26 20:38:05.651
_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")


def _parse_line_ts(line: str) -> datetime.datetime | None:
    m = _TS_RE.match(line)
    if m:
        try:
            return datetime.datetime.fromisoformat(m.group(1))
        except ValueError:
            pass
    return None


def _load_watermark() -> datetime.datetime | None:
    if WATERMARK_FILE.exists():
        try:
            return datetime.datetime.fromisoformat(WATERMARK_FILE.read_text().strip())
        except ValueError:
            pass
    return None


def _save_watermark(ts: datetime.datetime) -> None:
    WATERMARK_FILE.write_text(ts.isoformat())


def main():
    if not TOKEN:
        print("Error: EM_HA_TOKEN environment variable not set", file=sys.stderr)
        sys.exit(1)

    now = datetime.datetime.now()
    run_ts = now.strftime("%Y-%m-%d %H:%M")
    watermark = _load_watermark()

    req = urllib.request.Request(
        HA_URL,
        headers={"Authorization": f"Bearer {TOKEN}", "Accept": "text/plain"},
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        entry = f"\n## {run_ts} — fetch failed: HTTP {e.code}\n"
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a") as f:
            f.write(entry)
        print(entry.strip(), file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        entry = f"\n## {run_ts} — fetch failed: {e}\n"
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a") as f:
            f.write(entry)
        print(entry.strip(), file=sys.stderr)
        sys.exit(1)

    # Filter to lines newer than the watermark, then apply error/warning filter.
    # Lines without a parseable timestamp are kept only when no watermark exists
    # (i.e. first run — include everything).
    matches = []
    for line in raw.splitlines():
        line_ts = _parse_line_ts(line)
        if watermark is not None:
            if line_ts is None:
                continue  # untimestamp'd lines (pip noise) — skip on incremental runs
            if line_ts <= watermark:
                continue
        if any(term in line.lower() for term in FILTER_TERMS):
            matches.append(line)

    wm_note = f" (since {watermark.strftime('%Y-%m-%d %H:%M')})" if watermark else " (first run)"
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a") as f:
        if matches:
            f.write(f"\n## {run_ts}{wm_note} — {len(matches)} line(s)\n\n")
            for line in matches:
                f.write(f"    {line}\n")
        else:
            f.write(f"\n## {run_ts}{wm_note} — clean\n")

    _save_watermark(now)
    print(f"[{run_ts}]{wm_note} {f'{len(matches)} issue(s) logged' if matches else 'clean'}")


if __name__ == "__main__":
    main()
