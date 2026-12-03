"""Public-repo leak guard: fail on credential defaults, tokens, private IPs, e-mail addresses, local denylist
literals, and data files in code directories.

Usage: python scripts/check_public_hygiene.py FILE...   (pre-commit hook `public-hygiene`; exit 1 on any finding)

This repository is public, and a pushed commit cannot be taken back. `tests/test_public_hygiene.py` runs the same
checks over `git ls-files` in CI. `.hygiene-denylist` (gitignored, one literal per line, `#` comments) holds
private strings that must never appear in a tracked file, such as names, postal codes or real coordinates. It is
read when present, so CI runs the generic rules only.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

SCRIPT_META = {
    "lifecycle": "dev",
    "purpose": "public-repo leak guard (pre-commit hook + CI test)",
    "reads": "the given files, .hygiene-denylist",
    "writes": "nothing",
    "creds": [],
    "live_writes": False,
}

RULES: dict[str, re.Pattern] = {
    "credential_default": re.compile(
        # \\? also catches the JSON-escaped form inside notebooks: getenv(\"SMB_USER\", \"x\")
        r"(?:getenv|environ\.get)\(\s*\\?['\"][A-Z0-9_]*(?:USER|PASS|TOKEN|KEY|SECRET)[A-Z0-9_]*\\?['\"]"
        r"\s*,\s*\\?['\"][^'\"\\]+\\?['\"]"
    ),
    "token": re.compile(r"eyJ[A-Za-z0-9_-]{20,}"),
    "private_ip": re.compile(r"\b(?:192\.168|10\.\d{1,3})\.\d{1,3}\.\d{1,3}\b"),
    "email": re.compile(r"\b(?!noreply@)[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"),
}
FORBIDDEN_PATH = re.compile(
    r"^data/"
    r"|^apps/apps\.yaml$"
    r"|^scripts/local/"
    r"|^(?:scripts|backtest)/(?!.*\.(?:py|sh|md)$).+"
    r"|^(?!tests/fixtures/).*\.pkl(?:\.gz)?$"
)
# These files must spell out the patterns they test.
EXEMPT_CONTENT = {"scripts/check_public_hygiene.py", "tests/test_public_hygiene.py"}
DENYLIST = ".hygiene-denylist"


def _main_worktree(root: Path) -> Path | None:
    try:
        common = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return Path(common).parent


def load_denylist(root: Path) -> list[str]:
    """Literals from `<root>/.hygiene-denylist` and from the main checkout's copy: the file is gitignored, so a new
    worktree has none of its own."""
    out: list[str] = []
    for base in dict.fromkeys(p for p in (Path(root), _main_worktree(Path(root))) if p is not None):
        path = base / DENYLIST
        if path.is_file():
            lines = (line.strip() for line in path.read_text().splitlines())
            out += [line for line in lines if line and not line.startswith("#") and line not in out]
    return out


def check_file(path: str, text: str, denylist: list[str]) -> list[str]:
    """Violations as '<path>:<line>: <rule>' (line 0 for a forbidden path)."""
    out = [f"{path}:0: forbidden_path"] if FORBIDDEN_PATH.search(path) else []
    if path in EXEMPT_CONTENT:
        return out
    for n, line in enumerate(text.splitlines(), 1):
        out += [f"{path}:{n}: {name}" for name, rx in RULES.items() if rx.search(line)]
        out += [f"{path}:{n}: denylist" for lit in denylist if lit in line][:1]
    return out


def main(argv: list[str]) -> int:
    denylist = load_denylist(Path.cwd())
    found = []
    for name in argv:
        p = Path(name)
        text = p.read_text(errors="ignore") if p.is_file() else ""
        found += check_file(p.as_posix(), text, denylist)
    for f in found:
        print(f)
    if found:
        print("public-hygiene: this repo is public - remove the finding (see scripts/check_public_hygiene.py)")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
