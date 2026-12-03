"""Catalogue rules for hef scripts/ (scripts/README.md, ported from ha-energy-manager): every tracked script declares SCRIPT_META, is listed in the
README, and a script that declares no live writes contains none of the live-write calls.

The write-marker check is a tripwire, not a proof: it catches the obvious calls a read-only script must never make
(Samba writes, HA service calls, POST). /pm's allow-list still needs a full-file read before a script is added.
"""

from __future__ import annotations

import ast
import pathlib
import re
import subprocess

import pytest

ROOT = pathlib.Path(__file__).parent.parent
SCRIPTS = ROOT / "scripts"
LIFECYCLES = {"lib", "pull", "score", "check", "ops", "watch", "dev"}
REQUIRED = {"lifecycle", "purpose", "reads", "writes", "creds", "live_writes"}
WRITE_MARKERS = (
    "storeFile(",
    "deleteFiles(",
    "createDirectory(",
    "deleteDirectory(",
    ".call_service(",
    'method="POST"',
    "_smb_backup",
    "SmbBackup",
    "/create",
    "config/save",
)


def _tracked() -> list[pathlib.Path]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "scripts"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        return []  # no git (e.g. an sdist): nothing to check
    return sorted(
        ROOT / f
        for f in out
        if f.endswith(".py") and f.count("/") == 1 and (ROOT / f).exists()  # top level; archive/ is exempt
    )


def _meta(path: pathlib.Path) -> dict | None:
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "SCRIPT_META" for t in node.targets):
            return ast.literal_eval(node.value)
    return None


def _code_only(src: str) -> str:
    """Source without the module docstring and comments (prose may name the write helpers it does not use)."""
    import io
    import tokenize

    doc = ast.get_docstring(ast.parse(src), clean=False)
    toks = [t for t in tokenize.generate_tokens(io.StringIO(src).readline) if t.type != tokenize.COMMENT]
    code = tokenize.untokenize(toks)
    return code.replace(doc, "", 1) if doc else code


TRACKED = _tracked() if (ROOT / ".git").exists() else []


@pytest.mark.parametrize("path", TRACKED, ids=lambda p: p.name)
def test_script_meta_complete(path):
    meta = _meta(path)
    assert meta is not None, f"{path.name}: add SCRIPT_META (scripts/README.md, 'Recipe')"
    assert REQUIRED <= set(meta), f"{path.name}: missing {sorted(REQUIRED - set(meta))}"
    assert meta["lifecycle"] in LIFECYCLES
    assert isinstance(meta["live_writes"], bool)
    assert isinstance(meta["creds"], list)
    assert meta["lifecycle"] != "lib" or path.name.startswith("_"), "helpers are named _<name>.py"
    assert meta["lifecycle"] == "lib" or not path.name.startswith("_"), "runnable scripts have no leading _"


@pytest.mark.parametrize("path", TRACKED, ids=lambda p: p.name)
def test_read_only_scripts_make_no_live_writes(path):
    meta = _meta(path) or {}
    if meta.get("live_writes", True):
        pytest.skip("declares live writes")
    src = _code_only(path.read_text())
    hits = [m for m in WRITE_MARKERS if m in src]
    assert not hits, f"{path.name} declares live_writes False but contains {hits}"


def test_readme_lists_every_tracked_script():
    readme = (SCRIPTS / "README.md").read_text()
    listed = set(re.findall(r"`([\w]+\.py)`", readme))
    missing = [p.name for p in TRACKED if p.name not in listed]
    assert not missing, f"add to scripts/README.md: {missing}"
