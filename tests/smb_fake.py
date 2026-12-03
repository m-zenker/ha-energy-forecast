"""In-memory fake of pysmb's SMBConnection surface for tests of the SMB-backed scripts
(scripts/_share.py, scripts/pull_ha_data.py, scripts/deploy.py). Copied from ha-energy-manager's
tests/smb_fake.py (the repos share no code).

Implements exactly the methods callers use (retrieveFile, storeFile,
createDirectory, listPath, deleteFiles, deleteDirectory, getAttributes,
close) — pysmb itself is not imported here.
"""

from __future__ import annotations


class _Entry:
    def __init__(self, filename: str, is_directory: bool):
        self.filename = filename
        self.isDirectory = is_directory


class FakeSMBConnection:
    """In-memory fake of pysmb's SMBConnection surface."""

    def __init__(self):
        self.files: dict[str, bytes] = {}

    def retrieveFile(self, service, path, file_obj):
        if path not in self.files:
            raise FileNotFoundError(path)
        file_obj.write(self.files[path])

    def storeFile(self, service, path, file_obj):
        self.files[path] = file_obj.read()

    def createDirectory(self, service, path):
        pass  # directories are implicit in this fake — no-op

    def deleteFiles(self, service, path):
        if path not in self.files:
            raise FileNotFoundError(path)
        del self.files[path]

    def deleteDirectory(self, service, path):
        pass  # no-op — directory emptiness isn't tracked in this fake

    def getAttributes(self, service, path):
        if path not in self.files:
            raise FileNotFoundError(path)
        return object()

    def close(self):
        pass  # no-op — nothing to release in this in-memory fake

    def listPath(self, service, path):
        prefix = path.rstrip("/") + "/"
        seen_dirs: set[str] = set()
        entries: list[_Entry] = [_Entry(".", True), _Entry("..", True)]
        for full_path in self.files:
            if not full_path.startswith(prefix):
                continue
            rest = full_path[len(prefix) :]
            if "/" in rest:
                dirname = rest.split("/", 1)[0]
                if dirname not in seen_dirs:
                    seen_dirs.add(dirname)
                    entries.append(_Entry(dirname, True))
            else:
                entries.append(_Entry(rest, False))
        return entries


class SizedFakeSMBConnection(FakeSMBConnection):
    """hef extension: connect() succeeds, list entries carry file_size, a missing directory raises like pysmb,
    and fetched names are recorded."""

    def __init__(self):
        super().__init__()
        self.retrieved: list[str] = []
        self.closed = False
        self.empty_dirs: set[str] = set()  # full paths of directories that exist but hold no files

    def connect(self, *a, **k):
        return True

    def close(self):
        self.closed = True

    def listPath(self, service, path):
        path = path.rstrip("/")
        prefix = path + "/"
        if path in self.empty_dirs:
            return [_Entry(".", True), _Entry("..", True)]
        if not any(k.startswith(prefix) for k in self.files):
            raise OSError(f"no such path {path}")
        entries = super().listPath(service, path)
        known = {e.filename for e in entries}
        for d in self.empty_dirs:
            if d.startswith(prefix) and "/" not in d[len(prefix) :] and d[len(prefix) :] not in known:
                entries.append(_Entry(d[len(prefix) :], True))
        for e in entries:
            e.file_size = len(self.files.get(f"{path.rstrip('/')}/{e.filename}", b""))
        return entries

    def retrieveFile(self, service, path, file_obj):
        self.retrieved.append(path)
        return super().retrieveFile(service, path, file_obj)
