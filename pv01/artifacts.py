"""Small helpers for checking and publishing pipeline metadata."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, value):
    path = Path(path)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            json.dump(value, f, indent=2)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def checkpoint_identity(spec, revision=None):
    path = Path(spec)
    if not path.exists():
        return {"id": spec, "revision": revision}
    path = path.resolve()
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    identity = []
    for file in files:
        stat = file.stat()
        identity.append([str(file.relative_to(path) if path.is_dir() else file.name), stat.st_size, stat.st_mtime_ns])
    return {"path": str(path), "files": identity}
