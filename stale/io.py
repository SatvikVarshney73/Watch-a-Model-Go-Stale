"""Small, atomic writes and cache identity."""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@contextmanager
def writing(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}-{os.getpid()}.tmp{path.suffix}")
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save(path, value):
    with writing(path) as tmp:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def valid(folder, identity, files):
    try:
        manifest = read(folder / "manifest.json")
        return manifest["key"] == identity and all(
            digest(folder / name) == manifest["sha256"][name] for name in files
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def commit(folder, identity, files):
    save(
        folder / "manifest.json",
        {"key": identity, "sha256": {name: digest(folder / name) for name in files}},
    )
