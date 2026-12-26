"""Paths, hashing and write-once files shared by the R2, R5 and R8 tooling."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import sys
import tempfile

sys.dont_write_bytecode = True
PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[1]
PI = ROOT / "PI-B&B"
STUDY = ROOT / "results/deployment_aware_pi_v1"
EXTERNAL = ROOT / "data/external/hadj_salem_2025_v3"
RESULTS = ROOT / "results/r2_r5_r8_v1"
CATALOG = PI / "data/catalog.csv"

for _path in (PI / "scripts", ROOT / "router"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
from prepare_benchmarks import canonical_bytes, read_canonical  # noqa: E402,F401


class ProtocolError(ValueError):
    """Evidence or inputs break the agreed protocol. The affected work must stop."""


class Blocked(ProtocolError):
    """A required later input does not exist yet."""


def require(condition, message, error=ProtocolError):
    if not condition:
        raise error(message)


def router():
    """The canonical router helpers. Imported late because they need psutil."""
    import run_cbb
    return run_cbb


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return sha_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def is_sha(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")


def _unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _nonfinite(token):
    raise ProtocolError(f"Nonfinite JSON number: {token}")


def loads(data):
    try:
        return json.loads(data, object_pairs_hook=_unique, parse_constant=_nonfinite)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ProtocolError(f"Invalid JSON: {error}") from error


def read(path):
    return loads(Path(path).read_bytes())


def dumps(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def csv_bytes(columns, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def freeze(path, content):
    """Write once. An existing file must already hold exactly these bytes."""
    path = Path(path)
    content = content if isinstance(content, bytes) else dumps(content)
    if path.exists():
        require(path.read_bytes() == content, f"Refusing to overwrite a different frozen file: {path}")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
    return True


def inside(root, relative):
    """Resolve a stored POSIX path without letting it leave its root."""
    require(isinstance(relative, str), "Stored path must be text")
    pure = PurePosixPath(relative)
    require("\\" not in relative and ":" not in relative and not pure.is_absolute()
            and ".." not in pure.parts and pure.as_posix() == relative, f"Unsafe relative path: {relative}")
    return Path(root).joinpath(*pure.parts)
