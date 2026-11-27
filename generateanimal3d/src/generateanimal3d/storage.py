"""Atomic JSON, content provenance, and OS-released locks; no database daemon."""
import hashlib
import json
import os
from pathlib import Path
from contextlib import contextmanager


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def inside(root, relative):
    root = Path(root).resolve()
    if Path(relative).is_absolute():
        raise ValueError("Expected a relative artifact path")
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise ValueError("Artifact path escapes task directory")
    return target


def inventory(root, paths):
    root = Path(root).resolve()
    result = []
    for path in sorted(set(Path(p).resolve() for p in paths)):
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Invalid output artifact: {path}")
        result.append({"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size,
                       "sha256": digest(path)})
    return result


def verify(root, artifacts):
    try:
        return all((p := inside(root, a["path"])).is_file() and p.stat().st_size == a["bytes"]
                   and digest(p) == a["sha256"] for a in artifacts)
    except (OSError, ValueError, KeyError, TypeError):
        return False


class BusyError(RuntimeError):
    pass


@contextmanager
def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, BlockingIOError) as exc:
            raise BusyError(f"Already running: {path}") from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)
