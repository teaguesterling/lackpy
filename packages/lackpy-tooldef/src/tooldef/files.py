"""File binding for a store. Python only; the generated module does not import it, the caller hands an instance to run(stores=).

A value store is one JSON file. A list store is JSON lines: append is one write on a file opened for append, and set
writes a temp file in the same folder, then renames it. A crash before the rename leaves the old file whole.
"""
import contextlib, fcntl, json, os, pathlib, tempfile

from .rt import StoreError


def _safe(part):
    """A store name or a per-key part: no path, no reserved or hidden name, no control character."""
    ok = isinstance(part, str) and part and part[0] not in "_." and not any(c in "/\\" or ord(c) < 32 or ord(c) == 127 for c in part)
    if not ok:
        raise StoreError("store", f"{part!r} is not a safe store name")
    return part


class FileStore:
    def __init__(self, root, per=None):
        """`per` maps a service name (the `per=` of a store) to the key part for this run, such as one device name."""
        self.root, self.per = pathlib.Path(root), dict(per or {})

    def runtime_root(self):
        """The folder for run-time files, such as a lock. A store name or a per-key part never starts with a dot, so no store can use it."""
        return self.root / ".run"

    def _path(self, name, per, is_list):
        folder = self.root
        if per is not None:
            if per not in self.per:
                raise StoreError("store", f"no value was given for per={per}")
            folder = folder / _safe(self.per[per])
        return folder / (_safe(name) + (".jsonl" if is_list else ".json"))

    def get(self, name, per, is_list):
        try:
            text = self._path(name, per, is_list).read_text()
        except FileNotFoundError:
            return None
        return [json.loads(line) for line in text.splitlines() if line.strip()] if is_list else json.loads(text)

    def set(self, name, per, value, is_list):
        path = self._path(name, per, is_list)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = "".join(json.dumps(x) + "\n" for x in value) if is_list else json.dumps(value)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def append(self, name, per, item):
        path = self._path(name, per, True)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o640)
        try:
            os.write(fd, (json.dumps(item) + "\n").encode())
        finally:
            os.close(fd)


def file_lock(runtime_root, name):
    """The lock adapter for the file binding: a scope adapter that holds `<runtime_root>/<name>.lock` with flock.
    Build it with `FileStore.runtime_root()` and pass it to run(adapters=...) under the adapter's name. The lock is per host."""
    path = pathlib.Path(runtime_root) / (_safe(name) + ".lock")

    @contextlib.contextmanager
    def lock():
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o640)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)                      # closing the descriptor releases the lock
    return lock
