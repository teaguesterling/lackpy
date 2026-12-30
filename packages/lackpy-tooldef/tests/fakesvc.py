"""A fake service object for generated modules: no network, no device. request() matches (method, path) to a route."""
import contextlib
from types import SimpleNamespace


class FakeSvc:
    def __init__(self, routes):
        self.routes, self.log = dict(routes), []

    def request(self, method, base, path, query=None, json=None, multipart=None, headers=None, timeout=None, stream=None):
        self.log.append({"method": method, "base": base, "path": path, "query": query, "json": json,
                         "multipart": multipart, "timeout": timeout, "stream": stream})
        r = self.routes.get((method, path))
        if r is None:
            return 404, {"error": "no route"}
        if callable(r):
            r = r(len([l for l in self.log if l["path"] == path]), json)
        if isinstance(r, Exception):
            raise r
        return r


class Clock:
    """A fake clock: sleep() moves it, so a poll loop runs in no time."""
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


def adapters(**fns):
    """Adapters for a run: plain functions by name; a scope adapter is a contextmanager function."""
    base = {"is_role": lambda name: name in ("fast", "tts", "asr"),
            "model_roles": lambda role: [role], }
    base.update(fns)
    return SimpleNamespace(**base)


def recording_lock(events):
    @contextlib.contextmanager
    def device_lock():
        events.append("lock")
        try:
            yield
        finally:
            events.append("unlock")
    return device_lock
