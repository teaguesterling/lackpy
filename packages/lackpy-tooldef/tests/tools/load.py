from typing import Annotated
from tooldef import tool, Record, attempt, fail, note, every, Settings, S, store
from dev import running, start, unload_candidate, resolve_model, installed_ids

class LoadAnswer(Record):
    model: str
    loaded: bool
    waited: int

class Change(Record):
    kind: str
    model: str

changes = store("changes", list[Change], default=[])

class LoadSettings(Settings):
    wait: Annotated[int, S("load.timeout", env="LOAD_TIMEOUT")] = 180

@tool(exit={"no-room": 1})
def load(model: str, cfg: LoadSettings) -> LoadAnswer:
    """Load a model and wait until the device serves it."""
    wait = cfg.wait
    mid = resolve_model(model)
    if mid not in installed_ids():
        fail("not-installed", f"{mid} is not installed on the device")
    if mid in running().running:
        return LoadAnswer(model=mid, loaded=True, waited=0)
    fit = unload_candidate(mid)
    if fit.unload_required:
        note(f"no room beside the loaded models: {mid} needs {fit.npu_required}% of the NPU, {fit.npu_available}% free")
    changes.append(Change(kind="load", model=mid))
    r = attempt(start, mid)
    if r.failed and r.kind != "timeout":
        fail(r.kind, r.message)
    for tick in every(3, timeout=wait):
        if mid in running().running:
            return LoadAnswer(model=mid, loaded=True, waited=tick.elapsed)
    fail("load", f"{mid} did not report loaded within {wait} s")
