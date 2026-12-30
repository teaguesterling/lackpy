from tooldef import tool, Record, attempt, fail, note, every, setting, store
from dev import running, start, unload_candidate, resolve_model, installed_ids

class LoadAnswer(Record):
    model: str
    loaded: bool
    waited: int

class Change(Record):
    kind: str
    model: str

changes = store("changes", list[Change], default=[])

@tool(exit={"no-room": 1})
def load(model: str, wait: int = setting("load.timeout", 180, env="LOAD_TIMEOUT")) -> LoadAnswer:
    """Load a model and wait until the device serves it."""
    id = resolve_model(model)
    if id not in installed_ids():
        fail("not-installed", f"{id} is not installed on the device")
    if id in running().running:
        return LoadAnswer(model=id, loaded=True, waited=0)
    fit = unload_candidate(id)
    if fit.unload_required:
        note(f"no room beside the loaded models: {id} needs {fit.npu_required}% of the NPU, {fit.npu_available}% free")
    changes.append(Change(kind="load", model=id))
    r = attempt(start(id))
    if r.failed and r.kind != "timeout":
        fail(r.kind, r.message)
    for tick in every(3, timeout=wait):
        if id in running().running:
            return LoadAnswer(model=id, loaded=True, waited=tick.elapsed)
    fail("load", f"{id} did not report loaded within {wait} s")
