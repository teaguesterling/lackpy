from tooldef import tool, Record, fail, flag, Literal, unique, store
from dev import dev, running, stop, installed_ids, ensure_loaded, device_lock

saved = store("saved-models", list[str], default=[], per=dev)

class StateAnswer(Record):
    models: list[str]
    unloaded: list[str] = []
    loaded: list[str] = []

@tool(effect="control", exit={"no-room": 1})
def state(action: Literal["show", "save", "load"] = "show") -> StateAnswer:
    """Show, save or restore the set of loaded models."""
    if action == "show":
        return StateAnswer(models=running().running)
    if action == "save":
        now = running().running
        saved.set(now)
        return StateAnswer(models=now)
    want = unique(saved.get())
    if len(want) == 0:
        fail("empty", "nothing to load; that would unload every model")
    with device_lock():
        now = running().running
        missing = [m for m in want if m not in now]
        have = installed_ids()
        for m in missing:
            if m not in have:
                fail("not-installed", f"{m} is not installed")
        gone = [m for m in now if m not in want]
        for m in gone:
            stop(m)
        for m in missing:
            ensure_loaded(m)
        up = running().running
    out = [m for m in want if m not in up]
    names = ", ".join(out)
    if len(out) > 0:
        flag("no-room", f"the set does not fit: the device unloaded {names}")
    return StateAnswer(models=want, unloaded=gone, loaded=missing)
