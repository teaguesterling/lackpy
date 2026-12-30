from tooldef import tool, Record, flag, coalesce
from dev import unload_candidate, running, resolve_model, Candidate

class FitAnswer(Record):
    model: str
    loaded: bool
    fits: bool
    need: int
    free: int
    unloads: list[str]

@tool(exit={"no-room": 1})
def fits(model: str) -> FitAnswer:
    """Would this model load without unloading another?"""
    mid = resolve_model(model)
    fit = unload_candidate(mid)
    loaded = mid in running().running
    gone = coalesce(fit.model_id, [coalesce(fit.candidate, Candidate()).model_id])
    if fit.unload_required and not loaded:
        flag("no-room", f"{mid} needs {fit.npu_required}% of the NPU, {fit.npu_available}% is free")
    return FitAnswer(model=mid, loaded=loaded, fits=not fit.unload_required,
                     need=fit.npu_required, free=fit.npu_available, unloads=gone)
