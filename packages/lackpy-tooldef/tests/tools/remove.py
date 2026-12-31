from tooldef import tool, Record, attempt, fail, flag, coalesce
from llm import delete_op

class Removed(Record):
    name: str
    removed: bool

@tool(effect="control", exit={"absent": 1})
def remove(name: str) -> Removed:
    """Delete an installed model. A model that is not there is a flag, not a failure."""
    r = attempt(delete_op, name)
    if r.failed and r.kind == "not-found":
        flag("absent", f"{name} is not installed")
        return Removed(name=name, removed=False)
    if r.failed:
        fail(r.kind, r.message, status=r.status)
    return Removed(name=name, removed=True)
