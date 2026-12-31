"""R101: a service reply that does not decode, and a transport that fails, give failure messages built from outside data."""
from tooldef import tool, service, get

probe = service("probe", bases={"api": "{addr}"}, config={"addr": str}, timeout=10, errors={})

@probe.op
def table_op() -> dict[str, int]:
    return get("api", "/table")

@tool
def table() -> dict[str, int]:
    """Counts by name."""
    return table_op()

@tool
def double(a: float | None = None) -> float:
    """Twice a, or 0.0 when none."""
    if a is None:
        return 0.0
    return a + a
