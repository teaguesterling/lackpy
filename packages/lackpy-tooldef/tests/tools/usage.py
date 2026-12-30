from typing import Annotated
from tooldef import tool, fn, Record, H, entries, unique, sum, sort_by, iso_date
from dev import week_usage, Count

class UsageRow(Record):
    model: Annotated[str, H(label="Model")]
    requests: Annotated[int, H(label="Requests", unit="requests")]
    prompt: Annotated[int, H(label="Prompt tokens", unit="tokens")]
    completion: Annotated[int, H(label="Completion tokens", unit="tokens")]
    total: Annotated[int, H(label="Total tokens", unit="tokens")]

@fn
def model_row(name: str, days: list[dict[str, Count]]) -> UsageRow:
    hits = [c.value for day in days for c in entries(day) if c.key == name]
    p = sum([h.prompt_tokens for h in hits])
    k = sum([h.completion_tokens for h in hits])
    return UsageRow(model=name, requests=sum([h.request_count for h in hits]), prompt=p, completion=k, total=p + k)

@tool(columns=["model", "requests", "prompt", "completion", "total"])
def usage() -> list[UsageRow]:
    """Tokens per model over the last 7 days, the largest first."""
    days = [d.value for d in entries(week_usage(iso_date(days_ago=6)))]
    names = unique([m.key for day in days for m in entries(day)])
    return sort_by([model_row(n, days) for n in names], "total", reverse=True)
