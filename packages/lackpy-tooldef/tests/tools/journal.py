from tooldef import tool, store

journal = store("journal", list[str], default=[], best_effort=True)
strict = store("strict-journal", list[str], default=[])

@tool
def log_it(text: str) -> int:
    """Append to a best-effort list store: a failed append is a note, and the tool goes on."""
    journal.append(text)
    return 7

@tool
def log_strict(text: str) -> int:
    """Append to a list store that is not best-effort: a failed append fails the tool."""
    strict.append(text)
    return 7

@tool
def read_journal() -> list[str]:
    """Read a best-effort store: best_effort covers append only."""
    return journal.get()

@tool
def save_journal(items: list[str]) -> int:
    """Set a best-effort store: best_effort covers append only."""
    journal.set(items)
    return len(items)
