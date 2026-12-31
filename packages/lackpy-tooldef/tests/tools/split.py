from tooldef import tool

@tool
def cut(text: str, sep: str) -> list[str]:
    """The parts of a text between a separator."""
    return text.split(sep)
