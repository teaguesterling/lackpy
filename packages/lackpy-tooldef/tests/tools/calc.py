from tooldef import tool, Record, sort_by, pad

class Item(Record):
    name: str

class Calc(Record):
    floor: int
    rem: int
    size: int
    padded: str
    order: list[str]
    picked: str

@tool
def calc(a: int, b: int, text: str, names: list[str], at: int) -> Calc:
    """Integer division, remainder, text length, padding, string order and indexing: where a second language can differ."""
    items = [Item(name=n) for n in names]
    return Calc(floor=a // b, rem=a % b, size=len(text), padded=pad(a, 5),
                order=[i.name for i in sort_by(items, "name")], picked=names[at])
