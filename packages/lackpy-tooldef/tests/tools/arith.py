from tooldef import tool

@tool
def quotient(a: int, b: int) -> int:
    """Floor division of two whole numbers."""
    return a // b

@tool
def remainder(a: int, b: int) -> int:
    """The remainder of a division; its sign follows the divisor."""
    return a % b

@tool
def plus(a: int, b: int) -> int:
    """a + b."""
    return a + b

@tool
def minus(a: int, b: int) -> int:
    """a - b."""
    return a - b

@tool
def times(a: int, b: int) -> int:
    """a * b."""
    return a * b

@tool
def total(xs: list[int]) -> int:
    """The sum of a list."""
    return sum(xs)
