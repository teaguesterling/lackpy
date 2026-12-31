from tooldef import tool, sqrt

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

@tool
def ratio(a: int, b: int) -> float:
    """a / b as a float."""
    return a / b

@tool
def root(x: float) -> float:
    """The square root."""
    return sqrt(x)

@tool
def squared(x: float) -> float:
    """x * x; a result that is not finite fails."""
    return x * x

@tool
def fplus(a: float, b: float) -> float:
    """a + b on floats; a whole-valued float is still a float."""
    return a + b

@tool
def fmul(a: float, b: float) -> float:
    """a * b on floats."""
    return a * b

@tool
def ignores(a: int, xs: list[int]) -> int:
    """Uses none of its arguments; a call still checks each int against the safe range."""
    return 1
