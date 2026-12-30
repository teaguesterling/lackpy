from tooldef import tool

@tool
def quotient(a: int, b: int) -> int:
    """Floor division of two whole numbers."""
    return a // b

@tool
def remainder(a: int, b: int) -> int:
    """The remainder of a division; its sign follows the divisor."""
    return a % b
