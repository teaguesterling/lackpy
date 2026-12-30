from typing import Annotated
from tooldef import tool, Record, H
from llm import ps

class Up(Record):
    name: Annotated[str, H(label="Model")]
    size: Annotated[int, H(label="Size", unit="bytes")]
    vram: Annotated[int, H(label="In GPU memory", unit="bytes")]
    expires: Annotated[str, H(label="Unloads at")]
    on_gpu: bool

@tool(columns=["name", "size", "vram", "expires"])
def running() -> list[Up]:
    """The models that are loaded now, in the order the server lists them."""
    return [Up(name=m.name, size=m.size, vram=m.size_vram, expires=m.expires_at, on_gpu=m.size_vram > 0)
            for m in ps().models]
