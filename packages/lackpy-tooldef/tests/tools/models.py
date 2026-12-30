from typing import Annotated
from tooldef import tool, Record, H, coalesce, sort_by
from llm import tags, Details

class ModelRow(Record):
    name: Annotated[str, H(label="Model")]
    size: Annotated[int, H(label="Size", unit="bytes")]
    params: Annotated[str, H(label="Parameters")]
    quant: Annotated[str, H(label="Quantization")]
    modified: Annotated[str, H(label="Modified")]

@tool(columns=["name", "size", "params", "quant", "modified"])
def models() -> list[ModelRow]:
    """The models installed on the server, the largest first."""
    rows = [ModelRow(name=m.name, size=m.size, params=coalesce(m.details, Details()).parameter_size,
                     quant=coalesce(m.details, Details()).quantization_level, modified=m.modified_at)
            for m in tags().models]
    return sort_by(rows, "size", reverse=True)
