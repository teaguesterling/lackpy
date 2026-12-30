from tooldef import tool, Record, coalesce, entries, json_int
from llm import show_op, Details

class ShowAnswer(Record):
    name: str
    family: str
    params: str
    quant: str
    capabilities: list[str]
    can_embed: bool
    template_lines: int
    context_length: int

@tool
def show(name: str) -> ShowAnswer:
    """What one installed model is: its family, size class and what it can do."""
    s = show_op(name)
    d = coalesce(s.details, Details())
    sizes = [0]
    if s.model_info is not None:
        sizes = sizes + [coalesce(json_int(e.value), 0) for e in entries(s.model_info) if e.key.endswith(".context_length")]
    return ShowAnswer(name=name, family=d.family, params=d.parameter_size, quant=d.quantization_level,
                      capabilities=s.capabilities, can_embed="embedding" in s.capabilities,
                      template_lines=len(s.template.split("\n")), context_length=max(sizes + [0]))
