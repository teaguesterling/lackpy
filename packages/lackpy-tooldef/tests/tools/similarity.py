from tooldef import tool, Record, fail, setting, sqrt, enumerate
from llm import embed_op

class Similar(Record):
    model: str
    cosine: float

@tool(effect="infer")
def similarity(a: str, b: str, model: str = setting("embed.model", "nomic-embed-text", env="EMBED_MODEL")) -> Similar:
    """The cosine of two texts: 1 for the same direction, 0 for none, -1 for the opposite."""
    r = embed_op(model, [a, b])
    if len(r.embeddings) != 2:
        fail("protocol", f"asked for 2 vectors, got {len(r.embeddings)}")
    u = r.embeddings[0]
    v = r.embeddings[1]
    if len(u) != len(v):
        fail("protocol", f"the vectors have {len(u)} and {len(v)} dimensions")
    dot = sum([x * v[i] for i, x in enumerate(u)])
    nu = sqrt(sum([x * x for x in u]))
    nv = sqrt(sum([y * y for y in v]))
    return Similar(model=r.model, cosine=dot / (nu * nv))
