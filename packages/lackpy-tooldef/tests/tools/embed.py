from tooldef import tool, Record, fail, flag
from llm import embed_op, EmbedSettings

class Vectors(Record):
    model: str
    count: int
    dims: int
    vectors: list[list[float]]

@tool(effect="infer")
def embed(texts: list[str], cfg: EmbedSettings) -> Vectors:
    """One vector for each text."""
    if len(texts) == 0:
        fail("empty", "no text to embed")
    r = embed_op(cfg.model, texts)
    if len(r.embeddings) != len(texts):
        fail("protocol", f"asked for {len(texts)} vectors, got {len(r.embeddings)}")
    dims = len(r.embeddings[0])
    return Vectors(model=r.model, count=len(r.embeddings), dims=dims, vectors=r.embeddings)
