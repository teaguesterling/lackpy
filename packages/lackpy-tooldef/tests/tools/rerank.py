from tooldef import tool, fn, Record, attempt, fail, note, coalesce, unique, sort_by, enumerate, ints
from dev import (DeviceSettings, device_lock, borrowed, resolve_model, installed_ids, model_roles, chat_model,
                   rerank_op, chat_once, ChatRequest, Message, Hit, RerankReply)

class Scored(Record):
    index: int
    score: float

@fn
def complete(order: list[int], cands: list[str]) -> list[int]:
    """The ranked indexes, then every index not ranked, in the original order."""
    first = unique([i for i in order if i >= 0 and i < len(cands)])
    return first + [i for i, c in enumerate(cands) if i not in first]

@fn
def by_score(reply: RerankReply, cands: list[str]) -> list[int]:
    no_hits: list[Hit] = []
    hits = coalesce(reply.results, coalesce(reply.data, no_hits))
    scored = [Scored(index=h.index, score=coalesce(h.relevance_score, coalesce(h.score, 0.0))) for h in hits]
    return complete([s.index for s in sort_by(scored, "score", reverse=True)], cands)

@fn
def pick_reranker(model: str | None) -> str | None:
    if model is not None:
        return resolve_model(model)
    have = attempt(installed_ids)
    if have.ok:
        for m in model_roles("rerank"):
            if m in have.value:
                return m
    return None

@tool(effect="control")
def rerank(query: str, candidates: list[str], device: DeviceSettings, model: str | None = None) -> list[str]:
    """Order candidates by relevance to the query."""
    cands = [c for c in candidates if len(c.strip()) > 0]
    if len(cands) == 0:
        fail("empty", "no candidates")
    rr = pick_reranker(model)
    if rr is not None:
        with device_lock(), borrowed(rr, device):
            reply = rerank_op(rr, query, cands)
        return [cands[i] for i in by_score(reply, cands)]
    note("no reranker installed; ranking with a prompt to the chat model")
    listing = "\n".join([f"{i + 1}. {c}" for i, c in enumerate(cands)])
    prompt = f"Rank these candidates by how well they answer the query.\nReply with ONLY the numbers, best first, comma-separated.\n\nQuery: {query}\n\nCandidates:\n{listing}"
    ch = chat_once(ChatRequest(model=chat_model(), max_tokens=64, temperature=0.0,
                               messages=[Message(role="user", content=prompt)])).choices[0]
    text = coalesce(coalesce(ch.message, Message(role="assistant")).content, "").strip()
    if len(text) == 0:
        fail("empty", f"the model returned no ranking (finish_reason={coalesce(ch.finish_reason, 'none')})")
    ranked = [k - 1 for k in ints(text)]
    return [cands[i] for i in complete(ranked, cands)]
