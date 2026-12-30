from tooldef import tool, fn, Record, emit, fail, flag, note, Stream, Literal, coalesce
from dev import chat_once, chat_stream, chat_model, resolve_model, ChatRequest, Message, ThinkKw, Delta

class Answer(Record):
    text: str
    finish: str
    cut: bool

@fn
def ask_body(prompt: str, model: str | None, think: bool, max_tokens: int | None, stream: bool) -> ChatRequest:
    m = chat_model() if model is None else resolve_model(model)
    wanted = coalesce(max_tokens, 16384 if think else 1200)
    limit = max(256, min(wanted, 31000 - len(prompt) // 4))
    return ChatRequest(model=m, max_tokens=limit, stream=stream, messages=[Message(role="user", content=prompt)],
                       chat_template_kwargs=ThinkKw(enable_thinking=think))

@tool(effect="infer", exit={"cut": 1})
def ask(prompt: str, model: str | None = None, think: bool = False, max_tokens: int | None = None,
        cutoff: Literal["ok", "warn", "error", "fail"] = "error") -> Answer:
    """Ask a question; get the whole answer."""
    body = ask_body(prompt, model, think, max_tokens, False)
    ch = chat_once(body).choices[0]
    text = coalesce(coalesce(ch.message, Message(role="assistant")).content, "")
    finish = coalesce(ch.finish_reason, "")
    cut = finish == "length"
    if cut and cutoff == "fail":
        fail("cut", f"the {body.max_tokens} token limit cut the answer")
    if cut and cutoff == "error":
        flag("cut", f"the {body.max_tokens} token limit cut the answer")
    if cut and cutoff == "warn":
        note(f"the answer was cut at {body.max_tokens} tokens")
    return Answer(text=text, finish=finish, cut=cut)

@tool(effect="infer", exit={"cut": 1})
def ask_stream(prompt: str, model: str | None = None, think: bool = False, max_tokens: int | None = None,
               cutoff: Literal["ok", "warn", "error"] = "error") -> Stream[str]:
    """Ask a question; the answer streams. A cut can only be flagged."""
    body = ask_body(prompt, model, think, max_tokens, True)
    for chunk in chat_stream(body):
        if len(chunk.choices) > 0:
            c = chunk.choices[0]
            text = coalesce(coalesce(c.delta, Delta()).content, "")
            if len(text) > 0:
                emit(text)
            if coalesce(c.finish_reason, "") == "length" and cutoff == "warn":
                note(f"the answer was cut at {body.max_tokens} tokens")
            if coalesce(c.finish_reason, "") == "length" and cutoff == "error":
                flag("cut", f"the {body.max_tokens} token limit cut the answer")
