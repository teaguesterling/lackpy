from tooldef import tool, Record, Json, fail, flag, coalesce, setting, store
from llm import chat_op, ChatBody, ChatMessage

recent = store("recent-prompts", list[str], default=[])

class ChatAnswer(Record):
    model: str
    reply: str
    prompt_tokens: int
    reply_tokens: int

@tool(effect="infer", exit={"cut": 1})
def chat(prompt: str, model: str = setting("chat.model", "llama3.2", env="CHAT_MODEL"),
         options: Json | None = None) -> ChatAnswer:
    """One question and one whole answer, with no stream."""
    if len(prompt.strip()) == 0:
        fail("empty", "nothing to ask")
    recent.append(prompt)
    r = chat_op(ChatBody(model=model, messages=[ChatMessage(role="user", content=prompt)], options=options))
    if r.message is None:
        fail("empty", f"{model} returned no message")
    text = coalesce(r.message, ChatMessage(role="assistant", content="")).content
    if coalesce(r.done_reason, "stop") == "length":
        flag("cut", f"{model} stopped at its token limit")
    return ChatAnswer(model=r.model, reply=text, prompt_tokens=r.prompt_eval_count, reply_tokens=r.eval_count)
