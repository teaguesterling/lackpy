from tooldef import tool, flag, coalesce, Stream
from llm import chat_stream_op, ChatBody, ChatMessage, ChatSettings

@tool(effect="infer", exit={"cut": 1})
def chat_stream(prompt: str, cfg: ChatSettings) -> Stream[str]:
    """One question; the answer streams, one piece for each line of the reply."""
    model = cfg.model
    body = ChatBody(model=model, messages=[ChatMessage(role="user", content=prompt)], stream=True)
    for chunk in chat_stream_op(body):
        text = coalesce(chunk.message, ChatMessage(role="assistant", content="")).content
        if len(text) > 0:
            yield text
        if coalesce(chunk.done_reason, "") == "length":
            flag("cut", f"{model} stopped at its token limit")
