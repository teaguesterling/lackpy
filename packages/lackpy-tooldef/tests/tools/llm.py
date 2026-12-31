from typing import Annotated
from tooldef import service, Record, Json, Stream, Settings, S, get, post, delete

class ChatSettings(Settings):
    model: Annotated[str, S("chat.model", env="CHAT_MODEL")] = "llama3.2"

class EmbedSettings(Settings):
    model: Annotated[str, S("embed.model", env="EMBED_MODEL")] = "nomic-embed-text"

# A local model server with an Ollama-style HTTP API: no auth, one base, JSON in and out.
llm = service(
    "llm",
    bases={"api": "{addr}/api"},
    config={"addr": str},
    timeout=10,
    errors={404: "not-found"},
    error_text="error",
)

class Details(Record):
    format: str = ""
    family: str = ""
    families: list[str] | None = None
    parameter_size: str = ""
    quantization_level: str = ""

class Installed(Record):
    name: str
    size: int
    digest: str = ""
    modified_at: str = ""
    details: Details | None = None

class Tags(Record):
    models: list[Installed] = []

class Loaded(Record):
    name: str
    size: int
    size_vram: int = 0
    expires_at: str = ""
    details: Details | None = None

class Ps(Record):
    models: list[Loaded] = []

class Shown(Record):
    modelfile: str = ""
    parameters: str = ""
    template: str = ""
    details: Details | None = None
    capabilities: list[str] = []
    model_info: dict[str, Json] | None = None

class ChatMessage(Record):
    role: str
    content: str

class ChatBody(Record):
    model: str
    messages: list[ChatMessage]
    stream: bool = False
    options: Json | None = None

class ChatDone(Record):
    model: str = ""
    message: ChatMessage | None = None
    done: bool = False
    done_reason: str | None = None
    prompt_eval_count: int = 0
    eval_count: int = 0
    eval_duration: int = 0

class Embedded(Record):
    model: str = ""
    embeddings: list[list[float]] = []
    prompt_eval_count: int = 0

@llm.op
def tags() -> Tags:
    return get("api", "/tags")

@llm.op
def ps() -> Ps:
    return get("api", "/ps")

@llm.op
def show_op(name: str) -> Shown:
    return post("api", "/show", json={"model": name})

@llm.op(effect="infer")
def chat_op(body: ChatBody) -> ChatDone:
    return post("api", "/chat", json=body, timeout=300)

@llm.op(effect="infer")
def chat_stream_op(body: ChatBody) -> Stream[ChatDone]:
    return post("api", "/chat", json=body, timeout=300, stream="ndjson")

@llm.op(effect="infer")
def embed_op(model: str, texts: list[str]) -> Embedded:
    return post("api", "/embed", json={"model": model, "input": texts}, timeout=120)

@llm.op(effect="control")
def delete_op(name: str) -> Json:
    return delete("api", "/delete", json={"model": name})
