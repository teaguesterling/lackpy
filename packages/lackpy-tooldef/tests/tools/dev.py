from typing import Annotated
from tooldef import (service, bearer, secret, Record, Json, Stream, Path, fn, adapter, scope, Settings, S, part,
                     get, post, fail, note, attempt, every, coalesce)

dev = service(
    "dev",
    bases={"v1": "{addr}/v1", "mgmt": "{addr}/api/v1", "gw": "{addr}"},
    config={"addr": str},
    auth=bearer(secret("key")),
    timeout=10,
    errors={401: "auth", 403: "auth", 404: "not-found", 502: "locked"},
)

class Candidate(Record):
    model_id: str = "another model"

class Fit(Record):
    unload_required: bool
    npu_required: int
    npu_available: int
    model_id: list[str] | None = None
    candidate: Candidate | None = None

class Running(Record):
    running: list[str] = []

class Model(Record):
    model_id: str | None = None
    fullname: str = ""

class V1Model(Record):
    id: str
    supports_chat: bool | None = None

class V1Models(Record):
    data: list[V1Model] = []

class StorageModel(Record):
    model_id: str
    size_bytes: int

class ModelsStorage(Record):
    total_size_bytes: int
    model_count: int
    models: list[StorageModel]

class SysStorage(Record):
    total_bytes: int
    used_bytes: int
    remaining_bytes: int

class Count(Record):
    request_count: int
    prompt_tokens: int
    completion_tokens: int

class Message(Record):
    role: str
    content: str | None = None
    reasoning_content: str | None = None

class ThinkKw(Record):
    enable_thinking: bool

class ChatRequest(Record):
    model: str
    messages: list[Message]
    max_tokens: int
    stream: bool = False
    chat_template_kwargs: ThinkKw | None = None
    temperature: float | None = None

class Choice(Record):
    message: Message | None = None
    finish_reason: str | None = None

class ChatReply(Record):
    choices: list[Choice] = []

class Delta(Record):
    content: str | None = None

class ChunkChoice(Record):
    delta: Delta | None = None
    finish_reason: str | None = None

class ChatChunk(Record):
    choices: list[ChunkChoice] = []

class Hit(Record):
    index: int
    relevance_score: float | None = None
    score: float | None = None

class RerankReply(Record):
    results: list[Hit] | None = None
    data: list[Hit] | None = None

class Alt(Record):
    transcript: str = ""

class Channel(Record):
    alternatives: list[Alt] = []

class AsrReply(Record):
    channel: Channel | None = None

@dev.op
def unload_candidate(model: str) -> Fit:
    return get("mgmt", f"/models/{model}/unload_candidate")

@dev.op
def running() -> Running:
    return get("mgmt", "/models/running", timeout=10)

@dev.op
def installed() -> list[Model]:
    return get("mgmt", "/models/", timeout=15, unwrap=("data", "models"), unwrap_optional=True)

@dev.op
def v1_models() -> V1Models:
    return get("v1", "/models", timeout=8)

@dev.op
def models_storage() -> ModelsStorage:
    return get("mgmt", "/models/storage", timeout=60, unwrap="data")

@dev.op
def sys_storage() -> SysStorage:
    return get("mgmt", "/sys/storage", timeout=60, unwrap="data")

@dev.op
def week_usage(start_date: str) -> dict[str, dict[str, Count]]:
    return get("mgmt", "/statistics/week_usage", query={"start_date": start_date}, timeout=60)

@dev.op(effect="control")
def start(model: str) -> Json:
    return post("mgmt", f"/models/{model}/start", json={}, timeout=180)

@dev.op(effect="control")
def stop(model: str) -> Json:
    return post("mgmt", f"/models/{model}/stop", json={}, timeout=60)

@dev.op(effect="infer")
def chat_once(body: ChatRequest) -> ChatReply:
    return post("v1", "/chat/completions", json=body, timeout=300)

@dev.op(effect="infer")
def chat_stream(body: ChatRequest) -> Stream[ChatChunk]:
    return post("v1", "/chat/completions", json=body, stream="sse", timeout=600)

@dev.op(effect="infer")
def rerank_op(model: str, query: str, documents: list[str]) -> RerankReply:
    return post("v1", "/rerank", json={"model": model, "query": query, "documents": documents}, timeout=120)

@dev.op(effect="infer")
def speech(model: str, text: str, voice: str, language: str) -> bytes:
    return post("v1", "/audio/speech", timeout=180,
                json={"model": model, "input": text, "voice": voice, "language": language})

@dev.op(effect="infer")
def recognize(chunk: bytes) -> AsrReply:
    return post("v1", "/asr/recognize", multipart={"audio": part(chunk, filename="a.raw", content_type="application/octet-stream")}, timeout=300)

@adapter(effect="read")
def is_role(name: str) -> bool:
    """True when `name` is a role such as fast, smart, tts, asr. Reads the role table."""
    ...

@adapter(effect="read")
def model_roles(role: str) -> list[str]:
    """The models a role can mean here, the user's alias first, best first."""
    ...

@dev.adapter(scope=True, effect="control")
def device_lock() -> None:
    """Hold the one-request-at-a-time lock for a device."""
    ...

@fn
def installed_ids() -> list[str]:
    return [coalesce(m.model_id, m.fullname) for m in installed()]

@fn
def resolve_model(name: str) -> str:
    if not is_role(name):
        return name
    have = installed_ids()
    for m in model_roles(name):
        if m in have:
            return m
    fail("not-installed", f"no installed model for role {name}")

@fn
def chat_model() -> str:
    ids = [m.id for m in v1_models().data if coalesce(m.supports_chat, False)]
    if len(ids) == 0:
        fail("no-model", "no chat model is loaded; run: load fast")
    return ids[0]


@fn
def ensure_loaded(model: str) -> None:
    if model in running().running:
        return
    start(model)
    for tick in every(3, timeout=180):
        if model in running().running:
            return
    fail("load", f"{model} did not report loaded within 180 s")


class DeviceSettings(Settings):
    restore: Annotated[bool, S("device.restore", env="DEVICE_RESTORE")] = False

@scope
def borrowed(model: str, device: DeviceSettings):
    """`model` loaded for one job. Say what the device unloaded. With restore, give it back."""
    before = running().running
    ensure_loaded(model)
    yield
    up = running().running
    gone = [m for m in before if m not in up]
    names = ", ".join(gone)
    if len(gone) > 0:
        note(f"the device unloaded {names}")
    if device.restore and model not in before:
        stop(model)
        for m in gone:
            ensure_loaded(m)
