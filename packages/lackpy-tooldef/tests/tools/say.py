from typing import Annotated
from tooldef import tool, attempt, fail, coalesce, Settings, S
from dev import device_lock, borrowed, resolve_model, speech, DeviceSettings

class TtsSettings(Settings):
    voice: Annotated[str, S("tts.voice")] = "F1"
    model: Annotated[str, S("tts.model")] = "tts"

@tool(effect="control")
def say(text: str, tts: TtsSettings, device: DeviceSettings, lang: str = "auto") -> bytes:
    """Text to speech on the device. Returns the audio."""
    if len(text.strip()) == 0:
        fail("empty", "nothing to speak")
    m = resolve_model(tts.model)
    with device_lock(), borrowed(m, device):
        r = attempt(speech, m, text, tts.voice, lang)
    if r.failed and coalesce(r.status, 0) == 400:
        fail("http", "the device rejected the request; is the voice one of this model's?")
    if r.failed:
        fail(r.kind, r.message)
    return r.value
