from tooldef import tool, attempt, fail, coalesce, setting
from dev import device_lock, borrowed, resolve_model, speech

@tool(effect="control")
def say(text: str, voice: str = setting("tts.voice", "F1"), lang: str = "auto",
        model: str = setting("tts.model", "tts")) -> bytes:
    """Text to speech on the device. Returns the audio."""
    if len(text.strip()) == 0:
        fail("empty", "nothing to speak")
    m = resolve_model(model)
    with device_lock(), borrowed(m):
        r = attempt(speech, m, text, voice, lang)
    if r.failed and coalesce(r.status, 0) == 400:
        fail("http", "the device rejected the request; is the voice one of this model's?")
    if r.failed:
        fail(r.kind, r.message)
    return r.value
