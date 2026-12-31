from tooldef import tool, fn, Record, attempt, fail, flag, note, adapter, coalesce, pad, enumerate, Path
from dev import device_lock, borrowed, resolve_model, recognize, Channel, DeviceSettings

@adapter(effect="read", errors={"missing"})
def pcm16_windows(path: Path, seconds: int = 120) -> list[bytes]:
    """Convert an audio file to 16 kHz mono PCM16 with ffmpeg and cut it into windows. Drops a window under one second."""
    ...

class Transcript(Record):
    text: str
    windows: int
    failed: int

@fn
def stamp(seconds: int) -> str:
    h = pad(seconds // 3600, 2)
    m = pad((seconds // 60) % 60, 2)
    s = pad(seconds % 60, 2)
    return f"[{h}:{m}:{s}]"

@tool(effect="control", exit={"partial": 1})
def asr(audio: Path, device: DeviceSettings, model: str = "asr", timestamps: bool = False) -> Transcript:
    """Speech to text on the device."""
    span = 120
    windows = pcm16_windows(audio, span)
    m = resolve_model(model)
    lines: list[str] = []
    failed = 0
    with device_lock(), borrowed(m, device):
        for i, w in enumerate(windows):
            r = attempt(recognize, w)
            if r.failed and r.kind in ["auth", "locked", "unreachable"]:
                fail(r.kind, r.message)
            if r.failed:
                note(f"window at {i * span} s failed: {r.message}")
                failed = failed + 1
            else:
                alts = coalesce(r.value.channel, Channel()).alternatives
                t = alts[0].transcript if len(alts) > 0 else ""
                if len(t) > 0:
                    lines = lines + [f"{stamp(i * span)} {t}" if timestamps else t]
    if failed > 0:
        flag("partial", f"{failed} of {len(windows)} windows failed")
    return Transcript(text=("\n" if timestamps else " ").join(lines), windows=len(windows), failed=failed)
