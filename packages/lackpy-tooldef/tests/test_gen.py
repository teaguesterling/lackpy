"""Stage d: IR -> a runnable Python module per tool, run against a fake service object (no device)."""
import pytest
from conftest import FIT, TOOLS
from fakesvc import FakeSvc, Clock, adapters, recording_lock
from tooldef.source import load_file
from tooldef.ir import build_tool_ir, tools_of_file
from tooldef.gen import generate, load_module
from tooldef.files import FileStore

M = "Qwen/Qwen3-8B"


def mod(file, tool=None):
    defs = load_file(FIT / f"{file}.py")
    return load_module(generate(build_tool_ir(defs, tool or file)))


def running(*ids):
    return {("GET", "/models/running"): (200, {"running": list(ids)})}


def run(m, svc, ad=None, **params):
    return m.run(svc, ad or adapters(), **params)


def test_fits_value_and_percent_encoded_path():
    svc = FakeSvc({**running(M), ("GET", "/models/Qwen%2FQwen3-8B/unload_candidate"):
                   (200, {"unload_required": False, "npu_required": 10, "npu_available": 90})})
    out = run(mod("fits"), svc, model=M)
    assert out["json"] == {"model": M, "loaded": True, "fits": True, "need": 10, "free": 90, "unloads": ["another model"]}
    assert out["flags"] == []
    assert [l["method"] for l in svc.log] == ["GET", "GET"]


def test_fits_flags_no_room_and_keeps_the_answer():
    svc = FakeSvc({**running(), ("GET", "/models/big/unload_candidate"):
                   (200, {"unload_required": True, "npu_required": 60, "npu_available": 5, "candidate": {"model_id": M}})})
    out = run(mod("fits"), svc, model="big")
    assert out["json"]["fits"] is False and out["json"]["unloads"] == [M]
    assert [f["kind"] for f in out["flags"]] == ["no-room"]


def test_auth_error_kind_comes_from_the_service_map():
    svc = FakeSvc({("GET", "/models/m/unload_candidate"): (401, {})})
    m = mod("fits")
    with pytest.raises(m.ToolFail) as e:
        run(m, svc, model="m")
    assert e.value.kind == "auth" and e.value.status == 401


def test_unreachable_and_protocol_are_reserved_kinds():
    m = mod("fits")
    with pytest.raises(m.ToolFail) as e:
        run(m, FakeSvc({("GET", "/models/m/unload_candidate"): ConnectionRefusedError("no route")}), model="m")
    assert e.value.kind == "unreachable"
    with pytest.raises(m.ToolFail) as e:
        run(m, FakeSvc({("GET", "/models/m/unload_candidate"): (200, {"unload_required": "yes"})}), model="m")
    assert e.value.kind == "protocol"


def test_disk_sorts_smallest_first_and_a_404_gives_none():
    models = {"total_size_bytes": 3, "model_count": 2, "models": [{"model_id": "a", "size_bytes": 1}, {"model_id": "b", "size_bytes": 2}]}
    routes = {("GET", "/models/storage"): (200, {"data": models}), ("GET", "/sys/storage"): (404, {})}
    out = run(mod("disk"), FakeSvc(routes))
    assert out["json"]["whole"] is None
    assert [x["model_id"] for x in out["json"]["models"]] == ["a", "b"]


def test_disk_other_failure_is_raised_not_swallowed():
    m = mod("disk")
    routes = {("GET", "/models/storage"): (200, {"data": {"total_size_bytes": 0, "model_count": 0, "models": []}}),
              ("GET", "/sys/storage"): (401, {})}
    with pytest.raises(m.ToolFail) as e:
        run(m, FakeSvc(routes))
    assert e.value.kind == "auth"


def test_usage_totals_and_stable_order_for_ties():
    day = lambda a, b: {"a": {"request_count": 1, "prompt_tokens": a, "completion_tokens": 0},
                        "b": {"request_count": 2, "prompt_tokens": b, "completion_tokens": 0}}
    svc = FakeSvc({("GET", "/statistics/week_usage"): (200, {"2026-01-01": day(5, 5), "2026-01-02": day(1, 1)})})
    out = run(mod("usage"), svc)
    rows = out["json"]
    assert [r["model"] for r in rows] == ["a", "b"]           # equal totals keep first-seen order
    assert rows[0]["total"] == 6 and rows[0]["requests"] == 2 and rows[1]["requests"] == 4
    import datetime
    assert svc.log[0]["query"] == {"start_date": (datetime.date.today() - datetime.timedelta(days=6)).isoformat()}


def test_load_polls_until_the_model_is_served(tmp_path):
    polls = lambda n, _j: (200, {"running": [] if n < 3 else ["new"]})
    routes = {("GET", "/models/"): (200, {"data": [{"model_id": "new"}]}), ("GET", "/models/running"): polls,
              ("GET", "/models/new/unload_candidate"): (200, {"unload_required": False, "npu_required": 1, "npu_available": 9}),
              ("POST", "/models/new/start"): (200, {})}
    clock = Clock()
    m = mod("load")
    out = m.run(FakeSvc(routes), adapters(), stores=FileStore(tmp_path), clock=clock.now, sleep=clock.sleep, model="new")
    assert out["json"]["loaded"] is True and out["json"]["waited"] > 0


def test_load_times_out_with_kind_load(tmp_path):
    routes = {("GET", "/models/"): (200, {"data": [{"model_id": "new"}]}), ("GET", "/models/running"): (200, {"running": []}),
              ("GET", "/models/new/unload_candidate"): (200, {"unload_required": True, "npu_required": 1, "npu_available": 0}),
              ("POST", "/models/new/start"): (200, {})}
    clock = Clock()
    m = mod("load")
    with pytest.raises(m.ToolFail) as e:
        m.run(FakeSvc(routes), adapters(), stores=FileStore(tmp_path), clock=clock.now, sleep=clock.sleep, model="new", wait=9)
    assert e.value.kind == "load" and clock.t >= 9


def test_setting_default_is_overridable(tmp_path):
    m = mod("load")
    routes = {("GET", "/models/"): (200, {"data": [{"model_id": "new"}]}), ("GET", "/models/running"): (200, {"running": []}),
              ("GET", "/models/new/unload_candidate"): (200, {"unload_required": False, "npu_required": 1, "npu_available": 9}),
              ("POST", "/models/new/start"): (200, {})}
    clock = Clock()
    with pytest.raises(m.ToolFail):
        m.run(FakeSvc(routes), adapters(), stores=FileStore(tmp_path), clock=clock.now, sleep=clock.sleep,
              settings={"load.timeout": 6}, model="new")
    assert 6 <= clock.t < 9


def test_say_holds_the_lock_around_the_call_and_maps_400():
    events = []
    ad = adapters(device_lock=recording_lock(events))
    routes = {**running("tts"), ("POST", "/audio/speech"): lambda n, j: (200, b"RIFF" + j["input"].encode())}
    routes[("GET", "/models/")] = (200, {"data": [{"model_id": "tts"}]})
    out = run(mod("say"), FakeSvc(routes), ad, text="hi")
    assert out["value"] == b"RIFFhi" and events == ["lock", "unlock"]
    m = mod("say")
    routes[("POST", "/audio/speech")] = (400, {})
    with pytest.raises(m.ToolFail) as e:
        run(m, FakeSvc(routes), adapters(device_lock=recording_lock([])), text="hi")
    assert e.value.kind == "http" and "voice" in e.value.message


def test_ask_stream_skips_a_chunk_with_no_choices_and_flags_a_cut():
    ev = [{"choices": [{"delta": {"content": "he"}}]}, {"choices": []},
          {"choices": [{"delta": {"content": "llo"}, "finish_reason": "length"}]}, "[DONE]", {"choices": [{"delta": {"content": "X"}}]}]
    routes = {("POST", "/chat/completions"): (200, ev), ("GET", "/models"): (200, {"data": [{"id": "c", "supports_chat": True}]})}
    out = run(mod("ask", "ask_stream"), FakeSvc(routes), prompt="p")
    assert out["value"] == ["he", "llo"]                        # nothing after [DONE]
    assert [f["kind"] for f in out["flags"]] == ["cut"]


def test_ask_cutoff_modes():
    reply = {"choices": [{"message": {"role": "assistant", "content": "part"}, "finish_reason": "length"}]}
    routes = {("POST", "/chat/completions"): (200, reply), ("GET", "/models"): (200, {"data": [{"id": "c", "supports_chat": True}]})}
    m = mod("ask")
    assert [f["kind"] for f in run(m, FakeSvc(routes), prompt="p")["flags"]] == ["cut"]
    with pytest.raises(m.ToolFail) as e:
        run(m, FakeSvc(routes), prompt="p", cutoff="fail")
    assert e.value.kind == "cut"
    out = run(m, FakeSvc(routes), prompt="p", cutoff="warn")
    assert out["flags"] == [] and out["notes"]


def test_asr_windows_partial_failure_is_a_flag():
    wins = [b"w0", b"w1"]
    def recognize(n, j):
        return (200, {"channel": {"alternatives": [{"transcript": "hello"}]}}) if n == 1 else (500, {})
    routes = {**running("asr"), ("GET", "/models/"): (200, {"data": [{"model_id": "asr"}]}), ("POST", "/asr/recognize"): recognize}
    ad = adapters(device_lock=recording_lock([]), pcm16_windows=lambda p, s: wins)
    out = run(mod("asr"), FakeSvc(routes), ad, audio="a.wav", timestamps=True)
    assert out["json"] == {"text": "[00:00:00] hello", "windows": 2, "failed": 1}
    assert [f["kind"] for f in out["flags"]] == ["partial"] and out["notes"]


def test_rerank_by_score_and_unranked_candidates_keep_order():
    reply = {"results": [{"index": 2, "relevance_score": 0.9}, {"index": 0, "score": 0.5}]}
    routes = {**running("rr"), ("GET", "/models/"): (200, {"data": [{"model_id": "rr"}]}), ("POST", "/rerank"): (200, reply)}
    ad = adapters(device_lock=recording_lock([]), model_roles=lambda role: ["rr"], is_role=lambda n: n == "rerank")
    out = run(mod("rerank"), FakeSvc(routes), ad, query="q", candidates=["a", "b", "c", "  "])
    assert out["value"] == ["c", "a", "b"]


def test_every_tool_generates_and_compiles():
    for f in TOOLS:
        defs = load_file(FIT / f"{f}.py")
        for t in tools_of_file(defs, f):
            src = generate(build_tool_ir(defs, t))
            compile(src, f"{t}.py", "exec")


def test_generated_module_uses_the_standard_library_only():
    src = generate(build_tool_ir(load_file(FIT / "fits.py"), "fits"))
    import ast
    mods = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        if isinstance(n, ast.ImportFrom):
            mods.add(n.module.split(".")[0])
    assert mods <= {"__future__", "contextlib", "datetime", "re", "time", "types", "typing", "urllib", "copy", "sys"}
