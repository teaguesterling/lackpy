"""Stage c: IR -> a tool record, as JSON."""
import json
from conftest import FIT
from tooldef.source import load_file
from tooldef.ir import build_tool_ir
from tooldef.describe import describe

# the fields of a record
KEYS = {"name", "title", "params", "run", "calls", "effect", "stream", "binary", "returns", "needs", "backends", "cli"}


def rec(name, tool=None):
    return describe(build_tool_ir(load_file(FIT / f"{name}.py"), tool or name))


def test_fits_matches_the_design_example_shape():
    r = rec("fits")
    assert KEYS <= set(r)
    assert r["name"] == "fits" and r["effect"] == "read" and r["stream"] == "none"
    assert r["run"] == {"module": "tools/fits.js", "function": "run"}
    assert r["calls"] == [{"method": "GET", "base": "mgmt", "path": "/models/{model}/unload_candidate"},
                          {"method": "GET", "base": "mgmt", "path": "/models/running"}] or \
           {"method": "GET", "base": "mgmt", "path": "/models/running"} in r["calls"]
    assert r["params"][0] == {"name": "model", "type": "str", "format": None, "required": True, "default": None, "help": None}
    assert r["cli"] == "fits" and r["backends"] == ["device"]
    json.dumps(r)


def test_stream_tool_says_sse():
    assert rec("ask", "ask_stream")["stream"] == "sse"


def test_bytes_result_is_binary_out():
    assert rec("say")["binary"]["out"] == "application/octet-stream"
    assert rec("fits")["binary"] == {"in": None, "out": None}


def test_param_types_are_data_types_and_choices_carry_the_literal_set():
    r = rec("state")
    action = next(p for p in r["params"] if p["name"] == "action")
    assert action["type"] == "str" and action["choices"] == ["show", "save", "load"]
    assert [p["name"] for p in r["params"]] == ["action"]        # `file` is gone; a store has no path


def test_list_param_and_setting_default():
    r = rec("rerank")
    assert next(p for p in r["params"] if p["name"] == "candidates")["type"] == "list"
    r = rec("load")
    assert [p["name"] for p in r["params"]] == ["model"] and r["requires"] == ["LoadSettings"]      # R94: the settings are not for the person
    wait = next(f for f in r["settings"]["LoadSettings"] if f["field"] == "wait")
    assert wait["default"] == 180 and wait["name"] == "load.timeout"


def test_meta_min_max_pattern_help_pass_through():
    r = rec("image")
    steps = next(p for p in r["params"] if p["name"] == "steps")
    assert steps["min"] == 1 and steps["type"] == "int"
    size = next(p for p in r["params"] if p["name"] == "size")
    assert size["pattern"] == r"^[0-9]+(x[0-9]+)?$" and size["help"] == "N or WxH"


def test_system_routes_need_server_mode():
    assert rec("disk")["needs"] == "system-routes"       # /sys/storage
    assert rec("fits")["needs"] == "model-routes"


def test_exit_map_and_title():
    r = rec("load")
    assert r["exit"] == {"no-room": 1}
    assert r["title"] == "Load a model and wait until the device serves it."


def test_reaches_lists_the_control_ops_a_tool_can_call():
    assert rec("say")["reaches"] == ["start", "stop"]       # start via borrowed; stop in its restore branch
    assert rec("fits")["reaches"] == []
    assert rec("load")["reaches"] == ["start"]
    assert rec("say")["effect"] == "control"
