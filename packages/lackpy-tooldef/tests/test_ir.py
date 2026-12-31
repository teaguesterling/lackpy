"""Stage b: IR, one data structure per tool."""
import ast, json
from conftest import FIT
from tooldef.source import load_file
from tooldef.ir import build_tool_ir, tools_of_file, node_to_dict, dict_to_node


def ir(name, tool=None):
    defs = load_file(FIT / f"{name}.py")
    return build_tool_ir(defs, tool or name)


def test_fits_header_and_calls():
    t = ir("fits")
    assert t["name"] == "fits"
    assert t["params"] == [{"name": "model", "type": "str", "required": True, "default": None}]
    assert t["returns"] == "FitAnswer"
    assert t["effect"] == "read" and t["stream"] is False
    # both ops reachable: the helper resolve_model and the tool itself call ops, in source order
    got = [(c["method"], c["base"], c["path"]) for c in t["calls"]]
    assert ("GET", "mgmt", "/models/{model}/unload_candidate") in got
    assert ("GET", "mgmt", "/models/running") in got
    assert t["exit"] == {"no-room": 1}


def test_ir_is_json_and_body_roundtrips_to_the_same_source():
    t = ir("fits")
    json.dumps(t)
    src = ast.unparse(ast.Module([dict_to_node(s) for s in t["body"]], []))
    original = [s for s in load_file(FIT / "fits.py").get("fits").node.body][1:]   # skip the docstring
    assert src == ast.unparse(ast.Module(original, []))


def test_setting_default_is_recorded_not_evaluated():
    t = ir("load")
    cfg = next(p for p in t["params"] if p["name"] == "cfg")
    assert cfg["settings"] == "LoadSettings" and cfg["required"] is True
    wait = next(f for f in t["defs"]["LoadSettings"]["fields"] if f["name"] == "wait")
    assert wait["setting"] == "load.timeout" and wait["env"] == "LOAD_TIMEOUT" and wait["default"]["value"] == 180


def test_stream_tool_is_marked_stream():
    t = ir("ask", "ask_stream")
    assert t["stream"] is True and t["returns"] == "Stream[str]"


def test_literal_param_carries_its_choices():
    t = ir("state")
    action = next(p for p in t["params"] if p["name"] == "action")
    assert action["choices"] == ["show", "save", "load"] and action["default"] == "show"


def test_native_tool_keeps_header_meta_and_has_no_body():
    t = ir("image")
    assert t["native"] is True and t["body"] == []
    size = next(p for p in t["params"] if p["name"] == "size")
    assert size["pattern"] == r"^[0-9]+(x[0-9]+)?$" and size["help"] == "N or WxH"
    steps = next(p for p in t["params"] if p["name"] == "steps")
    assert steps["min"] == 1 and steps["type"] == "int | None"


def test_effect_is_the_highest_effect_reached():
    # load reaches start (control); declared nothing, computed control
    assert ir("load")["effect"] == "control"


def test_closure_holds_every_definition_the_tool_needs():
    t = ir("fits")
    names = set(t["defs"])
    assert {"resolve_model", "unload_candidate", "running", "FitAnswer", "Fit", "Running", "installed_ids"} <= names
    assert "dev" in names            # the service


def test_tools_of_file():
    assert tools_of_file(load_file(FIT / "ask.py"), "ask") == ["ask", "ask_stream"]
    assert tools_of_file(load_file(FIT / "fits.py"), "fits") == ["fits"]
