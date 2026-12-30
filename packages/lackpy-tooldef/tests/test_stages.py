"""All ten tools through stages b-d (IR, describe, generated Python); stage a is allowed to refuse a tool."""
from conftest import FIT
from tooldef.stages import stage_rows


def test_ten_files_give_eleven_tools_and_every_later_stage_passes():
    rows = stage_rows(FIT)
    assert [r["tool"] for r in rows] == ["fits", "disk", "usage", "rerank", "load", "say", "ask", "ask_stream", "asr", "state", "image"]
    for r in rows:
        assert r["ir"] == "pass" and r["describe"] == "pass" and r["gen"].startswith("pass"), r


def test_all_eleven_tools_pass_the_check_stage_under_v0_3():
    assert [r["tool"] for r in stage_rows(FIT) if r["check"] != "pass"] == []
