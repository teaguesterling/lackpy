"""Run the ten tool files through stages a-d and print one row per tool. Usage: python -m tooldef.stages FOLDER"""
import json, pathlib, sys

from .check import check_report
from .describe import describe
from .gen import generate, load_module
from .ir import build_tool_ir, closure, tools_of_file
from .source import load_file

TEN = "fits disk usage rerank load say ask asr state image".split()
# tools whose generated module the tests in tests/test_gen.py run against a fake service object
EXERCISED = {"fits", "disk", "usage", "rerank", "load", "say", "ask", "ask_stream", "asr", "state"}


def stage_rows(folder):
    rows = []
    for stem in TEN:
        defs = load_file(folder / f"{stem}.py")
        report = check_report(defs)
        for tool in tools_of_file(defs, stem):
            names = set(closure(defs, tool))
            mine = [d for d in report.diagnostics if d.where in names or d.where == "module"]
            row = {"file": stem, "tool": tool, "check": ("pass" if not mine else "FAIL: " + "; ".join(f"{d.rule}: {d.message}" for d in mine))}
            try:
                ir = build_tool_ir(defs, tool)
                json.dumps(ir)
                row["ir"] = "pass"
            except Exception as e:                         # a stage that crashes is a fail with its reason
                row["ir"], ir = f"FAIL: {type(e).__name__}: {e}", None
            try:
                rec = describe(ir)
                json.dumps(rec)
                row["describe"] = "pass"
            except Exception as e:
                row["describe"] = f"FAIL: {type(e).__name__}: {e}"
            if row["check"] != "pass":
                row["gen"] = "skipped (check failed)"       # never load a module whose check failed
                rows.append(row)
                continue
            try:
                load_module(generate(ir))
                row["gen"] = ("pass (run against a fake service in tests)" if tool in EXERCISED
                              else "pass (header-only: compiles; run() raises kind native)")
            except Exception as e:
                row["gen"] = f"FAIL: {type(e).__name__}: {e}"
            rows.append(row)
    return rows


def main(argv):
    folder = pathlib.Path(argv[1])
    print("| tool | check | IR | describe | generated Python |\n|---|---|---|---|---|")
    for r in stage_rows(folder):
        print(f"| {r['tool']} | {r['check']} | {r['ir']} | {r['describe']} | {r['gen']} |")


if __name__ == "__main__":
    main(sys.argv)
