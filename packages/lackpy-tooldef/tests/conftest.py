import pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
FIT = HERE / "tools"          # the fitted tool files, used as fixtures
TOOLS = "fits disk usage rerank load say ask asr state image models running show chat embed remove".split()
