"""Every example file replays through the direct run: the tool file itself, imported as Python (spec 13.6, 14)."""
import pytest
from replay import applies, check, example_files, load_example, replay

FILES = example_files()


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_direct_python_replays_the_example(path):
    ex = load_example(path)
    if not applies(ex, "python"):
        pytest.skip("the example is not for the python target")
    assert check(ex, replay(ex, direct=True)) == []
