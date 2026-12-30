"""Every example file in tests/examples runs against the generated Python module and gives the recorded result."""
import pytest
from replay import applies, example_files, load_example, replay, check

FILES = example_files()


def test_there_are_examples_and_each_names_its_expectation():
    assert len(FILES) >= 33
    for f in FILES:
        ex = load_example(f)
        assert ex["name"] == f.stem and ("json" in ex["expect"]) != ("fail" in ex["expect"]), f.name


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_generated_python_replays_the_example(path):
    ex = load_example(path)
    if not applies(ex, "python"):
        pytest.skip("the example is not for the python target")
    assert check(ex, replay(ex)) == []
