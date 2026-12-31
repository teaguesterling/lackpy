"""Every example file replays through the direct run: the tool file itself, imported as Python (spec 13.6, 14)."""
import pytest
from replay import applies, check, example_files, example_files_for, load_example, replay

FILES = example_files()


@pytest.mark.parametrize("path", example_files_for("python"), ids=lambda p: p.stem)
def test_direct_python_replays_the_example(path):
    ex = load_example(path)
    assert check(ex, replay(ex, direct=True)) == []
