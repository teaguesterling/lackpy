"""R105 item 7: two code paths that build a failure message from outside text, and that no test pinned (a security screen removed the
cleaning wrap of each and the suite stayed green). The text holds an escape and a bidirectional override; each must become U+FFFD.
The adapter case is a shared example (`adapter-cause-undeclared-kind-text-is-cleaned`, run by every target). A store binding that
raises OSError or ValueError is a Python form: the other targets have no such branch, so this one is a Python test."""
from types import SimpleNamespace

import pytest
from tooldef import rt

OUTSIDE = "disk \x1b[31m\u202e full"
CLEAN = "disk \ufffd[31m\ufffd full"


@pytest.mark.parametrize("exc", [OSError, ValueError])
def test_a_store_binding_that_raises_os_error_or_value_error_gives_a_clean_message(exc):
    class Binding:
        def get(self, name, per, is_list):
            raise exc(OUTSIDE)
    bound = rt.Bound(SimpleNamespace(name="journal", per=None, is_list=False, tp=("str",), default=None), Binding())
    with pytest.raises(rt.ToolFail) as e:
        bound.get()
    assert e.value.kind == "store"
    assert e.value.message == f"journal: {CLEAN}"
