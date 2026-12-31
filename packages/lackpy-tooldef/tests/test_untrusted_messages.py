"""R101: a failure message that the run time builds from outside data (a reply key, an echoed value, a transport error text) is
untrusted text: at most 500 code points, each control character and bidi override replaced by U+FFFD. The replay examples
`probe-*` pin it in the three runs. This test pins the Literal row for Python, where `repr` already escapes the value: the
echoed value reaches the message as visible text, and the cut still applies."""
import pytest
from tooldef import rt
from typing import Literal


def test_a_literal_value_in_the_protocol_message_is_clean_and_cut():
    with pytest.raises(rt.ToolFail) as e:
        rt.decode(Literal["fast", "slow"], "a\x1bb\u202ec" + "z" * 600, "reply.mode")
    msg = e.value.message
    assert len(msg) <= 500
    assert all(ord(c) >= 0x20 and c not in "\x7f\u202e" and not 0x80 <= ord(c) <= 0x9f for c in msg)


def test_a_key_with_a_control_character_is_cleaned_in_the_protocol_message():
    with pytest.raises(rt.ToolFail) as e:
        rt.decode(dict[str, int], {"a\x1b\u202eb": "x"})
    assert e.value.message == "reply.a\ufffd\ufffdb: expected int, got str"
