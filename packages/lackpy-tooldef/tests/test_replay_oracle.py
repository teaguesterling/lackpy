"""The example oracle (replay.same) must not hide a difference between two whole numbers. The tolerance is for a float only."""
import copy
import pytest
from replay import EXAMPLES, check, load_example, replay, same

MAX = 2**53 - 1


@pytest.mark.parametrize("a,b", [(MAX, MAX - 1), (MAX, MAX - 2), (-MAX, -MAX + 1), (10**15, 10**15 + 1), (2**60, 2**60 + 1), (2**53, 2**53 + 1), (-2**70, -2**70 - 1)])
def test_two_whole_numbers_that_differ_are_not_the_same(a, b):
    assert not same(a, b)


def test_a_float_still_has_its_tolerance_and_a_whole_float_equals_its_int():
    assert same(0.1 + 0.2, 0.3)
    assert same(3, 3.0)
    assert not same(1.0, 1.1)


def test_a_recorded_result_that_is_off_by_one_goes_red():
    """Mutation: record 2**53-1 as 2**53-2 in an example; the replay must report it."""
    ex = load_example(EXAMPLES / "show-context-length-of-2-pow-53-minus-1-counts.json")
    assert check(ex, replay(ex)) == []
    bad = copy.deepcopy(ex)
    bad["expect"]["json"]["context_length"] = MAX - 1
    assert check(bad, replay(bad)) != []


@pytest.mark.parametrize("a,b", [(float(2**60), 2**60 + 1), (2**60 + 1, float(2**60)), (float(2**53), 2**53 + 1), (float(2**60), float(2**60 + 2**8))])
def test_a_whole_float_and_an_int_that_differ_are_not_the_same(a, b):
    """F3: two whole numbers compare with ==, also when one is a whole float (the Python meaning: exact)."""
    assert not same(a, b)


def test_a_whole_float_that_equals_the_int_is_the_same():
    assert same(float(2**60), 2**60) and same(3, 3.0) and same(3.0, 3)
