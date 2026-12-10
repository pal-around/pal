"""Tests for ``if``/``elif``/``else``: the variables a branch assigns hold, after the
``if``, the values from the branch taken."""

import numpy as np
import pytest
from _pal_test_utils import compile_pal_fn

from pal import Bool, Fin, condition, sample

Fin3 = Fin(3)
Fin6 = Fin(6)


def test_simple_if_else():
    def f():
        cond: Bool = sample([0.6, 0.4])
        out: Bool
        if cond == 0:
            out = 0
        else:
            out = 1

        return out

    r = compile_pal_fn(f)()
    np.testing.assert_allclose(r, [0.6, 0.4])


def test_if_elif_else_three_way_branch():
    def f():
        cond: Fin3 = sample([0.5, 0.3, 0.2])
        out: Fin3
        if cond == 0:
            out = 0
        elif cond == 1:
            out = 1
        else:
            out = 2

        return out

    r = compile_pal_fn(f)()
    np.testing.assert_allclose(r, [0.5, 0.3, 0.2])


def test_if_then_else_assigns_multiple_variables():
    def f():
        cond: Bool = sample([0.5, 0.5])
        x: Bool
        y: Bool
        if cond == 0:
            x = 0
            y = 1
        else:
            x = 1
            y = 0

        return x, y

    r = compile_pal_fn(f)()
    # On branch 0 we get (0, 1); on branch 1 we get (1, 0). Each branch
    # has 0.5 prior probability, so the joint mass is 0.5 on each.
    expected = np.array([[0.0, 0.5], [0.5, 0.0]])
    np.testing.assert_allclose(r, expected)


def test_if_then_else_block_can_sample_inside():
    def f():
        cond: Bool = sample([0.5, 0.5])
        out: Bool
        if cond == 0:
            out = sample([0.9, 0.1])
        else:
            out = sample([0.1, 0.9])

        return out

    r = compile_pal_fn(f)()
    # P(out=0) = 0.5 * 0.9 + 0.5 * 0.1 = 0.5
    # P(out=1) = 0.5 * 0.1 + 0.5 * 0.9 = 0.5
    np.testing.assert_allclose(r, [0.5, 0.5])
    assert pytest.approx(r.sum(), abs=1e-6) == 1.0


# The next three tests share the same prior over (cond, shared, shared2):
#   cond    ~ [0.4, 0.2, 0.1, 0.1, 0.1, 0.1]
#   shared  ~ [0.3, 0.3, 0.1, 0.1, 0.1, 0.1]
#   shared2 ~ [0.4, 0.2, 0.1, 0.1, 0.1, 0.1]
SHARED_PRIOR = np.array([0.3, 0.3, 0.1, 0.1, 0.1, 0.1])


def test_truthy_cond_branch_assigns_shared_else_one():
    """`if cond:` (truthy on a Fin6) routes the 5 nonzero values to a
    ``shared`` sample and the zero value to the constant ``1``."""

    def f():
        cond: Fin6 = sample([0.4, 0.2, 0.1, 0.1, 0.1, 0.1])
        shared: Fin6 = sample([0.3, 0.3, 0.1, 0.1, 0.1, 0.1])
        shared2: Fin6 = sample([0.4, 0.2, 0.1, 0.1, 0.1, 0.1])

        x: Fin6
        if cond:
            x = shared
            temp: Fin6 = cond
        else:
            x = 1
        return x

    r = compile_pal_fn(f)()
    # P(cond == 0) = 0.4 → x = 1.
    # P(cond != 0) = 0.6 → x = shared.
    expected = 0.6 * SHARED_PRIOR.copy()
    expected[1] += 0.4
    np.testing.assert_allclose(r, expected)
    assert pytest.approx(r.sum(), abs=1e-6) == 1.0


def test_if_elif_else_three_way_assigns_pair():
    """Three-way branch on ``cond`` with each arm assigning a (y, z) pair."""

    def f():
        cond: Fin6 = sample([0.4, 0.2, 0.1, 0.1, 0.1, 0.1])
        shared: Fin6 = sample([0.3, 0.3, 0.1, 0.1, 0.1, 0.1])
        shared2: Fin6 = sample([0.4, 0.2, 0.1, 0.1, 0.1, 0.1])

        y: Fin6
        z: Fin6
        if cond == 0:
            y = 0
            z = shared
            temp2: Fin6 = cond
            temp3: Fin6 = 2
        elif cond == 1:
            temp: Fin6 = 1
            y = shared
            z = 3
        else:
            y = 4
            z = 5
        return y, z

    r = compile_pal_fn(f)()
    # cond=0 (P=0.4): (y, z) = (0, shared) → row 0 += 0.4 * shared
    # cond=1 (P=0.2): (y, z) = (shared, 3) → column 3 += 0.2 * shared
    # cond>=2 (P=0.4): (y, z) = (4, 5)     → cell [4, 5] += 0.4
    expected = np.zeros((6, 6))
    expected[0, :] += 0.4 * SHARED_PRIOR
    expected[:, 3] += 0.2 * SHARED_PRIOR
    expected[4, 5] += 0.4
    np.testing.assert_allclose(r, expected)
    assert pytest.approx(r.sum(), abs=1e-6) == 1.0


def test_nested_if_then_else_in_else_branch():
    """Outer ``if cond == 0`` branches normally; the else branch nests a
    second if-then-else block that computes the (y, z) pair."""

    def f():
        cond: Fin6 = sample([0.4, 0.2, 0.1, 0.1, 0.1, 0.1])
        shared: Fin6 = sample([0.3, 0.3, 0.1, 0.1, 0.1, 0.1])
        shared2: Fin6 = sample([0.4, 0.2, 0.1, 0.1, 0.1, 0.1])

        y: Fin6
        z: Fin6
        if cond == 0:
            y = 0
            z = shared
        else:
            c: Fin6
            d: Fin6
            if cond == 1:
                c = shared
                d = 3
            else:
                c = 4
                d = 5
            y = c
            z = d
        return y, z

    r = compile_pal_fn(f)()
    # Same per-branch distribution as the flat if-elif-else version above.
    expected = np.zeros((6, 6))
    expected[0, :] += 0.4 * SHARED_PRIOR
    expected[:, 3] += 0.2 * SHARED_PRIOR
    expected[4, 5] += 0.4
    np.testing.assert_allclose(r, expected)
    assert pytest.approx(r.sum(), abs=1e-6) == 1.0


@pytest.mark.parametrize("numpy", [True, False], ids=["numpy", "xla"])
def test_a_branch_that_moves_an_axis_does_not_disturb_the_next(numpy):
    # Eager marginalization kills `b` at the start of the first branch, which moves
    # `a`'s axis there; the second branch and the code after the if must not use the
    # value tensor of `a` that the first branch rebuilt.
    def f(p):
        b: Fin3 = sample([0.5, 0.7, 0.5])
        a: Bool = sample([1 - p, p])
        a2: Bool
        if a:
            a2 = a
        else:
            a1: Bool = sample([0.5, 0.5])
            condition(b < 2)
            a2 = a1
        return a2

    got = np.asarray(compile_pal_fn(f, numpy=numpy)(0.3))
    want = np.asarray(compile_pal_fn(f, numpy=numpy, lva=False)(0.3))
    np.testing.assert_allclose(got, want, rtol=1e-12)
    np.testing.assert_allclose(got, [0.7 * 0.5 * 12 / 17, 0.3 + 0.7 * 0.5 * 12 / 17], rtol=1e-12)
