"""Tests for loops (``StmtMarkov`` in the IR) and their init blocks."""

import contextlib
import io

import numpy as np
import pytest
from _pal_test_utils import compile_pal_fn

from pal import Bool, Fin, sample

Fin3 = Fin(3)

# Transition matrix used by the init-block tests: row = current state.
T = np.array([[0.6, 0.4], [0.7, 0.3]])
LVA = pytest.mark.parametrize("lva", [True, False])


def _peak_cells(prog, **kw) -> int:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        compile_pal_fn(prog, print_static_ndim_peak=True, **kw)
    for line in buf.getvalue().splitlines():
        if "Static peak cells" in line:
            return int(line.rsplit(":", 1)[1])
    raise AssertionError("peak cells not reported")


def test_markov_zero_repeats_is_identity():
    def f():
        y: Bool = sample([0.8, 0.2])
        for _ in range(0):
            z: Bool = sample(1 if z == y else 0)
            y = z
        return y

    r = compile_pal_fn(f)()
    np.testing.assert_allclose(r, [0.8, 0.2])


def test_markov_dirac_preserves_distribution():
    """Each step copies the previous value into the next; the marginal is
    therefore unchanged."""

    def f():
        y: Bool = sample([0.9, 0.1])
        for _ in range(5):
            z: Bool = sample(1 if z == y else 0)
            y = z
        return y

    r = compile_pal_fn(f)()
    np.testing.assert_allclose(r, [0.9, 0.1])


def test_markov_flip_at_every_step():
    """A two-state chain that deterministically flips at every step. After
    an even number of steps the marginal equals the prior; after an odd
    number it is reflected."""

    def f_even():
        y: Bool = sample([0.7, 0.3])
        for _ in range(4):
            z: Bool = sample(1 if z != y else 0)
            y = z
        return y

    def f_odd():
        y: Bool = sample([0.7, 0.3])
        for _ in range(3):
            z: Bool = sample(1 if z != y else 0)
            y = z
        return y

    np.testing.assert_allclose(compile_pal_fn(f_even)(), [0.7, 0.3])
    np.testing.assert_allclose(compile_pal_fn(f_odd)(), [0.3, 0.7])


def test_markov_repeat_via_scalar_parameter():
    def f(n=2):
        y: Bool = sample([0.6, 0.4])
        for _ in range(n):
            z: Bool = sample(1 if z == y else 0)
            y = z
        return y

    compiled = compile_pal_fn(f)
    np.testing.assert_allclose(compiled(), [0.6, 0.4])
    np.testing.assert_allclose(compiled(0), [0.6, 0.4])
    np.testing.assert_allclose(compiled(7), [0.6, 0.4])


def test_markov_with_multiple_state_variables():
    def f():
        a: Bool = sample([0.5, 0.5])
        b: Bool = sample([0.9, 0.1])
        for _ in range(3):
            c: Bool = sample(1 if c == b else 0)
            d: Bool = sample(1 if d == a else 0)
            a = c
            b = d
        return a, b

    r = compile_pal_fn(f)()
    assert r.shape == (2, 2)
    assert pytest.approx(r.sum(), abs=1e-6) == 1.0
    # an odd number of swaps swaps the marginals
    np.testing.assert_allclose(r.sum(axis=0), [0.5, 0.5])
    np.testing.assert_allclose(r.sum(axis=1), [0.9, 0.1])


# ---------------------------------------------------------------------------
# Init blocks: an initial value that only the loop reads is computed in the loop's
# init block.
# ---------------------------------------------------------------------------


@LVA
def test_markov_initial_draw_is_the_init_block(lva):
    # The initial draw of `x` is the init block.
    def f():
        x: Bool = sample([0.9, 0.1])
        for _ in range(3):
            xn: Bool = sample(x > [[0.6, 0.4], [0.7, 0.3]])
            x = xn
        return x

    expected = np.array([0.9, 0.1]) @ np.linalg.matrix_power(T, 3)
    np.testing.assert_allclose(compile_pal_fn(f, lva=lva)(), expected)


def test_markov_init_block_marginalizes_dead_outer_variable():
    # `w` is read only by the init block, which computes `x` from it, and is dead
    # afterwards, so eager marginalization sums it out inside the init block.
    def f():
        w: Fin3 = sample([0.2, 0.3, 0.5])
        x: Bool = w == 2
        for _ in range(2):
            xn: Bool = sample(x > [[0.6, 0.4], [0.7, 0.3]])
            x = xn
        return x

    expected = np.array([0.5, 0.5]) @ np.linalg.matrix_power(T, 2)
    for lva in (True, False):
        np.testing.assert_allclose(compile_pal_fn(f, lva=lva)(), expected)
    assert _peak_cells(f, lva=True) == 6
    # Without eager marginalization `w` stays in scope through the loop.
    assert _peak_cells(f, lva=False) == 12


@LVA
def test_markov_body_yields_permuted_carries(lva):
    # The body swaps the two state variables, so every iteration swaps their axes.
    def f():
        a: Bool = sample([0.5, 0.5])
        b: Bool = sample([0.9, 0.1])
        for _ in range(3):
            t = a
            a = b
            b = t
        return a, b

    np.testing.assert_allclose(compile_pal_fn(f, lva=lva)(), np.outer([0.9, 0.1], [0.5, 0.5]))


@LVA
def test_markov_init_block_yields_permuted_locals(lva):
    # The init block draws `b`'s initial value before `a`'s and yields them in the
    # loop state's order, `a` first.
    def f():
        b: Bool = sample([0.5, 0.5])
        a: Bool = sample([0.9, 0.1])
        for _ in range(2):
            c: Bool = a
            d: Bool = b
            a = c
            b = d
        return a, b

    np.testing.assert_allclose(compile_pal_fn(f, lva=lva)(), np.outer([0.9, 0.1], [0.5, 0.5]))


@LVA
def test_markov_identity_yield_of_carry(lva):
    def f():
        a: Bool = sample([0.3, 0.7])
        b: Bool = sample([0.6, 0.4])
        for _ in range(4):
            a = a
            b = b
        return a, b

    np.testing.assert_allclose(compile_pal_fn(f, lva=lva)(), np.outer([0.3, 0.7], [0.6, 0.4]))


# ---------------------------------------------------------------------------
# Random loop counts: a mixture over the count's values
# ---------------------------------------------------------------------------


@LVA
def test_rv_bound_correlated_with_state(lva):
    # The count also initializes the state: s ends at n + n (mod 3), so the answer
    # depends on the correlation between the count and the state.
    def f():
        n: Fin3 = sample([0.2, 0.3, 0.5])
        s: Fin3 = n
        for _ in range(n):
            t: Fin3 = (s + 1) % 3
            s = t
        return s

    np.testing.assert_allclose(compile_pal_fn(f, lva=lva)(), [0.2, 0.5, 0.3])


@LVA
def test_rv_bound_returned_jointly(lva):
    # s flips once per iteration, so the joint of (n, s) pairs each count with the
    # state after that many flips.
    def f():
        n: Fin3 = sample([0.2, 0.3, 0.5])
        s: Bool = sample([0.6, 0.4])
        for _ in range(n):
            t: Bool = 1 - s
            s = t
        return n, s

    p_n = np.array([0.2, 0.3, 0.5])
    states = [np.array([0.6, 0.4]), np.array([0.4, 0.6]), np.array([0.6, 0.4])]
    expected = np.stack([p_n[k] * states[k] for k in range(3)])
    np.testing.assert_allclose(compile_pal_fn(f, lva=lva)(), expected)
