"""Nested loops: a loop in a loop body, and an inner loop over a row of an enclosing loop's
input (a row of a multi-dimensional parameter). Each program is checked against its
unrolled form, a single loop over the flattened parameter, or an exact answer, on both
backends; then what is rejected."""

import itertools

import numpy as np
import pytest
from _pal_test_utils import compile_pal_fn, compile_pal_raw

from pal import Bool, Fin, flip, sample  # noqa: F401

Fin3 = Fin(3)

GRID = np.array([[0.1, 0.6], [0.3, 0.9], [0.5, 0.2]])
CUBE = np.array([[[0.1, 0.6], [0.3, 0.9]], [[0.5, 0.2], [0.7, 0.4]]])
BACKENDS = pytest.mark.parametrize("numpy", [True, False], ids=["numpy", "xla"])


# ---------------------------------------------------------------------------
# Programs
# ---------------------------------------------------------------------------

def nested_range():
    # The inner loop reassigns the outer loop's state.
    x: Bool = False
    for _ in range(2):
        for _ in range(3):
            y: Bool = flip(0.8 if x else 0.3)
            x = y
    return x


def unrolled_range():
    x0: Bool = False
    x1: Bool = flip(0.8 if x0 else 0.3)
    x2: Bool = flip(0.8 if x1 else 0.3)
    x3: Bool = flip(0.8 if x2 else 0.3)
    x4: Bool = flip(0.8 if x3 else 0.3)
    x5: Bool = flip(0.8 if x4 else 0.3)
    x6: Bool = flip(0.8 if x5 else 0.3)
    return x6


def grid_rows(grid):
    x: Bool = False
    for row in grid:
        for q in row:
            y: Bool = flip(q if x else 1 - q)
            x = y
    return x


def flat_rows(flat):
    x: Bool = False
    for q in flat:
        y: Bool = flip(q if x else 1 - q)
        x = y
    return x


def cube_rows(cube):
    x: Bool = False
    for plane in cube:
        for row in plane:
            for q in row:
                y: Bool = flip(q if x else 1 - q)
                x = y
    return x


def random_inner_count(p):
    # The inner loop runs k times, k random: the one-hot lowering inside a scan body.
    k: Fin3 = sample([0.2, 0.5, 0.3])
    x: Bool = False
    for _ in range(2):
        for _ in range(k):
            y: Bool = flip(0.8 if x else p)
            x = y
    return x


def outer_state_and_inner_state(grid):
    # Each outer step counts, in c, how many of its row's flips came up True.
    total: Fin3 = 0
    for row in grid:
        c: Fin3 = 0
        for q in row:
            hit: Bool = flip(q)
            c = c + 1 if hit and c < 2 else c
        total = c if c > total else total
    return total


def nested_range_table(p):
    # nested_range, with each step's distribution read from a table.
    x: Bool = False
    for _ in range(2):
        for _ in range(3):
            y: Bool = sample(x > [[0.7, 0.3], [0.2, 0.8]])
            x = y
    return x


def long_conditioned(p):
    # Enough conditioning that rescaling has something to rescale.
    x: Bool = False
    for _ in range(30):
        for _ in range(4):
            y: Bool = flip(0.8 if x else p)
            observe(y, 1)  # noqa: F821
            x = y
    return x


# ---------------------------------------------------------------------------
# Semantics
# ---------------------------------------------------------------------------

def _chain(n: int, stay: float, start: float) -> np.ndarray:
    """P(x) after n steps of x' = flip(stay if x else start), from x = False."""
    p = np.array([1.0, 0.0])
    for _ in range(n):
        true = p[1] * stay + p[0] * start
        p = np.array([1 - true, true])
    return p


@BACKENDS
@pytest.mark.parametrize("lva", [True, False])
def test_nested_range_matches_the_unrolled_program(numpy, lva):
    got = np.asarray(compile_pal_fn(nested_range, numpy=numpy, lva=lva)())
    want = np.asarray(compile_pal_fn(unrolled_range, numpy=numpy, lva=lva)())
    np.testing.assert_allclose(got, want, rtol=1e-12)
    np.testing.assert_allclose(got, _chain(6, 0.8, 0.3), rtol=1e-12)


@BACKENDS
@pytest.mark.parametrize("lva", [True, False])
def test_an_inner_loop_over_a_row_matches_one_loop_over_the_flattened_parameter(numpy, lva):
    got = np.asarray(compile_pal_fn(grid_rows, numpy=numpy, lva=lva)(GRID))
    want = np.asarray(compile_pal_fn(flat_rows, numpy=numpy, lva=lva)(GRID.reshape(-1)))
    np.testing.assert_allclose(got, want, rtol=1e-12)


@BACKENDS
def test_three_levels(numpy):
    got = np.asarray(compile_pal_fn(cube_rows, numpy=numpy)(CUBE))
    want = np.asarray(compile_pal_fn(flat_rows, numpy=numpy)(CUBE.reshape(-1)))
    np.testing.assert_allclose(got, want, rtol=1e-12)


@BACKENDS
def test_an_inner_loop_with_a_random_count(numpy):
    got = np.asarray(compile_pal_fn(random_inner_count, numpy=numpy)(0.4))
    want = sum(w * _chain(2 * k, 0.8, 0.4) for k, w in enumerate([0.2, 0.5, 0.3]))
    np.testing.assert_allclose(got, want, rtol=1e-12)


@BACKENDS
def test_inner_and_outer_states(numpy):
    got = np.asarray(compile_pal_fn(outer_state_and_inner_state, numpy=numpy)(GRID))
    # By enumeration: per row, the count of hits (capped at 2); the total is the maximum.
    want = np.zeros(3)
    for flips in itertools.product([0, 1], repeat=GRID.size):
        f = np.array(flips).reshape(GRID.shape)
        w = np.prod(np.where(f == 1, GRID, 1 - GRID))
        want[min(f.sum(axis=1).max(), 2)] += w
    np.testing.assert_allclose(got, want, rtol=1e-12)


@BACKENDS
def test_a_table_in_a_nested_loop(numpy):
    got = np.asarray(compile_pal_fn(nested_range_table, numpy=numpy)(0.0))
    np.testing.assert_allclose(got, _chain(6, 0.8, 0.3), rtol=1e-12)


@BACKENDS
@pytest.mark.parametrize("rescale", ["auto", True])
def test_rescaling_composes_across_levels(numpy, rescale):
    plain = np.asarray(compile_pal_fn(long_conditioned, numpy=numpy, rescale=False)(0.3))
    tensor, log_scale = compile_pal_raw(long_conditioned, numpy=numpy, rescale=rescale)(0.3)
    assert float(log_scale) != 0.0
    np.testing.assert_allclose(np.asarray(tensor) * np.exp(float(log_scale)), plain, rtol=1e-9)


# ---------------------------------------------------------------------------
# Rejected
# ---------------------------------------------------------------------------

def test_an_enclosing_row_cannot_be_a_loop_count():
    def f(obs):
        x: Bool = False
        for q in obs:
            for _ in range(q):
                y: Bool = flip(0.5)
                x = y
        return x

    with pytest.raises(SyntaxError, match="cannot be the loop input 'q'"):
        compile_pal_fn(f)


def test_an_inner_row_cannot_hide_an_outer_one():
    def f(grid):
        x: Bool = False
        for r in grid:
            for r in r:
                y: Bool = flip(r)
                x = y
        return x

    with pytest.raises(SyntaxError, match="would hide"):
        compile_pal_fn(f)


def test_a_variable_cannot_be_a_loop_source():
    def f(obs):
        x: Bool = False
        for q in x:
            y: Bool = flip(0.5)
            x = y
        return x

    with pytest.raises(SyntaxError, match="must be a parameter of the model function, or an enclosing loop's input"):
        compile_pal_fn(f)


def row_named_scan(obs):
    x: Bool = False
    for scan in obs:
        y: Bool = flip(scan)
        x = y
    return x


def row_named_np(obs):
    x: Bool = False
    for np in obs:
        y: Bool = flip(np)
        x = y
    return x


def row_named_mask(obs):
    x: Bool = False
    for mask in obs:
        y: Bool = flip(mask)
        x = y
    return x


def row_named_carry(obs):
    x: Bool = False
    for carry in obs:
        y: Bool = flip(carry)
        x = y
    return x


@pytest.mark.parametrize("f", [row_named_scan, row_named_np, row_named_mask, row_named_carry])
def test_a_loop_input_cannot_take_a_name_the_compiled_code_uses(f):
    with pytest.raises(SyntaxError, match="has a name the compiled code uses"):
        compile_pal_fn(f)


def test_a_parameter_cannot_take_a_name_the_compiled_code_uses():
    def f(scan):
        x: Bool = flip(scan)
        return x

    with pytest.raises(SyntaxError, match="has a name the compiled code uses"):
        compile_pal_fn(f)
