"""Loops over the rows of a parameter (``for p in theta``).

The loop gives its body one row of a parameter per iteration (one trainable probability
per step, say): the parameter's leading axis is the iteration, as ``jax.lax.scan``
slices its inputs. These tests check the semantics against the unrolled model, on both
backends, and what is rejected."""

import re

import numpy as np
import pytest
from _pal_test_utils import compile_pal_fn, parse_ir

from pal import Bool, Fin, categorical, sample  # noqa: F401

Fin4 = Fin(4)

THETA = np.array([0.1, 0.25, 0.5, 0.75])
ROWS = np.array([[0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25]])


# ---------------------------------------------------------------------------
# Programs
# ---------------------------------------------------------------------------

def chain_loop(theta):
    # Step i flips with probability theta[i] of staying True once True.
    x: Bool = False
    for p in theta:
        y: Bool = sample(p if x else [1 - p, p])
        x = y
    return x


def chain_unrolled(a, b, c, d):
    x0: Bool = False
    x1: Bool = sample(a if x0 else [1 - a, a])
    x2: Bool = sample(b if x1 else [1 - b, b])
    x3: Bool = sample(c if x2 else [1 - c, c])
    x4: Bool = sample(d if x3 else [1 - d, d])
    return x4


def table_loop(rows):
    # categorical(w) reads the row as this step's table over the domain.
    x: Fin4 = 0
    for w in rows:
        y: Fin4 = categorical(w)
        x = y
    return x


def two_inputs(theta, rows):
    x: Fin4 = 0
    t: Bool = False
    for p, w in zip(theta, rows):
        y: Fin4 = categorical(w)
        u: Bool = sample([1 - p, p])
        x = y
        t = u
    return x, t


# ---------------------------------------------------------------------------
# The loop equals the unrolled model
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("numpy", [True, False], ids=["numpy", "xla"])
@pytest.mark.parametrize("lva", [True, False])
def test_scalar_rows_match_the_unrolled_model(numpy, lva):
    got = np.asarray(compile_pal_fn(chain_loop, numpy=numpy, lva=lva)(THETA))
    want = np.asarray(compile_pal_fn(chain_unrolled, numpy=numpy, lva=lva)(*THETA))
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("numpy", [True, False], ids=["numpy", "xla"])
def test_a_row_of_numbers_is_the_step_s_table(numpy):
    # Every step's weights are independent of the state, so the answer is the last row.
    got = np.asarray(compile_pal_fn(table_loop, numpy=numpy)(ROWS))
    np.testing.assert_allclose(got, ROWS[-1], rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("numpy", [True, False], ids=["numpy", "xla"])
def test_two_inputs_are_bound_in_order(numpy):
    got = np.asarray(compile_pal_fn(two_inputs, numpy=numpy)(THETA[:3], ROWS))
    # The two carries are independent: the last row for x, and theta[-1] for t.
    np.testing.assert_allclose(got.sum(axis=0), [1 - THETA[2], THETA[2]], rtol=1e-12)
    np.testing.assert_allclose(got.sum(axis=1), ROWS[-1], rtol=1e-12)


def test_gradients_match_the_unrolled_model():
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    loop = compile_pal_fn(chain_loop, numpy=False)
    unrolled = compile_pal_fn(chain_unrolled, numpy=False)
    theta = jnp.asarray(THETA)
    got = jax.grad(lambda t: loop(t)[1])(theta)
    want = jax.grad(lambda t: unrolled(t[0], t[1], t[2], t[3])[1])(theta)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-12, atol=1e-15)


# ---------------------------------------------------------------------------
# What the emitted program looks like
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("numpy", [True, False], ids=["numpy", "xla"])
def test_a_list_is_accepted_as_the_inputs(numpy):
    got = np.asarray(compile_pal_fn(chain_loop, numpy=numpy)(list(THETA)))
    want = np.asarray(compile_pal_fn(chain_loop, numpy=numpy)(THETA))
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_the_inputs_become_the_scan_s_xs(capsys):
    compile_pal_fn(chain_loop, numpy=True, print_compiled=True)
    program = capsys.readouterr().out
    assert "xs=(np.asarray(theta),)" in program
    # The body takes the row tuple and unpacks this iteration's row from it.
    assert re.search(r"def __scan\d+\(carry, __xs\d+\):", program)
    assert re.search(r"\(p,\) = __xs\d+", program)


def test_a_loop_without_inputs_has_no_xs(capsys):
    def plain():
        x: Bool = sample([0.7, 0.3])
        for _ in range(3):
            z: Bool = sample(1 if z == x else 0)
            x = z
        return x

    compile_pal_fn(plain, numpy=True, print_compiled=True)
    program = capsys.readouterr().out
    assert "xs=None" in program
    assert re.search(r"def __scan\d+\(carry, _\):", program)
    assert "__xs" not in program


# ---------------------------------------------------------------------------
# Rejections
# ---------------------------------------------------------------------------

def test_a_row_inside_a_larger_expression_must_be_a_scalar():
    def bad(rows):
        x: Fin4 = 0
        for w in rows:
            y: Fin4 = sample(w if x == 0 else 1)
            x = y
        return x

    # A scalar row is fine in an expression; an array row is caught where its shape is
    # known -- as the program runs, or as JAX traces it.
    compile_pal_fn(bad, numpy=True)(np.array([0.5, 0.25, 0.75]))
    with pytest.raises(AssertionError, match=r"read by categorical\(w\)"):
        compile_pal_fn(bad, numpy=True)(ROWS)


def test_a_wrong_leading_dimension_is_an_error():
    # zip runs over rows of both parameters at once, so their leading axes must agree.
    with pytest.raises(AssertionError, match=r"different leading dimensions: \[2, 3\]"):
        compile_pal_fn(two_inputs, numpy=True)(THETA[:2], ROWS)


def test_the_source_must_be_a_parameter():
    def bad():
        x: Bool = False
        for p in THETA:
            y: Bool = sample([1 - p, p])
            x = y
        return x

    with pytest.raises(SyntaxError, match="must be a parameter of the model function"):
        parse_ir(bad)


def test_a_row_name_cannot_be_reused_by_a_variable():
    def bad(theta):
        x: Bool = False
        for p in theta:
            p: Bool = sample([0.5, 0.5])
            y: Bool = sample([0.5, 0.5])
            x = y
        return x

    with pytest.raises(SyntaxError, match="'p' is a per-iteration input of a loop; it cannot be assigned"):
        parse_ir(bad)
