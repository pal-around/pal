"""``x: T = categorical(w)``: an array of weights, one per value of ``T``.

``w`` is a top-level array parameter or a loop input. Everywhere else a parameter or a
loop input is a number, so an array cannot broadcast onto whichever axis happens to
match its length. These tests check the semantics on both backends, under every pass,
and what is rejected."""

import numpy as np
import pytest
from _pal_test_utils import compile_pal_fn, compile_pal_raw

from pal import Bool, Fin, categorical, condition, sample  # noqa: F401

Fin3 = Fin(3)
Fin4 = Fin(4)
Face = Fin(6)

THETA = np.array([0.1, 0.2, 0.3, 0.4])
ROWS = np.array([[0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25]])

BACKENDS = pytest.mark.parametrize(
    "backend", [dict(numpy=True), dict(numpy=False, jit=True)], ids=["numpy", "xla"]
)


# ---------------------------------------------------------------------------
# Programs
# ---------------------------------------------------------------------------

def top_level(theta):
    x: Fin4 = categorical(theta)
    return x


def literal_table():
    x: Fin4 = sample([0.1, 0.2, 0.3, 0.4])
    return x


def boolean(pq):
    b: Bool = categorical(pq)
    return b


def die(faces):
    roll: Face = categorical(faces)
    return roll


def top_level_in_loop(theta):
    # The same table every step; each step keeps the outcomes where x != 0.
    x: Fin4 = 0
    for _ in range(3):
        x = categorical(theta)
        condition(x != 0)
    return x


def rows_plain(rows):
    x: Fin4 = 0
    for w in rows:
        x = categorical(w)
        condition(x != 3)
    return x


def nested_rows(grid):
    # An inner loop over a row of the outer loop's input: each innermost row is a table.
    x: Fin4 = 0
    for row in grid:
        for w in row:
            x = categorical(w)
    return x


def in_branch(theta):
    c: Bool = sample([0.5, 0.5])
    x: Fin4
    if c:
        x = categorical(theta)
    else:
        x = 0
    return x


def barren(theta):
    x: Fin4 = categorical(theta)
    c: Bool = sample([0.5, 0.5])
    return c


def evidence_of_two(theta):
    x: Fin4 = categorical(theta)
    condition(x == 2)
    return x


def scalars_everywhere(p):
    # A number is an ordinary expression: in weights, conditions and branch tests.
    x: Bool = sample([1 - p, p])
    condition(p > 0.1)
    y: Bool = False
    if p > 0.5:
        y = True
    return x, y


# ---------------------------------------------------------------------------
# Semantics
# ---------------------------------------------------------------------------

@BACKENDS
def test_top_level_array_is_the_normalized_table(backend):
    got = np.asarray(compile_pal_fn(top_level, **backend)(np.array([1.0, 2.0, 3.0, 4.0])))
    np.testing.assert_allclose(got, THETA, rtol=1e-12)


@BACKENDS
def test_integer_weights_are_normalized(backend):
    got = np.asarray(compile_pal_fn(top_level, **backend)(np.array([1, 2, 3, 4])))
    np.testing.assert_allclose(got, THETA, rtol=1e-12)


def test_equals_the_literal_table():
    got = compile_pal_fn(top_level)(THETA)
    want = compile_pal_fn(literal_table)()
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_a_python_list_is_an_array():
    np.testing.assert_allclose(compile_pal_fn(top_level)([1.0, 2.0, 3.0, 4.0]), THETA, rtol=1e-12)


@BACKENDS
def test_other_domains(backend):
    np.testing.assert_allclose(np.asarray(compile_pal_fn(boolean, **backend)(np.array([1.0, 3.0]))), [0.25, 0.75])
    faces = np.arange(1.0, 7.0)
    np.testing.assert_allclose(np.asarray(compile_pal_fn(die, **backend)(faces)), faces / faces.sum(), rtol=1e-12)


@BACKENDS
@pytest.mark.parametrize("lva", [True, False])
@pytest.mark.parametrize("reorder", [True, False])
def test_top_level_array_in_a_loop(backend, lva, reorder):
    got = np.asarray(compile_pal_fn(top_level_in_loop, lva=lva, reorder=reorder, **backend)(THETA))
    # Each step keeps 0.9 of the mass; the last step's x has the table without 0.
    want = 0.9**2 * np.array([0.0, 0.2, 0.3, 0.4])
    np.testing.assert_allclose(got, want, rtol=1e-12)


def _rows_want(rows):
    kept = np.prod(1 - rows[:-1, 3])
    last = rows[-1] / rows[-1].sum()
    return kept * np.where(np.arange(4) == 3, 0.0, last)


@BACKENDS
@pytest.mark.parametrize("lva", [True, False])
@pytest.mark.parametrize("reorder", [True, False])
def test_per_iteration_rows(backend, lva, reorder):
    got = np.asarray(compile_pal_fn(rows_plain, lva=lva, reorder=reorder, **backend)(ROWS))
    np.testing.assert_allclose(got, _rows_want(ROWS), rtol=1e-12)


@BACKENDS
def test_rows_of_an_enclosing_loops_input(backend):
    grid = np.arange(1.0, 25.0).reshape(2, 3, 4)
    got = np.asarray(compile_pal_fn(nested_rows, **backend)(grid))
    np.testing.assert_allclose(got, grid[-1, -1] / grid[-1, -1].sum(), rtol=1e-12)


@BACKENDS
def test_in_a_branch(backend):
    got = np.asarray(compile_pal_fn(in_branch, **backend)(THETA))
    np.testing.assert_allclose(got, 0.5 * THETA + 0.5 * np.eye(4)[0], rtol=1e-12)


@BACKENDS
def test_a_zero_row_is_zero_mass(backend):
    # Normalization is total, as for sample: a row of zeros drops its mass, without NaN.
    np.testing.assert_array_equal(np.asarray(compile_pal_fn(top_level, **backend)(np.zeros(4))), np.zeros(4))
    rows = ROWS.copy()
    rows[1] = 0.0
    got = np.asarray(compile_pal_fn(rows_plain, **backend)(rows))
    np.testing.assert_array_equal(got, np.zeros(4))


@pytest.mark.parametrize("prune", [True, False])
def test_a_barren_categorical_is_kept(prune):
    # x affects nothing returned, but a zero row would drop all the mass, so pruning
    # must not remove the statement.
    np.testing.assert_allclose(compile_pal_fn(barren, prune=prune)(THETA), [0.5, 0.5])
    np.testing.assert_array_equal(compile_pal_fn(barren, prune=prune)(np.zeros(4)), [0.0, 0.0])


def test_a_loop_with_categorical_rescales_and_recovers_the_mass():
    # Its rows may sum to zero, so the compiler rescales the loop; the mass is the same.
    tensor, log_scale = compile_pal_raw(rows_plain)(ROWS)
    np.testing.assert_allclose(np.asarray(tensor) * np.exp(log_scale), _rows_want(ROWS), rtol=1e-12)


def test_gradient_with_respect_to_the_weights():
    import jax
    import jax.numpy as jnp

    from pal.query import log_evidence

    jax.config.update("jax_enable_x64", True)
    program = compile_pal_raw(evidence_of_two, numpy=False, jit=True)
    theta = jnp.asarray([1.0, 2.0, 3.0, 4.0])
    got = jax.grad(lambda t: log_evidence(program(t)))(theta)
    # log(theta[2] / sum(theta))
    want = np.eye(4)[2] / 3.0 - 1.0 / 10.0
    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-12)


@BACKENDS
def test_numbers_are_expressions(backend):
    got = np.asarray(compile_pal_fn(scalars_everywhere, **backend)(0.7))
    np.testing.assert_allclose(got, [[0.0, 0.3], [0.0, 0.7]], rtol=1e-12)


# ---------------------------------------------------------------------------
# Rejected when the program is compiled
# ---------------------------------------------------------------------------

def _random_variable(theta):
    x: Fin4 = sample([0.25, 0.25, 0.25, 0.25])
    y: Fin4 = categorical(x)
    return y


def _literal(theta):
    x: Fin4 = categorical([0.1, 0.2, 0.3, 0.4])
    return x


def _two_arguments(theta):
    x: Fin4 = categorical(theta, theta)
    return x


def _keyword(theta):
    x: Fin4 = categorical(w=theta)
    return x


def _no_argument(theta):
    x: Fin4 = categorical()
    return x


def _sampled_variable(theta):
    x: Fin4 = categorical(_)
    return x


def _undefined(theta):
    x: Fin4 = categorical(nope)  # noqa: F821
    return x


def _in_a_weight(theta):
    x: Fin4 = sample(categorical(theta))
    return x


def _in_a_condition(theta):
    x: Fin4 = sample([0.25, 0.25, 0.25, 0.25])
    condition(categorical(theta) == x)
    return x


def _random_variable_in_a_loop(theta):
    x: Fin4 = 0
    for _ in range(2):
        y: Fin4 = categorical(x)
        x = y
    return x


@pytest.mark.parametrize(
    "program, message",
    [
        (_random_variable, "'x' is neither"),
        (_random_variable_in_a_loop, "'x' is neither"),
        (_literal, r"write a literal table as sample\(\[...\]\)"),
        (_two_arguments, "takes one argument"),
        (_keyword, "takes one argument"),
        (_no_argument, "takes one argument"),
        (_sampled_variable, "'_' is neither"),
        (_undefined, "'nope' is not defined"),
        (_in_a_weight, "not part of an expression"),
        (_in_a_condition, "not part of an expression"),
    ],
    ids=lambda v: v.__name__.strip("_") if callable(v) else "",
)
def test_rejected_when_compiled(program, message):
    with pytest.raises(SyntaxError, match=message):
        compile_pal_fn(program)


# ---------------------------------------------------------------------------
# Rejected when the shapes are known: as NumPy runs the program, or as JAX traces it
# ---------------------------------------------------------------------------

def _bare_array_in_sample(theta):
    x: Fin4 = sample(theta)
    return x


def _array_in_a_larger_weight(theta, c=2.0):
    x: Fin4 = sample(theta * c)
    return x


def _array_in_a_condition(theta):
    x: Fin4 = sample([0.25, 0.25, 0.25, 0.25])
    condition(theta > 0.15)
    return x


def _array_in_a_branch_test(theta):
    x: Fin4 = 0
    if theta > 0.15:
        x = 1
    return x


def _array_assigned(theta):
    x: Fin4 = theta
    return x


def _row_in_sample(rows):
    x: Fin4 = 0
    for w in rows:
        x = sample(w)
    return x


def _row_in_a_condition(rows):
    x: Fin4 = 0
    for w in rows:
        x = sample(1)
        condition(w > 0.15)
    return x


def _row_in_a_branch_test(rows):
    x: Fin4 = 0
    for w in rows:
        x = sample(1)
        if w > 0.15:
            x = 0
    return x


@BACKENDS
@pytest.mark.parametrize(
    "program, scalar, array, message",
    [
        (_bare_array_in_sample, 0.5, THETA, "parameter 'theta' is an array"),
        (_array_in_a_larger_weight, 0.5, THETA, "parameter 'theta' is an array"),
        (_array_in_a_condition, 0.5, THETA, "parameter 'theta' is an array"),
        (_array_in_a_branch_test, 0.5, THETA, "parameter 'theta' is an array"),
        (_array_assigned, 2, np.array([0, 1, 2, 3]), "parameter 'theta' is an array"),
        (_row_in_sample, THETA[:3], ROWS, "loop input 'w' is an array"),
        (_row_in_a_condition, THETA[:3], ROWS, "loop input 'w' is an array"),
        (_row_in_a_branch_test, THETA[:3], ROWS, "loop input 'w' is an array"),
    ],
    ids=lambda v: v.__name__.strip("_") if callable(v) else "",
)
def test_an_array_outside_categorical_is_an_error(backend, program, scalar, array, message):
    program = compile_pal_fn(program, **backend)
    program(scalar)  # a number is fine
    with pytest.raises(AssertionError, match=message + r"; an array of weights is read by categorical"):
        program(array)


@BACKENDS
@pytest.mark.parametrize(
    "weights",
    [np.array([0.5, 0.5, 0.0]), np.ones(5), np.ones((4, 4)), np.array(0.25)],
    ids=["too-short", "too-long", "two-dimensional", "a-number"],
)
def test_categorical_needs_one_weight_per_value(backend, weights):
    with pytest.raises(AssertionError, match=r"categorical\(theta\) needs a one-dimensional array of one weight"):
        compile_pal_fn(top_level, **backend)(weights)


@BACKENDS
def test_a_row_of_the_wrong_length_is_an_error(backend):
    with pytest.raises(AssertionError, match=r"categorical\(w\) needs .* not shape \(3,\)"):
        compile_pal_fn(rows_plain, **backend)(ROWS[:, :3])
