"""Tests that PAL surfaces expected syntax and compilation errors.

These call ``_pal_impl`` directly (rather than going through ``@pal``) so the
original ``SyntaxError`` / ``CompilationError`` propagates out without being
turned into a ``SystemExit`` by the user-facing wrapper.
"""

import numpy as np
import pytest
from _pal_test_utils import DEFAULT_KWARGS, compile_pal_fn

from pal import Bool, Fin, sample
from pal.src.compile import CompilationError, CompileContext, compile_pal
from pal.src.main import front_end
from pal.src.syntax import Domain, StmtMarkov, StmtSample

Fin3 = Fin(3)


# ---------------------------------------------------------------------------
# Top-level structural errors
# ---------------------------------------------------------------------------


def test_missing_return_statement_is_rejected():
    def f():
        x: Bool = sample([0.5, 0.5])

    with pytest.raises(SyntaxError, match="PAL functions must have a return statement"):
        compile_pal_fn(f)


def test_statements_after_return_are_rejected():
    def f():
        x: Bool = sample([0.5, 0.5])
        return x
        y: Bool = sample([0.5, 0.5])

    with pytest.raises(SyntaxError, match="No statements allowed after return statement"):
        compile_pal_fn(f)


def test_return_must_be_variables_only():
    def f():
        x: Bool = sample([0.5, 0.5])
        return 42  # numeric literal is not a variable

    with pytest.raises(SyntaxError, match="Return values must be variables"):
        compile_pal_fn(f)


def test_a_variable_returned_twice_gives_the_diagonal_joint():
    def f():
        x: Bool = sample([0.4, 0.6])
        return x, x

    np.testing.assert_allclose(np.asarray(compile_pal_fn(f)()), [[0.4, 0], [0, 0.6]])


# ---------------------------------------------------------------------------
# Expression-level parse errors
# ---------------------------------------------------------------------------


def test_empty_probability_table_is_rejected():
    def f():
        x: Bool = sample([])
        return x

    with pytest.raises(SyntaxError, match="Probability table cannot be empty"):
        compile_pal_fn(f)


# ---------------------------------------------------------------------------
# Loop errors
# ---------------------------------------------------------------------------


def test_range_count_must_be_nonnegative():
    def f():
        y: Bool = sample([0.5, 0.5])
        for _ in range(-1):
            z: Bool = sample(1 if z == y else 0)
            y = z

        return y

    with pytest.raises(
        SyntaxError,
        match=r"The count in 'range\(n\)' must be a non-negative integer literal, a parameter, or a variable",
    ):
        compile_pal_fn(f)


def test_init_and_body_must_yield_the_same_types():
    # The parser keeps a loop's state at one type, so the IR here is a parsed loop whose
    # initial value is then made a Fin3, and the code generator is run on it directly.
    def f():
        y: Bool = sample([0.5, 0.5])
        for _ in range(2):
            z: Bool = sample([0.5, 0.5])
            y = z
        return y

    kwargs = dict(DEFAULT_KWARGS)
    parsing_ctxt, _, _ = front_end(f, kwargs)
    loop = next(s for s in parsing_ctxt.pal_stmts if isinstance(s, StmtMarkov))
    initial = next(s for s in loop.init_block if isinstance(s, StmtSample))
    initial.support, initial.wpp = Domain("Fin3"), 1
    ctxt = CompileContext(
        kwargs=kwargs,
        non_deterministic_params=parsing_ctxt.non_deterministic_params,
        scalar_params=parsing_ctxt.scalar_params,
        func_globals=f.__globals__,
    )
    with pytest.raises(CompilationError, match="markov body yields values of types"):
        compile_pal(ctxt, parsing_ctxt.pal_stmts)


# ---------------------------------------------------------------------------
# Compile-time errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lva", [True, False])
def test_redefining_a_variable_in_scope_is_rejected(lva):
    """A block assigns each name once, whether or not eager marginalization is
    enabled."""

    def f():
        x: Bool = sample([0.5, 0.5])
        x: Bool = sample([0.3, 0.7])
        return x

    with pytest.raises(SyntaxError, match="'x' is already assigned in this block"):
        compile_pal_fn(f, lva=lva)


def test_reserved_double_underscore_prefix_is_rejected():
    def f():
        __x: Bool = sample([0.5, 0.5])
        return __x

    with pytest.raises(CompilationError, match=r"Variable __x cannot begin with reserved prefix '__'"):
        compile_pal_fn(f)
