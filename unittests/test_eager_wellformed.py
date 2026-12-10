"""Well-formedness ("type checking") of the marginalization-free IR, performed by
``check_wellformed`` (pal/src/eager.py) after yield normalization and before
reorder and kill insertion, in both lva modes.

The parser gives every binding a fresh IR name and rejects reads of undefined names
itself, so most ill-formed IR cannot come from a program. The tests of rejections
build the IR directly and run the two passes on it."""

import numpy as np
import pytest
from _pal_test_utils import compile_pal_fn

from pal import Bool, sample
from pal.src.eager import IRWellFormednessError, check_wellformed
from pal.src.scope import normalize_yields
from pal.src.syntax import (
    BinOp,
    Domain,
    ExprBinOp,
    ExprIfThenElse,
    StmtIfThenElse,
    StmtMarkov,
    StmtReturn,
    StmtSample,
    StmtYield,
    VarName,
)

LVA = pytest.mark.parametrize("lva", [True, False])


def _sample(var: str, given: str | None = None) -> StmtSample:
    """``var: Bool = sample(...)``, whose weight reads ``given`` when one is named."""
    wpp = ExprIfThenElse(ExprBinOp(VarName("_"), BinOp.EQ, VarName(given) if given else 0), 0.9, 0.1)
    return StmtSample(VarName(var), Domain("Bool"), wpp)


def _yield(*vs: str) -> StmtYield:
    return StmtYield([VarName(v) for v in vs])


def _loop(state: str, init_block: list, body: list) -> StmtMarkov:
    return StmtMarkov(vars=[VarName(state)], init_block=init_block, repeat=2, statements=body)


def _check(stmts: list) -> None:
    """The front end's yield normalization and well-formedness check."""
    normalize_yields(stmts)
    check_wellformed(stmts)


@LVA
def test_use_before_definition_is_rejected(lva):
    # In the IR, the IR check rejects it; in a program, the front end does.
    stmts = [
        _sample("x0"),
        # 'ghost' is read in the loop body's weight expression but never defined.
        _loop("x", [_yield("x0")], [_sample("y", "ghost"), _yield("y")]),
        StmtReturn([VarName("x")]),
    ]
    with pytest.raises(IRWellFormednessError, match=r"\['ghost'\] used before definition"):
        _check(stmts)

    def program():
        x: Bool = sample(1 if x == ghost else 0)
        return x

    with pytest.raises(SyntaxError, match="'ghost' is not defined"):
        compile_pal_fn(program, lva=lva)


def test_loop_body_rebinding_enclosing_var_is_rejected():
    # The body samples `w`, a name already in scope outside the loop. Names must be
    # fresh, and the closed-form loop liveness relies on it (def(body) = 0 with
    # respect to enclosing variables) -- the inner variable must be renamed.
    stmts = [
        _sample("w"),
        _sample("x"),
        _loop("y", [_yield("x")], [_sample("z", "w"), _sample("w"), _yield("z")]),
        StmtReturn([VarName("y")]),
    ]
    with pytest.raises(IRWellFormednessError, match=r"\['w'\] already defined"):
        _check(stmts)


@LVA
def test_loop_body_reading_enclosing_var_is_accepted(lva):
    # Reading (not rebinding) an enclosing variable in the body is allowed: `w` stays
    # live across iterations and is marginalized after.
    def good():
        w: Bool = sample([0.7, 0.3])
        y: Bool = sample([0.5, 0.5])
        for _ in range(2):
            z: Bool = sample(0.8 if z == w else 0.2)
            y = z
        return y

    compile_pal_fn(good, lva=lva)()


@LVA
def test_well_formed_program_is_accepted(lva):
    def good():
        x: Bool = sample([0.6, 0.4])
        y: Bool = sample(0.9 if x == 0 else 0.1)
        return y

    compile_pal_fn(good, lva=lva)()


# ---------------------------------------------------------------------------
# Fresh names
# ---------------------------------------------------------------------------


def test_redefining_a_dead_variable_is_rejected():
    # `x` is no longer read when it is redefined, but it is still in scope: the
    # source language has no marginalization, so the name is not fresh.
    body = [_sample("x"), _sample("y", "x"), _sample("x"), _sample("z", "x"), _yield("z")]
    stmts = [_sample("w0"), _loop("w", [_yield("w0")], body), StmtReturn([VarName("w")])]
    with pytest.raises(IRWellFormednessError, match=r"\['x'\] already defined"):
        _check(stmts)


def test_if_return_name_already_in_scope_is_rejected():
    branch = StmtIfThenElse(
        return_vars=[VarName("out")],
        conditions=[ExprBinOp(VarName("c"), BinOp.EQ, 0)],
        blocks=[[_sample("a"), _yield("a")], [_sample("b"), _yield("b")]],
        yields=[[VarName("a")], [VarName("b")]],
    )
    stmts = [_sample("c"), _sample("out"), branch, StmtReturn([VarName("out")])]
    with pytest.raises(IRWellFormednessError, match=r"\['out'\] already defined"):
        _check(stmts)


def test_markov_carry_name_already_in_scope_is_rejected():
    stmts = [
        _sample("x"),
        _sample("y"),
        _loop("y", [_yield("x")], [_sample("z", "y"), _yield("z")]),
        StmtReturn([VarName("y")]),
    ]
    with pytest.raises(IRWellFormednessError, match=r"\['y'\] already defined"):
        _check(stmts)


@LVA
def test_sibling_branches_may_reuse_a_local_name(lva):
    # Each branch is its own scope, so both may bind `t` (which, bound by every branch,
    # is also a result of the if).
    def good():
        c: Bool = sample([0.6, 0.4])
        out: Bool
        if c == 0:
            t: Bool = sample([0.9, 0.1])
            out = t
        else:
            t: Bool = sample([0.2, 0.8])
            out = t
        return out

    r = compile_pal_fn(good, lva=lva)()
    np.testing.assert_allclose(r, [0.6 * 0.9 + 0.4 * 0.2, 0.6 * 0.1 + 0.4 * 0.8])


@LVA
def test_name_may_be_reused_after_its_block_ends(lva):
    # `t` is local to the first branch; once the if ends the name is free again.
    def good():
        c: Bool = sample([0.6, 0.4])
        out: Bool
        if c == 0:
            t: Bool = sample([0.9, 0.1])
            out = t
        else:
            u: Bool = sample([0.2, 0.8])
            out = u
        t: Bool = sample(0.7 if t == out else 0.3)
        return t

    r = compile_pal_fn(good, lva=lva)()
    p_out = np.array([0.6 * 0.9 + 0.4 * 0.2, 0.6 * 0.1 + 0.4 * 0.8])
    expected = np.array([p_out[0] * 0.7 + p_out[1] * 0.3, p_out[0] * 0.3 + p_out[1] * 0.7])
    np.testing.assert_allclose(r, expected)


# ---------------------------------------------------------------------------
# Init blocks
# ---------------------------------------------------------------------------


def test_init_block_locals_not_visible_in_body():
    # The body reads `u`, a local of the init block.
    init_block = [_sample("u"), _sample("x0", "u"), _yield("x0")]
    stmts = [_loop("x", init_block, [_sample("xn", "u"), _yield("xn")]), StmtReturn([VarName("x")])]
    with pytest.raises(IRWellFormednessError, match=r"\['u'\] used before definition"):
        _check(stmts)


def test_init_block_use_before_definition_is_rejected():
    init_block = [_sample("x0", "ghost"), _yield("x0")]
    stmts = [_loop("x", init_block, [_sample("xn"), _yield("xn")]), StmtReturn([VarName("x")])]
    with pytest.raises(IRWellFormednessError, match=r"\['ghost'\] used before definition"):
        _check(stmts)


def test_init_block_local_shadowing_outer_name_is_rejected():
    init_block = [_sample("u"), _yield("u")]
    stmts = [
        _sample("u"),
        _loop("x", init_block, [_sample("xn"), _yield("xn")]),
        StmtReturn([VarName("x")]),
    ]
    with pytest.raises(IRWellFormednessError, match=r"\['u'\] already defined"):
        _check(stmts)


def test_init_block_and_body_may_share_a_local_name():
    # The init block's locals are gone by the time the body runs.
    init_block = [_sample("t"), _yield("t")]
    stmts = [_loop("x", init_block, [_sample("t", "x"), _yield("t")]), StmtReturn([VarName("x")])]
    _check(stmts)
