"""Branches and loops: ``if`` and ``for``.

Each program is checked against its distribution computed directly (a table by hand, a
binomial, or a product of transition matrices), on both backends; then the names the IR
gets, and what is rejected."""

import math

import numpy as np
import pytest
from _pal_test_utils import compile_pal_fn, parse_ir

from pal import Bool, Fin, categorical, condition, observe, sample  # noqa: F401
from pal.src.syntax import StmtIfThenElse, StmtMarkov, StmtSample

Fin3 = Fin(3)
Fin4 = Fin(4)

OBS = np.array([1, 0, 1, 1])
THETA = np.array([0.1, 0.25, 0.5, 0.75])
ROWS = np.array([[0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25], [0.7, 0.1, 0.1, 0.1]])


# ---------------------------------------------------------------------------
# Programs and their distributions
# ---------------------------------------------------------------------------

def declared(p):
    c: Bool = sample([1 - p, p])
    z: Fin3
    if c:
        z = sample([0.2, 0.3, 0.5])
    else:
        z = 2
    return c, z


def both_branches(p):
    c: Bool = sample([1 - p, p])
    if c:
        z: Fin3 = sample([0.2, 0.3, 0.5])
    else:
        z: Fin3 = 2
    return c, z


def keeps_old_value(p):
    c: Bool = sample([1 - p, p])
    z: Fin3 = 1
    if c:
        z = 2
    return c, z


def elif_chain(p):
    k: Fin3 = sample([0.2, 0.3, 0.5])
    z: Bool
    if k == 0:
        z = True
    elif k == 1:
        z = sample([1 - p, p])
    else:
        z = False
    return k, z


def walk(p, n):
    x: Fin4 = 0
    for _ in range(n):
        step: Bool = sample([1 - p, p])
        x = x + step if x < 3 else x
    return x


def swap(p):
    a: Bool = sample([1 - p, p])
    b: Bool = False
    for _ in range(3):
        t = a
        a = b
        b = t
    return a, b


def rows(obs, p):
    h: Bool = sample([0.5, 0.5])
    for o in obs:
        h_next: Bool = sample(h > [[1 - p, p], [p, 1 - p]])
        seen: Bool = sample(h_next > [[0.8, 0.2], [0.3, 0.7]])
        observe(seen, o)
        h = h_next
    return h


def zipped(theta, rows):
    x: Fin4 = 0
    t: Bool = False
    for p, w in zip(theta, rows):
        x = categorical(w)
        t = sample([1 - p, p])
    return x, t


def initial_value_read_later(p):
    x: Bool = sample([1 - p, p])
    y = x
    for _ in range(2):
        x = sample(x > [[0.9, 0.1], [0.2, 0.8]])
    return x, y


def initial_value_moved_past(p):
    x: Bool = sample([1 - p, p])
    z: Bool = sample([0.3, 0.7])
    observe(z, 1)
    for _ in range(2):
        x = sample(x > [[0.9, 0.1], [0.2, 0.8]])
    return x


def one_moved_one_kept(p):
    a: Bool = sample([1 - p, p])
    b: Bool = sample([0.4, 0.6])
    c = b
    for _ in range(3):
        a2: Bool = sample(a > [[0.9, 0.1], [0.2, 0.8]])
        b2: Bool = sample(b > [[0.7, 0.3], [0.5, 0.5]])
        a = a2
        b = b2
    return a, b, c


def condition_in_a_branch(p):
    c: Bool = sample([1 - p, p])
    x: Bool = sample([0.4, 0.6])
    if c:
        condition(x)
    return c, x


def condition_in_a_loop(obs):
    h: Bool = sample([0.5, 0.5])
    for o in obs:
        h = sample(h > [[0.8, 0.2], [0.3, 0.7]])
        if o == 1:
            condition(h)
    return h


def count_reassigned(p):
    k: Fin4 = sample([0.1, 0.2, 0.3, 0.4])
    x: Fin4 = 0
    for _ in range(k):
        x = x + 1 if x < 3 else x
        k = 0
    return x


def random_count(p):
    tries: Fin4 = sample([0.1, 0.2, 0.3, 0.4])
    hits: Fin4 = 0
    for _ in range(tries):
        hit: Bool = sample([1 - p, p])
        hits = hits + hit
    return hits


def if_in_loop(p):
    x: Fin4 = 1
    for _ in range(5):
        if 0 < x < 3:
            up: Bool = sample([1 - p, p])
            x = x + 1 if up else x - 1
    return x


def sibling_loops(obs, p):
    c: Bool = sample([1 - p, p])
    d: Bool
    if c:
        for r in obs:
            a: Bool = sample([0.3, 0.7])
            observe(a, r)
        d = True
    else:
        for r in obs:
            a: Bool = sample([0.6, 0.4])
            observe(a, r)
        d = False
    return c


def _binomial(n, p, size):
    """P(k successes in n trials), for k < size."""
    return np.array([math.comb(n, k) * p**k * (1 - p) ** (n - k) if k <= n else 0.0 for k in range(size)])


def _hmm(obs, p):
    """``rows``: P(h, every observation) by the forward recursion."""
    move = np.array([[1 - p, p], [p, 1 - p]])
    emit = np.array([[0.8, 0.2], [0.3, 0.7]])
    alpha = np.array([0.5, 0.5])
    for o in obs:
        alpha = (alpha @ move) * emit[:, o]
    return alpha


def _conditioned_chain(obs):
    """``condition_in_a_loop``: each step moves h, then keeps only h = True where o is 1."""
    move = np.array([[0.8, 0.2], [0.3, 0.7]])
    alpha = np.array([0.5, 0.5])
    for o in obs:
        alpha = alpha @ move
        if o == 1:
            alpha = alpha * [0, 1]
    return alpha


def _reflected_walk(p, steps):
    """``if_in_loop``: from 1, a step up or down while 0 < x < 3; 0 and 3 absorb."""
    move = np.array([[1, 0, 0, 0], [1 - p, 0, p, 0], [0, 1 - p, 0, p], [0, 0, 0, 1]])
    return np.array([0, 1, 0, 0]) @ np.linalg.matrix_power(move, steps)


_X_MOVE = np.array([[0.9, 0.1], [0.2, 0.8]])
_B_MOVE = np.array([[0.7, 0.3], [0.5, 0.5]])
_COIN = np.array([0.7, 0.3])  # [1 - p, p] at p = 0.3


def _joint_with_start(start, move, steps):
    """P(x after ``steps`` moves, x's initial value), from ``start``."""
    return (start[:, None] * np.linalg.matrix_power(move, steps)).T


PROGRAMS = [
    (declared, (0.3,), [[0, 0, 0.7], 0.3 * np.array([0.2, 0.3, 0.5])]),
    (both_branches, (0.3,), [[0, 0, 0.7], 0.3 * np.array([0.2, 0.3, 0.5])]),
    (keeps_old_value, (0.3,), [[0, 0.7, 0], [0, 0, 0.3]]),
    (elif_chain, (0.3,), [[0, 0.2], [0.3 * 0.7, 0.3 * 0.3], [0.5, 0]]),
    # x is the number of successes, capped at 3.
    (walk, (0.4, 5), np.r_[_binomial(5, 0.4, 3), 1 - _binomial(5, 0.4, 3).sum()]),
    # Three swaps: b holds a's initial value and a holds False.
    (swap, (0.3,), [_COIN, [0, 0]]),
    (rows, (OBS, 0.2), _hmm(OBS, 0.2)),
    # The last row decides x, and the last theta decides t.
    (zipped, (THETA, ROWS), np.outer(ROWS[-1], [1 - THETA[-1], THETA[-1]])),
    (initial_value_read_later, (0.3,), _joint_with_start(_COIN, _X_MOVE, 2)),
    (initial_value_moved_past, (0.3,), 0.7 * _COIN @ np.linalg.matrix_power(_X_MOVE, 2)),
    (
        one_moved_one_kept,
        (0.3,),
        np.einsum(
            "a,bc->abc",
            _COIN @ np.linalg.matrix_power(_X_MOVE, 3),
            _joint_with_start(np.array([0.4, 0.6]), _B_MOVE, 3),
        ),
    ),
    # The outcomes with c and not x are dropped.
    (condition_in_a_branch, (0.3,), [[0.7 * 0.4, 0.7 * 0.6], [0, 0.3 * 0.6]]),
    (condition_in_a_loop, (OBS,), _conditioned_chain(OBS)),
    # The loop runs k times, k as sampled: x ends at k.
    (count_reassigned, (0.3,), [0.1, 0.2, 0.3, 0.4]),
    (random_count, (0.6,), sum(w * _binomial(k, 0.6, 4) for k, w in enumerate([0.1, 0.2, 0.3, 0.4]))),
    (if_in_loop, (0.45,), _reflected_walk(0.45, 5)),
    # P(c) times the probability of the observations [1, 0, 1, 1] in c's branch.
    (sibling_loops, (OBS, 0.3), [0.7 * 0.4 * 0.6 * 0.4 * 0.4, 0.3 * 0.7 * 0.3 * 0.7 * 0.7]),
]


@pytest.mark.parametrize("numpy", [True, False], ids=["numpy", "xla"])
@pytest.mark.parametrize("program, args, want", PROGRAMS, ids=[p[0].__name__ for p in PROGRAMS])
def test_plain_if_and_for_compute_the_distribution(program, args, want, numpy):
    got = np.asarray(compile_pal_fn(program, numpy=numpy)(*args))
    np.testing.assert_allclose(got, np.asarray(want, dtype=float), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("numpy", [True, False], ids=["numpy", "xla"])
def test_a_loop_over_rows_runs_once_per_row(numpy):
    got = np.asarray(compile_pal_fn(rows, numpy=numpy)(OBS[:2], 0.2))
    np.testing.assert_allclose(got, _hmm(OBS[:2], 0.2), rtol=1e-12, atol=1e-15)


# ---------------------------------------------------------------------------
# Names in the IR
# ---------------------------------------------------------------------------

def casino_like(rolls, switch, back):
    cheating: Bool = sample([0.5, 0.5])
    final: Bool
    if cheating:
        loaded: Bool = False
        for r in rolls:
            now: Bool = sample(loaded > [[1 - switch, switch], [back, 1 - back]])
            roll: Fin3 = sample(now > [[0.3, 0.3, 0.4], [0.1, 0.1, 0.8]])
            observe(roll, r)
            loaded = now
        final = loaded
    else:
        for r in rolls:
            roll: Fin3 = sample([0.3, 0.3, 0.4])
            observe(roll, r)
        final = False
    return cheating, final


def test_an_elif_chain_is_one_if():
    branch = next(s for s in parse_ir(elif_chain, lva=False, reorder=False) if isinstance(s, StmtIfThenElse))
    assert len(branch.conditions) == 2 and len(branch.blocks) == 3


def test_the_loop_state_keeps_its_name():
    stmts = parse_ir(casino_like, lva=False, reorder=False)
    branch = next(s for s in stmts if isinstance(s, StmtIfThenElse))
    assert branch.return_vars == ["final"]
    loop = next(s for s in branch.blocks[0] if isinstance(s, StmtMarkov))
    assert loop.vars == ["loaded"]
    assert loop.repeat is None and loop.xs == [("r", "rolls")]
    # The initial value is computed in the init block, as `init (loaded_0 <- ...; ret loaded_0)`.
    assert isinstance(loop.init_block[0], StmtSample) and loop.init_block[0].var == "loaded_0"
    assert loop.init_block[-1].vars == ["loaded_0"]
    # `loaded = now` binds no new variable: the body yields `now`.
    assert loop.statements[-1].vars == ["now"]


def test_an_initial_value_read_only_by_the_loop_moves_into_its_init_block():
    stmts = parse_ir(one_moved_one_kept, lva=False, reorder=False)
    loop = next(s for s in stmts if isinstance(s, StmtMarkov))
    # `a`'s initial value moves; `b`'s stays outside, since `c` names it too.
    assert [s.var for s in loop.init_block if isinstance(s, StmtSample)] == ["a_0"]
    assert any(isinstance(s, StmtSample) and s.var == "b_0" for s in stmts)


# ---------------------------------------------------------------------------
# Rejections
# ---------------------------------------------------------------------------

def input_hides_a_variable(obs):
    r: Bool = sample([0.5, 0.5])
    for r in obs:
        a: Bool = sample([0.5, 0.5])
        observe(a, r)
    return r


def variable_named_like_an_input(obs):
    x: Bool = False
    for r in obs:
        a: Bool = sample([0.5, 0.5])
        observe(a, r)
    r: Bool = sample([0.5, 0.5])
    return r


def variable_named_differently(obs):
    x: Bool = False
    for r in obs:
        a: Bool = sample([0.5, 0.5])
        observe(a, r)
    q: Bool = sample([0.5, 0.5])
    return q


@pytest.mark.parametrize("numpy", [True, False], ids=["numpy", "xla"])
def test_a_variable_may_share_its_name_with_an_earlier_loop_input(numpy):
    got = np.asarray(compile_pal_fn(variable_named_like_an_input, numpy=numpy)(OBS))
    want = np.asarray(compile_pal_fn(variable_named_differently, numpy=numpy)(OBS))
    np.testing.assert_allclose(got, want, rtol=1e-12)


def one_branch_only(p):
    c: Bool = sample([1 - p, p])
    if c:
        z: Bool = True
        w: Bool = True
    else:
        w: Bool = False
    return z


def declared_not_assigned(p):
    c: Bool = sample([1 - p, p])
    z: Bool
    if c:
        z = True
    return z


def loop_over_a_variable(p):
    x: Bool = sample([1 - p, p])
    for r in x:
        y: Bool = sample([0.5, 0.5])
    return x


def while_loop(p):
    x: Bool = sample([1 - p, p])
    while x:
        x = False
    return x


def break_loop(p):
    x: Bool = sample([1 - p, p])
    for _ in range(3):
        x = False
        break
    return x


def used_index(p):
    x: Fin4 = 0
    for i in range(3):
        x = i
    return x


def after_return(p):
    x: Bool = sample([1 - p, p])
    return x
    for _ in range(2):
        x = False


def alias_of_another_type(p):
    c: Bool = sample([1 - p, p])
    z: Fin3
    if c:
        z = c
    else:
        z = 2
    return z


def input_read_after_its_loop(obs):
    x: Bool = sample([0.5, 0.5])
    for r in obs:
        y: Bool = sample([0.5, 0.5])
        observe(y, r)
    observe(x, r)
    return x


def branch_local_read_after(p):
    c: Bool = sample([1 - p, p])
    w: Bool
    if c:
        z: Bool = True
        w = z
    else:
        w = False
    return z


def loop_local_read_after(p):
    x: Bool = False
    for _ in range(2):
        y: Bool = sample([1 - p, p])
        x = y
    return y


def type_not_a_name(p):
    x: Bool = sample([1 - p, p])
    z: Fin(3)
    if x:
        z = 1
    else:
        z = 2
    return z


def assigns_a_parameter(p):
    p: Bool = True
    if p:
        x: Bool = True
    return p


def copies_a_declared_variable(p):
    y: Bool
    x = y
    if x:
        z: Bool = True
    return x


def yields(p):
    x: Bool = sample([1 - p, p])
    for _ in range(2):
        yield x
    return x


def with_block(p):
    x: Bool = sample([1 - p, p])
    with x:
        y: Bool = x
    return x


def returns_inside_a_block(p):
    x: Bool = sample([1 - p, p])
    if x:
        return x
    return x


def for_else(p):
    x: Bool = sample([1 - p, p])
    for _ in range(2):
        x = sample([0.5, 0.5])
    else:
        x = False
    return x


def range_of_an_expression(p, n):
    x: Bool = sample([1 - p, p])
    for _ in range(n + 1):
        x = sample([0.5, 0.5])
    return x


def tuple_without_zip(obs):
    x: Bool = sample([0.5, 0.5])
    for r, s in obs:
        observe(x, r)
    return x


def repeated_inputs(obs):
    x: Bool = sample([0.5, 0.5])
    for r, r in zip(obs, obs):
        observe(x, r)
    return x


def untyped(p):
    x: Bool = sample([1 - p, p])
    if x:
        z = sample([0.5, 0.5])
    else:
        z = sample([0.4, 0.6])
    return z


@pytest.mark.parametrize(
    "func, error, message",
    [
        (input_hides_a_variable, SyntaxError, "would hide a variable"),
        (one_branch_only, SyntaxError, "'z' is assigned only inside the 'if'"),
        (declared_not_assigned, SyntaxError, "assigned in only one branch"),
        (loop_over_a_variable, SyntaxError, "must be a parameter"),
        (while_loop, SyntaxError, "PAL loops are bounded"),
        (break_loop, SyntaxError, "'break' and 'continue' are not supported"),
        (used_index, SyntaxError, "no index variable"),
        (untyped, SyntaxError, "needs a type"),
        (assigns_a_parameter, SyntaxError, "'p' is a parameter"),
        (copies_a_declared_variable, SyntaxError, "'y' is read before it is assigned"),
        (yields, SyntaxError, "'yield'"),
        (with_block, SyntaxError, "'with' is not a PAL statement"),
        (returns_inside_a_block, SyntaxError, "'return' must be the last statement"),
        (for_else, SyntaxError, "no 'else' block"),
        (range_of_an_expression, SyntaxError, "The count in 'range\\(n\\)'"),
        (tuple_without_zip, SyntaxError, "has the form"),
        (repeated_inputs, SyntaxError, "distinct names"),
        (type_not_a_name, SyntaxError, "must be the name of a domain"),
        (after_return, SyntaxError, "No statements allowed after return"),
        (alias_of_another_type, SyntaxError, "'z' is Fin3, but 'c' is Bool"),
        (input_read_after_its_loop, SyntaxError, "'r' is a loop input"),
        (branch_local_read_after, SyntaxError, "'z' is assigned only inside the 'if'"),
        (loop_local_read_after, SyntaxError, "'y' is assigned only inside the 'for'"),
    ],
    ids=lambda v: v.__name__ if callable(v) else None,
)
def test_rejections(func, error, message):
    with pytest.raises(error, match=message):
        parse_ir(func)
