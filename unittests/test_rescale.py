"""Scale tracking.

The compiled program maintains

    true likelihood  ==  likelihood_tensor * exp(log_scale)

and returns the pair, so it can divide the tensor down into a representable range
without changing what the result denotes. Option ``rescale``: ``"auto"`` (the
default) rescales a loop whose body may lose mass, ``True`` every loop, ``False``
none.

Every equivalence test compares against the unscaled compilation of the *same*
program, so the oracle is PAL itself with rescaling off.
"""

import contextlib
import io

import numpy as np
import pytest
from _pal_test_utils import compile_pal_raw

from pal import Bool, Fin, condition, observe, sample
from pal.query import log_evidence

Fin3 = Fin(3)
Fin4 = Fin(4)


def _both(prog, rescale=True, **kw):
    """(unscaled tensor, rescaled tensor, log_scale) for the same program."""
    plain, plain_scale = compile_pal_raw(prog, rescale=False, **kw)()
    assert float(plain_scale) == 0.0
    scaled, log_scale = compile_pal_raw(prog, rescale=rescale, **kw)()
    return np.asarray(plain, dtype=np.float64), np.asarray(scaled, dtype=np.float64), float(log_scale)


def _source(prog, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        compile_pal_raw(prog, print_compiled=True, **kw)
    return buf.getvalue()


def _assert_equivalent(prog, rescale=True, **kw):
    plain, scaled, log_scale = _both(prog, rescale=rescale, **kw)
    # Same posterior.
    np.testing.assert_allclose(scaled / scaled.sum(), plain / plain.sum(), rtol=1e-9, atol=1e-12)
    # Same evidence probability, recovered through the tracked scale.
    assert pytest.approx(float(scaled.sum()) * np.exp(log_scale), rel=1e-9) == float(plain.sum())
    return plain, scaled, log_scale


# ---------------------------------------------------------------------------
# Programs covering each construct that has to carry or rebase the scale.
# ---------------------------------------------------------------------------

def straight_line():
    x: Fin3 = sample([0.5, 0.3, 0.2])
    y: Fin3 = sample([0.1, 0.4, 0.5])
    condition(x >= y)
    return x, y


def with_observe():
    x: Fin3 = sample([0.5, 0.3, 0.2])
    y: Fin3 = sample([0.1, 0.4, 0.5])
    observe(x, 1)
    return y


def markov_chain():
    h: Bool = sample([0.5, 0.5])
    for _ in range(6):
        e: Bool = sample((0.8 if _ == 1 else 0.2) if h == 1 else (0.3 if _ == 1 else 0.7))
        condition(e == 1)
        hn: Bool = h
        h = hn
    return h


def markov_random_bound():
    n: Fin3 = sample([0.2, 0.3, 0.5])
    h: Bool = sample([0.5, 0.5])
    for _ in range(n):
        e: Bool = sample((0.8 if _ == 1 else 0.2) if h == 1 else (0.3 if _ == 1 else 0.7))
        condition(e == 1)
        hn: Bool = h
        h = hn
    return h


def if_branches():
    c: Bool = sample([0.5, 0.5])
    out: Bool
    if c == 0:
        x: Bool = sample([0.9, 0.1])
        condition(x == 1)
        a: Bool = 1
        out = a
    else:
        y: Bool = sample([0.5, 0.5])
        condition(y == 1)
        b: Bool = 1
        out = b
    return c


# The case that forces a real rebase: only one branch rescales, because only one
# contains a loop, so the branches reach the merge at different scales.
def markov_inside_branch():
    c: Bool = sample([0.5, 0.5])
    out: Bool
    if c == 0:
        h: Bool = sample([0.5, 0.5])
        for _ in range(4):
            e: Bool = sample((0.7 if _ == 1 else 0.3) if h == 1 else (0.2 if _ == 1 else 0.8))
            condition(e == 1)
            hn: Bool = h
            h = hn
        a: Bool = h
        out = a
    else:
        b: Bool = sample([0.4, 0.6])
        out = b
    return c, out


def branch_inside_markov():
    k: Bool = sample([0.5, 0.5])
    for _ in range(4):
        f: Bool = sample([0.6, 0.4])
        nk: Bool
        if f:
            t1: Bool = k
            nk = t1
        else:
            t2: Bool = sample([0.5, 0.5])
            nk = t2
        condition(nk == 1)
        k = nk
    return k


def rv_bound_correlated_with_evidence():
    # A random loop count that also determines the initial state, with evidence in
    # every iteration: the accumulator must be rescaled together with the carry.
    n: Fin3 = sample([0.2, 0.3, 0.5])
    h: Bool = n == 1
    for _ in range(n):
        e: Bool = sample((0.8 if _ == 1 else 0.2) if h == 1 else (0.3 if _ == 1 else 0.7))
        condition(e == 1)
        hn: Bool = 1 - h
        h = hn
    return h


# A loop inside a randomly bounded loop's body rescales the carry on its own, so the
# accumulator of the outer loop's slices ends each iteration at another scale.
def rv_bound_with_inner_rescaling_loop():
    n: Fin3 = sample([0.2, 0.3, 0.5])
    h: Bool = sample([0.5, 0.5])
    for _ in range(n):
        g: Bool = h
        for _ in range(3):
            e: Bool = sample((0.8 if _ == 1 else 0.2) if g == 1 else (0.3 if _ == 1 else 0.7))
            condition(e == 1)
            gn: Bool = 1 - g
            g = gn
        hn: Bool = g
        h = hn
    return n, h


# Under "auto", the scale is live only in loops that rescale: an if inside a loop that
# cannot lose mass must not touch it, while a later loop that conditions rescales.
def branch_in_quiet_loop_then_conditioning_loop():
    k: Bool = sample([0.5, 0.5])
    for _ in range(4):
        f: Bool = sample([0.6, 0.4])
        if f:
            t1: Bool = k
            k = t1
        else:
            t2: Bool = sample([0.5, 0.5])
            k = t2
    h: Bool = k
    for _ in range(5):
        e: Bool = sample((0.8 if _ == 1 else 0.2) if h == 1 else (0.3 if _ == 1 else 0.7))
        condition(e == 1)
        hn: Bool = h
        h = hn
    return h


# Three branches, one of which rescales: the merge takes the maximum of three scales.
def three_branches_one_rescales():
    c: Fin3 = sample([0.2, 0.3, 0.5])
    out: Bool
    if c == 0:
        h: Bool = sample([0.5, 0.5])
        for _ in range(4):
            e: Bool = sample((0.7 if _ == 1 else 0.3) if h == 1 else (0.2 if _ == 1 else 0.8))
            condition(e == 1)
            hn: Bool = h
            h = hn
        a: Bool = h
        out = a
    elif c == 1:
        b: Bool = sample([0.4, 0.6])
        out = b
    else:
        d: Bool = sample([0.9, 0.1])
        out = d
    return c, out


# A loop that loses mass without a condition: a weight row that sums to zero.
def zero_row_in_loop():
    h: Bool = sample([0.5, 0.5])
    for _ in range(4):
        e: Bool = sample((0.0 if _ == 1 else 0.0) if h == 0 else (0.5 if _ == 1 else 0.5))
        hn: Bool = e
        h = hn
    return h


# Loops that cannot lose mass: every sample normalizes and nothing conditions.
def quiet_chain():
    h: Bool = sample([0.1, 0.9])
    for _ in range(6):
        hn: Bool = sample((0.3 if _ == 1 else 0.7) if h == 1 else (0.4 if _ == 1 else 0.6))
        h = hn
    return h


PROGRAMS = [
    rv_bound_correlated_with_evidence,
    straight_line,
    with_observe,
    markov_chain,
    markov_random_bound,
    if_branches,
    markov_inside_branch,
    branch_inside_markov,
    rv_bound_with_inner_rescaling_loop,
    branch_in_quiet_loop_then_conditioning_loop,
    three_branches_one_rescales,
    zero_row_in_loop,
    quiet_chain,
]


@pytest.mark.parametrize("prog", PROGRAMS, ids=lambda p: p.__name__)
@pytest.mark.parametrize("lva", [True, False])
@pytest.mark.parametrize("reorder", [True, False])
@pytest.mark.parametrize("rescale", ["auto", True])
def test_rescale_equivalent_under_all_passes(prog, lva, reorder, rescale):
    """Rescaling must compose with eager marginalization and reordering.

    ``markov_inside_branch`` pins scope-exit marginalization (``lva=False``): the
    loop state must be marginalized at the end of the loop body and the branch's
    locals at the end of the branch, or the branch ends holding a variable its
    sibling does not have and the merge is rejected.
    """
    _assert_equivalent(prog, rescale=rescale, lva=lva, reorder=reorder)


def test_rescale_off_emits_no_rescaling():
    """rescale=False emits no rescale step and no rebase; the scale is only
    initialized and returned."""
    for prog in PROGRAMS:
        src = _source(prog, rescale=False)
        assert "__rescale_m" not in src, prog.__name__
        assert "merge_max" not in src, prog.__name__
        assert src.count("__log_scale") == 2, prog.__name__


@pytest.mark.parametrize(
    "prog, rescales",
    [
        (markov_chain, True),  # a condition in the body
        (branch_inside_markov, True),  # a condition after a branch in the body
        (zero_row_in_loop, True),  # a weight row that sums to zero
        (quiet_chain, False),  # every sample normalizes, nothing conditions
        (straight_line, False),  # no loop at all
    ],
    ids=lambda x: getattr(x, "__name__", str(x)),
)
def test_auto_rescales_exactly_the_loops_that_may_lose_mass(prog, rescales):
    assert ("__rescale_m" in _source(prog)) == rescales


def test_auto_leaves_the_scale_out_of_a_loop_that_does_not_rescale():
    """The quiet loop's scan carries no scale and its branch merge does not touch it;
    the conditioning loop after it rescales."""
    src = _source(branch_in_quiet_loop_then_conditioning_loop)
    assert src.count("__rescale_m = ") == 2  # the max and the guard, once
    assert "initial___log_scale" not in src


def test_rescale_emits_tracking_and_rebase_only_where_needed():
    """The branch rebase costs a multiply per branch, so it must appear only when
    a branch actually rescaled."""
    for rescale in ("auto", True):
        # A loop rescales once per iteration.
        assert "__rescale_m" in _source(markov_chain, rescale=rescale)
        # Branches with no loop inside end at the entry scale -> plain sum, no rebase.
        assert "merge_max" not in _source(if_branches, rescale=rescale)
        assert "initial___log_scale" not in _source(if_branches, rescale=rescale)
        # A loop inside one branch forces the rebase.
        assert "merge_max" in _source(markov_inside_branch, rescale=rescale)


def test_every_result_denotes_its_mass():
    """With or without rescaling, the pair recovers the exact log evidence."""
    for prog in PROGRAMS:
        plain = compile_pal_raw(prog, rescale=False)()
        for rescale in ("auto", True):
            scaled = compile_pal_raw(prog, rescale=rescale)()
            assert float(log_evidence(scaled)) == pytest.approx(float(log_evidence(plain)), rel=1e-9), prog.__name__


def test_rescale_prevents_underflow_where_unscaled_dies():
    """The point of the feature: a chain long enough to underflow in float64
    still yields a usable posterior, and the true log evidence is recovered,
    with no option set."""

    def long_chain():
        h: Bool = sample([0.5, 0.5])
        for _ in range(400):
            e: Bool = sample((0.001 if _ == 1 else 0.999) if h == 1 else (0.0005 if _ == 1 else 0.9995))
            condition(e == 1)
            hn: Bool = h
            h = hn
        return h

    plain, _ = compile_pal_raw(long_chain, rescale=False)()
    scaled, log_scale = compile_pal_raw(long_chain)()
    plain = np.asarray(plain, dtype=np.float64)
    scaled, log_scale = np.asarray(scaled, dtype=np.float64), float(log_scale)

    # Unscaled underflows to nothing; rescaled stays finite and normalizable.
    assert plain.sum() == 0.0
    assert scaled.sum() > 0.0
    assert np.isfinite(scaled).all()

    # Exact posterior: P(h=1) / P(h=0) = (0.001/0.0005)^400 = 2^400, so h=1 has
    # essentially all the mass.
    post = scaled / scaled.sum()
    np.testing.assert_allclose(post, [0.0, 1.0], atol=1e-12)

    # log evidence = log(0.5 * 0.0005^400 + 0.5 * 0.001^400)
    expected = np.log(0.5) + 400 * np.log(0.001) + np.log1p(0.5**400)
    assert pytest.approx(float(np.log(scaled.sum()) + log_scale), rel=1e-9) == expected


def test_rescale_survives_zero_mass():
    """Contradictory evidence gives an all-zero tensor; the max is 0 and the
    rescale must not divide by it (that would be NaN)."""

    def contradiction():
        h: Bool = sample([0.5, 0.5])
        for _ in range(3):
            condition(h == 1)
            condition(h == 0)
            hn: Bool = h
            h = hn
        return h

    scaled, log_scale = compile_pal_raw(contradiction)()
    scaled = np.asarray(scaled, dtype=np.float64)
    assert np.isfinite(scaled).all()
    assert scaled.sum() == 0.0
    assert np.isfinite(float(log_scale))
