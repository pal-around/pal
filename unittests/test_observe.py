"""Tests for the ``observe`` statement.

``observe(x, v)`` is surface sugar for ``condition(x == v)`` (a list of values is
the disjunction over them), so it only masks: the likelihood tensor is left
**unnormalized**, its total mass is the evidence probability, and ``x``'s axis is
marginalized by kill insertion when ``x`` dies.
"""

import numpy as np
import pytest
from _pal_test_utils import compile_pal_fn

from pal import Bool, Fin, condition, observe, sample

Fin3 = Fin(3)


def test_observe_literal_marginalizes_the_observed_variable():
    """The surviving joint is scaled by P(x == 1) = 0.3, not renormalized."""

    def f():
        x: Fin3 = sample([0.5, 0.3, 0.2])
        y: Fin3 = sample([0.1, 0.4, 0.5])
        observe(x, 1)
        return y

    r = compile_pal_fn(f)()
    np.testing.assert_allclose(r, 0.3 * np.array([0.1, 0.4, 0.5]))


def test_observe_list_keeps_subset_mass():
    """Observing ``x in [0, 1]`` leaves total mass P(x in [0, 1]) = 0.8."""

    def f():
        x: Fin3 = sample([0.5, 0.3, 0.2])
        y: Bool = sample(0.9 if x == 0 else 0.1)
        observe(x, [0, 1])
        return y

    r = compile_pal_fn(f)()
    assert pytest.approx(r.sum(), abs=1e-6) == 0.8


def test_observe_variable_equality():
    """``observe(x, y)`` conditions on ``x == y``; the diagonal has mass 0.5."""

    def f():
        x: Bool = sample([0.5, 0.5])
        y: Bool = sample([0.5, 0.5])
        observe(x, y)
        return y

    r = compile_pal_fn(f)()
    np.testing.assert_allclose(r, [0.25, 0.25])


def test_observe_constrains_disjunction():
    """Classic ``x or y`` constraint: rules out (0, 0), leaving three outcomes
    of weight 0.25 each -- uniform once normalized, mass 0.75 before."""

    def f():
        x: Bool = sample([0.5, 0.5])
        y: Bool = sample([0.5, 0.5])
        disj: Bool = x or y
        observe(disj, True)
        return x, y

    r = compile_pal_fn(f)()
    expected = np.array([[0.0, 0.25], [0.25, 0.25]])
    np.testing.assert_allclose(r, expected)
    np.testing.assert_allclose(r / r.sum(), np.array([[0.0, 1 / 3], [1 / 3, 1 / 3]]))


def test_observe_preserves_evidence_probability():
    """The total mass after ``observe`` is P(evidence), matching ``condition``.

    The two constructs therefore give ``--print-final-likelihood`` the same meaning.
    """

    def with_observe():
        a: Bool = sample([0.5, 0.5])
        b: Bool = sample([0.5, 0.5])
        s: Bool = a and b
        observe(s, 1)
        return a

    def with_condition():
        a: Bool = sample([0.5, 0.5])
        b: Bool = sample([0.5, 0.5])
        s: Bool = a and b
        condition(s == 1)
        return a

    r_obs = compile_pal_fn(with_observe)()
    r_cond = compile_pal_fn(with_condition)()

    # P(s = 1) = P(a = 1, b = 1) = 0.25
    assert pytest.approx(float(np.sum(r_obs)), abs=1e-9) == 0.25
    np.testing.assert_allclose(r_obs, r_cond)


def test_observe_in_branches_keeps_relative_branch_weights():
    """``observe`` inside an ``if`` keeps each branch's mass.

    The branches are summed at the merge, so their relative masses (0.05 and 0.25)
    determine the posterior over ``c``: [1/6, 5/6].
    """

    def f():
        c: Bool = sample([0.5, 0.5])
        out: Bool
        if c == 0:
            x: Bool = sample([0.9, 0.1])
            observe(x, 1)
            out = 1
        else:
            y: Bool = sample([0.5, 0.5])
            observe(y, 1)
            out = 1
        return c

    r = compile_pal_fn(f)()
    # branch c=0 mass = 0.5 * 0.1 = 0.05; branch c=1 mass = 0.5 * 0.5 = 0.25
    np.testing.assert_allclose(r, [0.05, 0.25])
    np.testing.assert_allclose(r / r.sum(), [1 / 6, 5 / 6])


def test_observe_in_a_loop_matches_condition():
    """Inside a loop, ``observe`` and ``condition`` agree exactly, including mass."""

    def with_observe():
        h: Bool = sample([0.5, 0.5])
        for _ in range(3):
            e: Bool = sample((0.8 if _ == 1 else 0.2) if h == 1 else (0.3 if _ == 1 else 0.7))
            observe(e, 1)
            hn: Bool = h
            h = hn
        return h

    def with_condition():
        h: Bool = sample([0.5, 0.5])
        for _ in range(3):
            e: Bool = sample((0.8 if _ == 1 else 0.2) if h == 1 else (0.3 if _ == 1 else 0.7))
            condition(e == 1)
            hn: Bool = h
            h = hn
        return h

    r_obs = compile_pal_fn(with_observe)()
    r_cond = compile_pal_fn(with_condition)()
    np.testing.assert_allclose(r_obs, r_cond)
    # P(h=0) * 0.3^3 and P(h=1) * 0.8^3
    np.testing.assert_allclose(r_obs, [0.5 * 0.3**3, 0.5 * 0.8**3])


@pytest.mark.parametrize("lva", [True, False])
@pytest.mark.parametrize("reorder", [True, False])
def test_branch_dropping_outer_variable_keeps_siblings_correct(lva, reorder):
    """A branch that drops an outside variable must not corrupt its siblings:
    ``x`` is observed in both branches and dead after, so eager marginalization kills
    it inside each; the second branch must not see the axes as the first left them."""

    def f():
        x: Fin3 = sample([0.5, 0.3, 0.2])
        y: Bool = sample([0.4, 0.6])
        z: Bool
        if y == 0:
            observe(x, 1)
            z = 1
        else:
            observe(x, 2)
            z = 0
        return z

    r = compile_pal_fn(f, lva=lva, reorder=reorder)()
    # z=1 via branch y=0: P(y=0)*P(x=1) = 0.4*0.3; z=0 via branch y=1: 0.6*0.2
    np.testing.assert_allclose(r, [0.6 * 0.2, 0.4 * 0.3], atol=1e-12)


@pytest.mark.parametrize("numpy", [True, False], ids=["numpy", "xla"])
def test_condition_keeps_the_outcomes_where_its_expression_is_true(numpy):
    # condition(y) with y : Fin3 tests y for truth (y != 0); it is not a weight.
    def truth(p):
        y: Fin3 = sample([0.2, 0.3, 0.5])
        condition(y)
        return y

    def comparison(p):
        y: Fin3 = sample([0.2, 0.3, 0.5])
        condition(y != 0)
        return y

    got = np.asarray(compile_pal_fn(truth, numpy=numpy)(0.0))
    np.testing.assert_allclose(got, np.asarray(compile_pal_fn(comparison, numpy=numpy)(0.0)), rtol=1e-12)
    np.testing.assert_allclose(got, [0, 0.3, 0.5], rtol=1e-12)


@pytest.mark.parametrize("numpy", [True, False], ids=["numpy", "xla"])
def test_and_or_are_logical_on_integers(numpy):
    # 2 and 1 is true (2 & 1 would be 0); 2 or 0 is true. Through condition and if.
    def f(p):
        y: Fin3 = sample([0.2, 0.3, 0.5])
        z: Fin3 = sample([0.5, 0.25, 0.25])
        condition(y and z)
        b: Bool
        if y or z:
            b = True
        else:
            b = False
        return y, z, b

    got = np.asarray(compile_pal_fn(f, numpy=numpy)(0.0))
    want = np.zeros((3, 3, 2))
    for y, py in enumerate([0.2, 0.3, 0.5]):
        for z, pz in enumerate([0.5, 0.25, 0.25]):
            if y and z:
                want[y, z, 1] = py * pz
    np.testing.assert_allclose(got, want, rtol=1e-12)
