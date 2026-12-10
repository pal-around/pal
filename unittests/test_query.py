"""Queries over a program's result (pal/query.py), on both backends."""

import math

import numpy as np
import pytest
from _pal_test_utils import compile_pal_fn, compile_pal_raw

from pal import Bool, Fin, condition, flip, sample  # noqa: F401
from pal.query import evidence, expectation, kl_divergence, log_evidence, log_posterior, marginal, mode, posterior

Fin3 = Fin(3)
BACKENDS = pytest.mark.parametrize("numpy", [True, False], ids=["numpy", "xla"])


def two(p):
    x: Bool = flip(p)
    y: Fin3 = sample(x > [[0.2, 0.3, 0.5], [0.6, 0.3, 0.1]])
    condition(y != 2)
    return x, y


# The mass of `two` at p = 0.3, by hand: rows x = 0, 1; columns y = 0, 1, 2.
MASS = np.array([[0.7 * 0.2, 0.7 * 0.3, 0.0], [0.3 * 0.6, 0.3 * 0.3, 0.0]])


def long_chain(p):
    x: Bool = flip(p)
    for _ in range(40):
        y: Bool = flip(0.3)
        condition(y)
    return x


def contradiction(p):
    x: Bool = flip(p)
    condition(x and not x)
    return x


@BACKENDS
def test_posterior_and_evidence(numpy):
    r = compile_pal_fn(two, numpy=numpy)(0.3)
    np.testing.assert_allclose(np.asarray(posterior(r)), MASS / MASS.sum(), rtol=1e-12)
    with np.errstate(divide="ignore"):
        want = np.log(MASS / MASS.sum())
    np.testing.assert_allclose(np.asarray(log_posterior(r)), want, rtol=1e-12)
    assert float(log_evidence(r)) == pytest.approx(math.log(MASS.sum()), rel=1e-12)
    assert float(evidence(r)) == pytest.approx(MASS.sum(), rel=1e-12)


@BACKENDS
def test_marginal_expectation_and_mode(numpy):
    r = compile_pal_fn(two, numpy=numpy)(0.3)
    p = MASS / MASS.sum()
    np.testing.assert_allclose(np.asarray(marginal(r, 0)), p.sum(axis=1), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(marginal(r, (1, 0))), p.T, rtol=1e-12)
    y_values = np.array([0.0, 1.0, 2.0])
    assert float(expectation(r, y_values)) == pytest.approx(float((p * y_values).sum()), rel=1e-12)
    assert mode(r) == (0, 1)


@BACKENDS
def test_kl_divergence(numpy):
    r = compile_pal_fn(two, numpy=numpy)(0.3)
    p = MASS / MASS.sum()
    target = np.array([[0.5, 0.5, 0.0], [0.0, 0.0, 0.0]])  # zeros contribute nothing
    want = 0.5 * math.log(0.5 / p[0, 0]) + 0.5 * math.log(0.5 / p[0, 1])
    assert float(kl_divergence(target, r)) == pytest.approx(want, rel=1e-12)
    assert float(kl_divergence(p, r)) == pytest.approx(0.0, abs=1e-12)


@BACKENDS
def test_a_rescaled_result_gives_the_same_answers(numpy):
    plain = compile_pal_raw(long_chain, numpy=numpy, rescale=False)(0.3)
    assert float(plain[1]) == 0.0  # no loop rescaled
    tensor, log_scale = compile_pal_raw(long_chain, numpy=numpy)(0.3)
    assert float(log_scale) != 0.0  # the loop conditions, so it rescales by default
    assert float(log_evidence((tensor, log_scale))) == pytest.approx(float(log_evidence(plain)), rel=1e-12)
    assert float(log_evidence(plain)) == pytest.approx(40 * math.log(0.3), rel=1e-12)
    np.testing.assert_allclose(np.asarray(posterior((tensor, log_scale))), np.asarray(posterior(plain)), rtol=1e-12)


@BACKENDS
def test_zero_evidence(numpy):
    r = compile_pal_fn(contradiction, numpy=numpy)(0.3)
    assert float(log_evidence(r)) == -math.inf
    for query in (posterior, log_posterior, mode):
        with pytest.raises(ValueError, match="evidence is zero"):
            query(r)


def test_queries_are_differentiable():
    import jax

    jax.config.update("jax_enable_x64", True)
    model = compile_pal_fn(two, numpy=False)
    target = np.array([[0.25, 0.25, 0.0], [0.25, 0.25, 0.0]])

    def p_x1(p):
        return marginal(model(p), 0)[1]

    def loss(p):
        return kl_divergence(target, model(p))

    for f in (p_x1, loss):
        eps = 1e-6
        numeric = (float(f(0.3 + eps)) - float(f(0.3 - eps))) / (2 * eps)
        assert float(jax.grad(f)(0.3)) == pytest.approx(numeric, rel=1e-6)
