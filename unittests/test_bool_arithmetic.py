"""Booleans are the integers 0 and 1, as in Python, and ``Bool`` is ``Fin(2)``.

Arithmetic on Boolean values follows integer arithmetic in the generated program (where
the value tensors are integer arrays, not NumPy booleans, on which + would be a logical
or) and in the compile-time evaluator that builds weight tables, so a program means the
same with and without table lowering."""

import numpy as np
import pytest
from _pal_test_utils import compile_pal_fn

from pal import Bool, Fin, condition, sample  # noqa: F401

Fin2 = Fin(2)
Fin3 = Fin(3)
BACKENDS = pytest.mark.parametrize("numpy", [True, False], ids=["numpy", "xla"])


def _run(prog, numpy=True, **kw):
    out = np.asarray(compile_pal_fn(prog, numpy=numpy, jit=not numpy, **kw)())
    return out / out.sum()


def parity_bool():
    a: Bool = sample([0.7, 0.3])
    b: Bool = sample([0.7, 0.3])
    c: Bool = sample([0.7, 0.3])
    y: Bool = (a + b + c) % 2
    return y


def parity_fin2():
    a: Fin2 = sample([0.7, 0.3])
    b: Fin2 = sample([0.7, 0.3])
    c: Fin2 = sample([0.7, 0.3])
    y: Fin2 = (a + b + c) % 2
    return y


def count_bool():
    a: Bool = sample([0.5, 0.5])
    b: Bool = sample([0.5, 0.5])
    n: Fin3 = a + b
    return n


def weight_reads_a_sum():
    # The weight of y reads a + b: a table when lowered, an expression when not.
    a: Bool = sample([0.5, 0.5])
    b: Bool = sample([0.5, 0.5])
    y: Bool = sample(0.9 if (a + b == 2) == (y == 1) else 0.1)
    return y


def negate_and_invert():
    a: Bool = sample([0.25, 0.75])
    m: Fin3 = -a + 1  # 1 - a
    k: Fin3 = ~a + 2  # ~0 = -1, ~1 = -2, so 1 - a again
    condition(m == k)
    return m


@BACKENDS
def test_sum_of_booleans_is_the_integer_sum(numpy):
    np.testing.assert_allclose(_run(count_bool, numpy), [0.25, 0.5, 0.25], rtol=1e-12)


@BACKENDS
def test_parity_of_booleans_is_parity(numpy):
    exact = (1 - (1 - 2 * 0.3) ** 3) / 2
    np.testing.assert_allclose(_run(parity_bool, numpy), [1 - exact, exact], rtol=1e-12)
    np.testing.assert_allclose(_run(parity_bool, numpy), _run(parity_fin2, numpy), rtol=1e-12)


@BACKENDS
def test_a_weight_table_means_what_the_expression_means(numpy):
    lowered = _run(weight_reads_a_sum, numpy)
    plain = _run(weight_reads_a_sum, numpy, table_lowering=False)
    # P(a + b == 2) = 1/4: y = 1 with probability 1/4 * 0.9 + 3/4 * 0.1.
    np.testing.assert_allclose(lowered, plain, rtol=1e-12)
    np.testing.assert_allclose(lowered, [1 - 0.3, 0.3], rtol=1e-12)


@BACKENDS
def test_negation_and_inversion_are_integer(numpy):
    np.testing.assert_allclose(_run(negate_and_invert, numpy), [0.75, 0.25, 0.0], rtol=1e-12, atol=1e-15)
