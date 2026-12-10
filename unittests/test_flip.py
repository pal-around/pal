"""``x: T = flip(p)``: ``x`` is 1 with probability ``p`` and 0 with probability ``1 - p``."""

import numpy as np
import pytest
from _pal_test_utils import compile_pal_fn

from pal import Bool, Fin, flip, sample  # noqa: F401

Fin3 = Fin(3)


def coin(p):
    x: Bool = flip(p)
    return x


def coin_on_fin3(p):
    x: Fin3 = flip(p)
    return x


def chain_flip(switch, back):
    # The casino's die: switch to the loaded die with probability `switch`, stay on it
    # with probability 1 - back.
    loaded: Bool = flip(0.5)
    for _ in range(3):
        loaded = flip(1 - back if loaded else switch)
    return loaded


def chain_table(switch, back):
    loaded: Bool = sample([0.5, 0.5])
    for _ in range(3):
        loaded = sample(loaded > [[1 - switch, switch], [back, 1 - back]])
    return loaded


@pytest.mark.parametrize("numpy", [True, False], ids=["numpy", "xla"])
def test_flip_puts_p_on_one(numpy):
    np.testing.assert_allclose(np.asarray(compile_pal_fn(coin, numpy=numpy)(0.3)), [0.7, 0.3], rtol=1e-12)


@pytest.mark.parametrize("numpy", [True, False], ids=["numpy", "xla"])
def test_flip_on_a_larger_domain_puts_nothing_past_one(numpy):
    got = np.asarray(compile_pal_fn(coin_on_fin3, numpy=numpy)(0.3))
    np.testing.assert_allclose(got, [0.7, 0.3, 0.0], rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("numpy", [True, False], ids=["numpy", "xla"])
def test_a_conditional_flip_matches_the_table(numpy):
    got = np.asarray(compile_pal_fn(chain_flip, numpy=numpy)(0.05, 0.1))
    want = np.asarray(compile_pal_fn(chain_table, numpy=numpy)(0.05, 0.1))
    np.testing.assert_allclose(got, want, rtol=1e-12)
