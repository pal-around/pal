"""natlist's loss is the exact KL divergence, as Dice computes it, over the length
distribution the generator defines."""

import importlib.util
import math

import pytest

from bench import POPL_ROOT


@pytest.fixture(scope="module")
def natlist():
    spec = importlib.util.spec_from_file_location("natlist", POPL_ROOT / "natlist" / "natlist.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # defines the model; nothing is compiled or run
    return module


def test_initial_loss_is_the_exact_kl(natlist):
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    # With every stop probability 0.5, length k has probability 0.5^(k+1), and 100 has 0.5^100.
    lengths = jnp.array([0.5 ** (k + 1) for k in range(100)] + [0.5 ** 100])
    target = jnp.full(101, 1 / 101)
    exact = sum((1 / 101) * math.log((1 / 101) / float(p)) for p in lengths)
    assert float(natlist.kl_divergence_loss(lengths, target)) == pytest.approx(exact, rel=1e-12)
    assert exact == pytest.approx(30.72852284834407, rel=1e-12)  # Dice's initial loss


def test_the_length_distribution_is_geometric_at_the_start(natlist):
    """Every stop probability is 0.5, so P(len = k) = 2^-(k+1), and 2^-n for k = n."""
    import jax.numpy as jnp

    n = 8
    call = natlist.compile_model(n, 100, "float64")
    probs = natlist.query.posterior(call(jnp.full(n, 0.5)))
    expected = [0.5 ** (k + 1) for k in range(n)] + [0.5 ** n]
    assert [float(p) for p in probs] == pytest.approx(expected, rel=1e-12)


def test_loss_ignores_the_probabilities_scale(natlist):
    import jax.numpy as jnp

    p = jnp.array([0.2, 0.3, 0.5])
    t = jnp.array([1 / 3, 1 / 3, 1 / 3])
    assert float(natlist.kl_divergence_loss(p * (1 + 1e-9), t)) == pytest.approx(
        float(natlist.kl_divergence_loss(p, t)), rel=1e-12)
    assert float(natlist.kl_divergence_loss(t, t)) == pytest.approx(0.0, abs=1e-15)
