"""Queries over the result of a PAL program.

A compiled PAL program returns the unnormalized mass of the values of its returned
variables, restricted to the outcomes its conditions keep, as the pair
``(array, log_scale)``: the mass is ``array * exp(log_scale)``. The array has one axis per
returned variable, in the order of the ``return``, each indexed by the position of a value
in the variable's domain. A loop that may lose mass divides the array down to keep it
representable and adds the log of the divisor to ``log_scale``, which is 0 when no loop
does.

Each function here takes such a result, or a bare array of masses, and computes a query from
it. The normalized queries do not depend on the scale; the evidence does. The functions work
on NumPy and JAX arrays, and under JAX they are differentiable, so a query can be the loss
of a gradient-based fit.

    from pal.query import posterior
    p_cheating = posterior(casino(rolls))[1]
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np

__all__ = [
    "evidence",
    "expectation",
    "kl_divergence",
    "log_evidence",
    "log_posterior",
    "marginal",
    "mode",
    "posterior",
]


def _jax():
    """The jax module if the program has imported it, so NumPy-only use never loads it."""
    return sys.modules.get("jax")


def _xp(x: Any):
    jax = _jax()
    if jax is not None and isinstance(x, jax.Array):
        import jax.numpy as jnp

        return jnp
    return np


def _concrete(x: Any) -> bool:
    jax = _jax()
    return jax is None or not isinstance(x, jax.core.Tracer)


def _split(result: Any) -> tuple[Any, Any]:
    """The array and the log scale of a result; a bare array has scale 0."""
    if isinstance(result, tuple):
        tensor, log_scale = result
        return tensor, log_scale
    return result, 0.0


def _log(xp, x):
    if xp is np:
        with np.errstate(divide="ignore"):
            return np.log(x)
    return xp.log(x)


def _normalizable(result: Any):
    """The mass array of a result, its backend, and its total, which must be positive."""
    tensor, _ = _split(result)
    xp = _xp(tensor)
    tensor = xp.asarray(tensor)
    total = xp.sum(tensor)
    if _concrete(total) and not total > 0:
        raise ValueError("The evidence is zero: every outcome is conditioned away, so there is no posterior")
    return tensor, xp, total


def _logsumexp(xp, x):
    if xp is not np:
        import jax.scipy.special

        return jax.scipy.special.logsumexp(x)
    m = np.max(x)
    if not np.isfinite(m):
        return m
    return m + np.log(np.sum(np.exp(x - m)))


def log_evidence(result: Any):
    """The log of the total mass: the log probability of the conditions."""
    tensor, log_scale = _split(result)
    xp = _xp(tensor)
    return _log(xp, xp.sum(xp.asarray(tensor))) + log_scale


def evidence(result: Any):
    """The total mass: the probability of the conditions. It can underflow where the log
    does not (see :func:`log_evidence`)."""
    xp = _xp(_split(result)[0])
    return xp.exp(log_evidence(result))


def posterior(result: Any):
    """The joint distribution of the returned variables given the conditions."""
    tensor, xp, total = _normalizable(result)
    return tensor / total


def log_posterior(result: Any):
    """The log of :func:`posterior`, computed from the log masses, so that it is accurate
    where the probabilities are too small to represent."""
    tensor, xp, _ = _normalizable(result)
    # The log of a zero mass is -inf, but taken as log(1) and replaced: the derivative of
    # log at 0 is infinite, and would make the gradient NaN even where the value is masked.
    positive = tensor > 0
    log_mass = xp.where(positive, _log(xp, xp.where(positive, tensor, 1.0)), -np.inf)
    return log_mass - _logsumexp(xp, log_mass)


def marginal(result: Any, keep: int | tuple[int, ...]):
    """The posterior of the returned variables at the axes ``keep``, in that order."""
    p = posterior(result)
    xp = _xp(p)
    keep = (keep,) if isinstance(keep, int) else tuple(keep)
    keep = tuple(k % p.ndim for k in keep)
    out = xp.sum(p, axis=tuple(i for i in range(p.ndim) if i not in keep))
    ordered = sorted(keep)
    if list(keep) != ordered:
        out = xp.transpose(out, [ordered.index(k) for k in keep])
    return out


def expectation(result: Any, values: Any):
    """The posterior expectation of ``values``, an array of one value per outcome (or one
    that broadcasts to the result's shape)."""
    p = posterior(result)
    return _xp(p).sum(p * values)


def kl_divergence(target: Any, result: Any):
    """KL(target ‖ posterior), for a target distribution over the same outcomes; outcomes
    the target gives no probability contribute nothing."""
    log_p = log_posterior(result)
    xp = _xp(log_p)
    target = xp.asarray(target)
    return xp.sum(xp.where(target > 0, target * (_log(xp, target) - log_p), 0.0))


def mode(result: Any):
    """The most probable outcome given the conditions, as a tuple of domain positions."""
    tensor, xp, _ = _normalizable(result)
    index = xp.unravel_index(xp.argmax(tensor), tensor.shape)
    return tuple(int(i) for i in index) if _concrete(index[0]) else tuple(index)
