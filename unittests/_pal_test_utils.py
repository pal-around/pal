"""Shared helpers for PAL unit tests.

Compiles PAL functions with the NumPy backend (no JIT, no printing) so that
tests can assert on returned arrays directly.
"""

from pal import _pal_impl

DEFAULT_KWARGS = dict(
    print_final_likelihood=False,
    numpy=True,
    jit=False,
)


def compile_pal_raw(func, **overrides):
    """The compiled program, which returns the pair ``(tensor, log_scale)``."""
    kwargs = {**DEFAULT_KWARGS, **overrides}
    return _pal_impl(func, **kwargs)


def compile_pal_fn(func, **overrides):
    """The compiled program, returning the mass it denotes, ``tensor * exp(log_scale)``:
    what most tests assert on. The tests' programs keep the mass representable."""
    compiled = compile_pal_raw(func, **overrides)

    def mass(*args, **kw):
        return mass_of(compiled(*args, **kw))

    return mass


def mass_of(result):
    """``tensor * exp(log_scale)`` for a program's result, in the tensor's backend."""
    tensor, log_scale = result
    if type(tensor).__module__.startswith("jax"):
        import jax.numpy as jnp

        return tensor * jnp.exp(log_scale)
    import numpy as np

    return tensor * np.exp(log_scale)


def parse_ir(func, **overrides):
    """The statements PAL hands to the code generator for ``func``: after parsing,
    yield normalization, well-formedness checking, reordering and marginalization.
    For structural assertions about the front end."""
    from pal.src.main import front_end

    kwargs = {**DEFAULT_KWARGS, **overrides}
    parsing_ctxt, _, _ = front_end(func, kwargs)
    return parsing_ctxt.pal_stmts
