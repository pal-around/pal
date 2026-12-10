"""What every generated Pyro program runs: setup, timing, and the output protocol.

A generated program looks like::

    import pyro_runtime as R
    torch, pyro, dist = R.setup()

    def build():
        ...                      # create tensors on the device
        @pyro.infer.config_enumerate
        def model(): ...
        return model

    R.run(build, "target_site")

``setup`` reads the command line (``--device cpu|cuda``, ``--repeats``, ``--threads``,
``--check-allmarg``, ``--warmup``), imports torch and pyro, and configures float64 and the
device. ``run`` optionally answers a query
of a small unrelated model first (``--warmup``), times the model construction, then
``--repeats`` calls computing the posterior marginal of the target site by tensor variable
elimination, and prints::

    POPL-PYRO import: <seconds>          (importing torch and pyro)
    POPL-PYRO env: torch=... pyro=... device=... dtype=float64 threads=N
    POPL-PYRO warmup: <seconds>          (with --warmup)
    POPL-PYRO build: <seconds>
    POPL-PYRO call 1: <seconds>          (one line per call)
    POPL-PYRO split 1: trace=<s> contract=<s>   (the call's tracing and contraction)
    POPL-PYRO peak-rss-bytes: <n>        (growth of the resident set over build and calls)
    POPL-PYRO peak-gpu-bytes: <n>        (on a GPU: torch's peak allocation over them)
    POPL-PYRO largest-intermediate-bytes: <n>   (largest tensor of the contraction)
    POPL-PYRO answer: <p0> <p1> ...      (after all timing)
    POPL-PYRO allmarg-maxdiff: <x>       (with --check-allmarg)
    POPL-PYRO status: ok
    POPL-PYRO status: fail category=<dim_cap|oom|error> stage=<build|call> <Exception>: <message>

A Pyro exception is a result, not a crash: it is reported on the status line and the
process exits 0.

Each call computes the one marginal the PAL program returns (``single_marginal``), not
the marginals of every site: Pyro's own ``compute_marginals`` runs one contraction per
site, so it would be charged for work PAL does not do. ``--check-allmarg`` cross-checks
the result against ``compute_marginals``, outside the timed region.
"""

import argparse
import ctypes
import os
import sys
import time

_args = None
_torch = None


def _parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check-allmarg", action="store_true")
    ap.add_argument("--warmup", action="store_true",
                    help="run a small unrelated model first, so that the measured first query "
                         "pays for this model's work but not for warming up torch")
    return ap.parse_args()


def setup():
    """Parse the command line, import torch and pyro, and configure them."""
    global _args, _torch
    _args = _parse_args()
    started = time.perf_counter()
    import torch

    import pyro
    import pyro.distributions as dist

    if _args.device == "cuda" and not torch.cuda.is_available():
        _fail("error", "setup", "RuntimeError: torch.cuda.is_available() is False")
    if _args.threads:
        torch.set_num_threads(_args.threads)
    torch.set_default_dtype(torch.float64)
    torch.set_default_device(_args.device)
    pyro.set_rng_seed(_args.seed)
    _torch = torch
    print(f"POPL-PYRO import: {time.perf_counter() - started:.10f}", flush=True)
    print(f"POPL-PYRO env: torch={torch.__version__} pyro={pyro.__version__} device={_args.device} "
          f"dtype=float64 threads={torch.get_num_threads()}", flush=True)
    return torch, pyro, dist


# ---------------------------------------------------------------------------
# Helpers the generated models use
# ---------------------------------------------------------------------------

def cat(name, probs, obs=None):
    """A categorical sample site (a PAL ``sample``); Bool is index 0 = False, 1 = True."""
    import pyro
    import pyro.distributions as dist

    return pyro.sample(name, dist.Categorical(probs), obs=obs)


def onehot(value, n=2):
    """Probabilities putting all mass on ``value``: a deterministic value as a site."""
    return _torch.nn.functional.one_hot(value.long(), n).to(_torch.float64)


def choose(cond, then, other):
    """``then`` where the Bool ``cond`` holds, else ``other``, for probability vectors:
    the translation of a PAL branch whose arms each sample the same variable."""
    return _torch.where(cond.bool().unsqueeze(-1), then, other)


def bern(p):
    """PAL's ``[1 - p, p]``."""
    return _torch.tensor([1 - p, p])


def _sync():
    if _args.device == "cuda":
        _torch.cuda.synchronize()


def _category(exc: BaseException) -> str:
    text = str(exc)
    if "only tensors with up to 64 dims" in text:
        return "dim_cap"
    if isinstance(exc, MemoryError) or "out of memory" in text.lower():
        return "oom"
    return "error"


def _describe(exc: BaseException) -> str:
    """The exception's type and first line (Pyro appends a table of trace shapes)."""
    lines = str(exc).strip().splitlines()
    return f"{type(exc).__name__}: {lines[0] if lines else ''}"


def _fail(category: str, stage: str, message: str):
    message = " ".join(message.split())[:300]
    print(f"POPL-PYRO status: fail category={category} stage={stage} {message}", flush=True)
    sys.exit(0)


def single_marginal(elbo, model, guide, target):
    """Posterior marginal of the site ``target``, by one tensor contraction.

    This is the per-site step of Pyro's ``_compute_marginals``
    (pyro/infer/traceenum_elbo.py) run for a single site; it relies on Pyro internals, so
    Pyro is pinned (requirements-pyro.txt). It is ``trace`` followed by ``contract``.
    """
    return contract(*trace(elbo, model, guide), target)


def trace(elbo, model, guide):
    """Run the model under enumeration and collect its factors: the model trace, the log
    factors grouped by plate ordinal, and the dimensions to sum out."""
    from pyro.infer.traceenum_elbo import _compute_model_factors

    model_trace, guide_trace = next(elbo._get_traces(model, guide, (), {}))
    _, log_factors, _, sum_dims, _ = _compute_model_factors(model_trace, guide_trace)
    return model_trace, log_factors, sum_dims


def contract(model_trace, log_factors, sum_dims, target):
    """Contract the factors of ``trace`` to the posterior marginal of ``target``."""
    from pyro.infer.traceenum_elbo import _find_ordinal, _make_dist
    from pyro.ops import packed
    from pyro.ops.contract import contract_to_tensor

    site = model_trace.nodes[target]
    enum_dim = site["infer"]["_enumerate_dim"]
    logits = contract_to_tensor(
        log_factors, sum_dims,
        target_ordinal=_find_ordinal(model_trace, site),
        target_dims={site["infer"]["_enumerate_symbol"]},
    )
    logits = packed.unpack(logits, model_trace.symbol_to_dim)
    logits = logits.unsqueeze(-1).transpose(-1, enum_dim - 1)
    while logits.shape[0] == 1:
        logits = logits.squeeze(0)
    return _make_dist(site["fn"], logits)


def _status_bytes(key: str) -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(key + ":"):
                return int(line.split()[1]) * 1024
    return 0


def _reset_rss() -> int:
    """Return freed memory to the system and reset the resident high-water mark; return the
    resident set size, the baseline for the peak measured after the model runs."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        pass
    return _status_bytes("VmRSS")


def _warmup():
    """Answer one query of a small model unrelated to the measured one: this loads torch's
    kernels and allocator (and, on a GPU, creates the CUDA context). Its variables have 7
    values, so the contraction paths Pyro caches for it are not the measured model's."""
    import pyro
    import pyro.distributions as dist
    from pyro.infer import TraceEnum_ELBO

    start = _torch.full((7,), 1 / 7)
    step = _torch.full((7, 7), 1 / 7)

    @pyro.infer.config_enumerate
    def model():
        x = pyro.sample("_warmup_0", dist.Categorical(start))
        for i in pyro.markov(range(1, 4)):
            x = pyro.sample(f"_warmup_{i}", dist.Categorical(step[x]))

    single_marginal(TraceEnum_ELBO(max_plate_nesting=0), model, lambda: None, "_warmup_3")
    _sync()


def largest_intermediate_bytes(elbo, model, guide, target) -> int:
    """The size of the largest tensor in the contraction for ``target``: the largest factor
    or the largest intermediate of opt_einsum's path over the same factors (the path Pyro
    uses), in float64. The counterpart of PAL's static estimate of its largest array."""
    import math

    import opt_einsum
    from pyro.infer.traceenum_elbo import _compute_model_factors

    model_trace, guide_trace = next(elbo._get_traces(model, guide, (), {}))
    _, log_factors, _, _, _ = _compute_model_factors(model_trace, guide_trace)
    factors = [t for group in log_factors.values() for t in group]  # grouped by plate ordinal
    site = model_trace.nodes[target]
    inputs = [t._pyro_dims for t in factors]
    shapes = [tuple(t.shape) for t in factors]
    equation = ",".join(inputs) + "->" + site["infer"]["_enumerate_symbol"]
    largest = max((math.prod(s) for s in shapes), default=1)
    _, info = opt_einsum.contract_path(equation, *shapes, shapes=True)
    return 8 * max(largest, int(info.largest_intermediate))


def run(build, target: str):
    from pyro.infer import TraceEnum_ELBO

    def guide():
        pass

    if _args.warmup:
        t0 = time.perf_counter()
        _warmup()
        print(f"POPL-PYRO warmup: {time.perf_counter() - t0:.10f}", flush=True)

    rss_base = _reset_rss()
    if _args.device == "cuda":
        _torch.cuda.reset_peak_memory_stats()
    try:
        t0 = time.perf_counter()
        model = build()
        _sync()
        print(f"POPL-PYRO build: {time.perf_counter() - t0:.10f}", flush=True)
    except Exception as exc:  # noqa: BLE001 -- every failure is reported, not raised
        _fail(_category(exc), "build", _describe(exc))

    elbo = TraceEnum_ELBO(max_plate_nesting=0)
    probs = None
    try:
        for i in range(1, _args.repeats + 1):
            t0 = time.perf_counter()
            factors = trace(elbo, model, guide)
            _sync()
            t1 = time.perf_counter()
            probs = contract(*factors, target).probs
            _sync()
            t2 = time.perf_counter()
            print(f"POPL-PYRO call {i}: {t2 - t0:.10f}", flush=True)
            print(f"POPL-PYRO split {i}: trace={t1 - t0:.10f} contract={t2 - t1:.10f}", flush=True)
    except Exception as exc:  # noqa: BLE001
        _fail(_category(exc), "call", _describe(exc))

    print(f"POPL-PYRO peak-rss-bytes: {max(0, _status_bytes('VmHWM') - rss_base)}", flush=True)
    if _args.device == "cuda":
        print(f"POPL-PYRO peak-gpu-bytes: {_torch.cuda.max_memory_allocated()}", flush=True)
    try:
        size = largest_intermediate_bytes(elbo, model, guide, target)
        print(f"POPL-PYRO largest-intermediate-bytes: {size}", flush=True)
    except Exception as exc:  # noqa: BLE001 -- an estimate; its absence is not a failure
        print(f"POPL-PYRO largest-intermediate-error: {_describe(exc)}", flush=True)

    values = probs.detach().to("cpu").reshape(-1).tolist()
    total = sum(values)
    print("POPL-PYRO answer: " + " ".join(format(v / total, ".17g") for v in values), flush=True)
    if _args.check_allmarg:
        other = elbo.compute_marginals(model, guide)[target].probs.detach().to("cpu").reshape(-1)
        diff = max(abs(a / total - b) for a, b in zip(values, (other / other.sum()).tolist()))
        print(f"POPL-PYRO allmarg-maxdiff: {diff:.3g}", flush=True)
    print("POPL-PYRO status: ok", flush=True)
