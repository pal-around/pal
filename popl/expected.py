"""Failures the benchmarks are expected to show.

``bench.py`` records the prediction next to the actual status of every row, and
``check_agreement.py`` fails when a row that should succeed does not, or when a
predicted failure turns into something else.

A key is ``(suite, case_id, tool)`` or, for one configuration, ``(suite, case_id, label)``
with the CSV's name (``pal-numpy-nomarg-unrelated``); the value is the expected status,
where ``fail:*`` matches the categories the Pyro runtime reports and ``skipped`` is a size a
sweep skips after a smaller size failed. The size at which a sweep times out or runs out of
memory depends on the machine, so ``check_agreement.py`` reports it as the sweep's limit
rather than predicting it here.
"""

NOMARG_OOM = ("insurance", "water", "munin", "andes", "link", "diabetes", "hailfinder")

EXPECTED: dict[tuple[str, str, str], str] = {
    # Without pyro.markov, Pyro's enumeration needs more than PyTorch's 64 tensor
    # dimensions on these two networks.
    ("bayes", "andes", "pyro"): "fail:dim_cap",
    ("bayes", "diabetes", "pyro"): "fail:dim_cap",
    # Grid links sample three coins per cell, and the sites of two rows are alive at
    # once: about 8L dimensions, over 64 from L = 9.
    ("grid-link", "l9", "pyro"): "fail:dim_cap",
    **{("grid-link", f"l{L}", "pyro"): "skipped" for L in range(10, 101)},
    # Router grids keep two rows of L routers live: from L = 18 one contraction has more
    # than 26 dimensions, and Pyro's log-space einsum (pyro.ops.einsum.torch_log) renames
    # dimensions to the letters a-z only, so two of them collide.
    ("grid-router", "l18", "pyro"): "fail:error",
    **{("grid-router", f"l{L}", "pyro"): "skipped" for L in range(19, 101)},
    # Without eager marginalization, these networks' joint tables exceed the memory limit.
    **{("bayes", net, f"pal-numpy-nomarg{suffix}"): "oom"
       for net in NOMARG_OOM for suffix in ("", "-unrelated")},
}


def expected_status(suite: str, case_id: str, tool: str, label: str) -> str:
    return EXPECTED.get((suite, case_id, label), EXPECTED.get((suite, case_id, tool), "ok"))
