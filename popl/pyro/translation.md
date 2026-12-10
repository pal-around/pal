# How the PAL benchmark programs are written in Pyro

Every `gen_pyro*.py` translates the PAL program its sibling `gen_pal*.py` emits,
statement by statement, into a model for Pyro's tensor variable elimination
(`TraceEnum_ELBO` with parallel enumeration). The rules:

| PAL | Pyro |
|---|---|
| `x: T = sample(w)` | a `Categorical` site; for `Bool`, index 0 is False and 1 is True |
| `x: T = e`, or `x = e` (deterministic) | a torch expression, **except** that a value carried to the next loop iteration (a variable from before the loop, reassigned in its body), or returned, becomes a one-hot site (below) |
| a branch whose arms each sample or assign the same variable | one site whose probabilities are selected with `torch.where` (`pyro_runtime.choose`) |
| a branch that samples a variable only on some arms and uses it deterministically | the sample becomes an unconditional site: it sums to 1 on the arms that ignore it |
| `condition(e)` | an observed one-hot site on `e` being true |
| `for _ in range(n):`, `for p in xs:` | `for t in pyro.markov(range(n))` (history 1, sequential) |
| `return x` | a one-hot site `ret` in the last step, whose marginal is the answer |

Why the exceptions:

* **Pyro cannot branch on an enumerated value.** Under parallel enumeration a site's
  value is a tensor of every possibility, so a Python `if` on it is an error; the branch
  has to become a selection of probabilities or of values.
* **A carried value must be a site.** `pyro.markov` lets step t reuse the tensor
  dimensions of step t-2. That is only sound if everything step t reads from the past is
  a site of step t-1. A deterministic expression carried forward would still depend on
  sites of earlier steps, so the carried value is re-sampled as a one-hot site of the
  expression: the same distribution, and every dependency one step back.
* **The query is a site.** Pyro computes marginals of sites, so `ret` makes the returned
  value one, and the loop's last step emits it.

Grid networks run the first row (PAL's code before the loop) as step 0 of the same
`pyro.markov` loop, so its dimensions are recycled too; this only annotates lifetimes.

No translation uses `pyro.markov` for Bayesian networks, `vectorized_markov`, or any
parallel-scan contraction: without the annotation Pyro gives every latent its own
tensor dimension, so networks with more than 64 latents (andes, diabetes) fail, and
grid-link, which samples 3 coins per cell, runs out of dimensions on larger grids. Those
failures are part of the result and are recorded as `fail:dim_cap`.
