# PAL

> **POPL 2027 evaluation:** to reproduce it, start with [`popl/README.md`](popl/README.md).

PAL is a probabilistic programming language embedded in Python for discrete models.
A PAL program is a decorated Python function; PAL compiles it to array code that computes
the exact distribution of the returned variables, and runs it with JAX (optionally
XLA-compiled, on CPU or GPU) or with NumPy.

```python
from pal import Bool, Fin, pal
from pal.query import posterior

Coins = Fin(7)

@pal
def gamblers_ruin(p, n):
    coins: Coins = 3
    for _ in range(n):
        if 0 < coins < 6:
            win: Bool = sample([1 - p, p])
            coins = coins + 1 if win else coins - 1
    return coins

print(posterior(gamblers_ruin(0.45, 20)).round(3))
# [0.602 0.021 0.    0.034 0.    0.014 0.33 ]
```

A gambler starts with 3 coins and, each round, wins a coin with probability `p` or loses
one, until ruined (0 coins) or at the goal (6 coins). The program computes the distribution
of the gambler's coins after `n` rounds: after 20 rounds, the gambler is ruined with
probability 0.602 and at the goal with probability 0.33. `gamblers_ruin(0.45, 20)` returns
the unnormalized mass of each value of `coins` (see [Queries](#queries)), and `posterior`
normalizes it. [`examples/gamblers_ruin.py`](examples/gamblers_ruin.py) is the same program.

## Setup

The development environment is a Nix flake:

```sh
nix develop            # Python 3.12 with JAX (CUDA), NumPy, and the benchmark tools
```

`nix develop` puts the repository root on `PYTHONPATH`, so `import pal` uses this
checkout.

## The language

| Statement | Meaning |
|---|---|
| `x: T = sample(w)` | draw `x` from domain `T` with weights `w`, normalized per assignment of the variables `w` reads; `_` in `w` stands for `x` |
| `x: T = flip(p)` | `x` is 1 with probability `p` and 0 with probability `1 - p` |
| `x: T = categorical(w)` | draw `x` from `T` with weight `w[v]` for the value `v`; `w` is an array parameter or loop input with one weight per value of `T`, normalized as `sample` normalizes |
| `x: T = e` | deterministic assignment |
| `x: T` | declare `x`, for an `if` after it to assign in every branch |
| `x = e` | assign a declared `x`, or, in a branch or loop body, a variable from before the `if` or loop; `x = y` for a variable `y` makes `x` name `y`'s value |
| `condition(e)` | keep only the outcomes where `e` holds |
| `observe(x, v)` | `condition(x == v)`; `v` may be a list of values |
| `if` / `elif` / `else` | branch; after it, a variable that a branch assigns holds the value from the branch taken, and a branch that leaves it alone keeps its earlier value |
| `for _ in range(n):` | a loop of `n` steps (`n` an integer, a parameter, or a random variable); a variable assigned before the loop and again in the body carries from one step to the next |
| `for p in theta:` | the same loop, once per row of the parameter `theta` (its leading axis is the iteration), with `p` bound to the row; `for p, q in zip(theta, phi):` takes rows of two parameters |
| `return x, y` | the variables whose joint distribution is computed |

```python
@pal
def hmm(umbrellas):
    rain: Bool = sample([0.5, 0.5])
    for u in umbrellas:
        rain_today: Bool = sample(rain > [[0.7, 0.3], [0.3, 0.7]])
        umbrella: Bool = sample(rain_today > [[0.8, 0.2], [0.1, 0.9]])
        observe(umbrella, u)
        rain = rain_today
    return rain
```

Domains are `Bool`, `Fin(n)` (values `0 … n-1`; `Fin2` … `Fin9` are predefined) or any
Python list of values. Weights can be written as expressions (`0.9 if x == y else 0.1`),
as a list over the domain (`[0.3, 0.7]`), or as a guarded table (`x > [w0, w1, …]`, which
means `w0 if x == 0 else w1 if x == 1 else …`). A list has one entry per value of the
variable it is over (`_` or `x`); the compiler rejects any other length. A weight row that sums to zero
contributes zero mass. Function parameters that are not random (probabilities, the loop
count) are ordinary arguments.

A block assigns each name once. A branch or loop body may also assign, once, a variable
that has a value (or is declared) before its `if` or loop: that is how a branch gives the
`if` a result and how a loop carries its state. A read sees the latest assignment, and on
the right of an assignment to `x`, `x` is its value before it. A variable first assigned
inside a branch or loop body is local to it, unless every branch of the `if` assigns it
with the same type. A loop input exists only in its loop. Loops nest, and an inner loop
can run over a row of an enclosing loop's input (`for row in grid: for q in row:`, over a
two-dimensional parameter `grid`); a loop's count cannot be a row. A
per-iteration row is data, not a random variable. A parameter or row that an expression
reads must be a number; an array is read only by `categorical`, as in
`for w in rows: x = categorical(w)`. The program checks this when it runs, or when JAX
traces it. See [`examples/`](examples/README.md) for complete programs.

## Queries

A compiled program returns the unnormalized mass of its returned variables' values,
restricted to the outcomes its conditions keep, as a pair `(array, log_scale)`: the mass is
`array * exp(log_scale)`. The array has one axis per returned variable, in the order of the
`return`, indexed by the position of each value in its domain. A loop whose body may lose
mass (it conditions, or a weight row may sum to zero) divides the array by its largest entry
after each iteration and adds the log of the divisor to `log_scale`, so long chains do not
underflow; `log_scale` is 0 when no loop does. `pal.query` computes queries from that
result, on NumPy or JAX arrays, and under JAX differentiably:

| Function | Result |
|---|---|
| `posterior(r)`, `log_posterior(r)` | the joint distribution given the conditions, or its log (accurate where the probabilities underflow) |
| `log_evidence(r)`, `evidence(r)` | the probability of the conditions, or its log |
| `marginal(r, keep)` | the posterior of the variables at the axes `keep` |
| `expectation(r, values)` | the posterior expectation of `values`, one per outcome |
| `kl_divergence(target, r)` | KL(target ‖ posterior) |
| `mode(r)` | the most probable outcome, as domain positions |

```python
from pal.query import posterior
p_cheating = posterior(casino(rolls))[1]
```

## Running programs

A script's `@pal` functions take the compiler's options from the command line
(`python program.py --numpy`); options passed to the decorator, as in
`@pal(numpy=True)`, take precedence:

| Flag | Default | Effect |
|---|---|---|
| `--numpy` | off | run with NumPy instead of JAX |
| `--jit` / `--no-jit` | on | XLA-compile the program (JAX only) |
| `--dtype float32\|float64` | `float64` | precision of probabilities |
| `--lva` / `--no-lva` | on | marginalize each variable as soon as it is no longer needed |
| `--reorder` / `--no-reorder` | on | reorder each block to lower the peak tensor size |
| `--prune` | off | drop factors that cannot affect the result |
| `--table-lowering` / `--no-table-lowering` | on | turn constant weight tables into arrays |
| `--rescale` / `--no-rescale` | each loop that may lose mass | rescale every loop / no loop (see [Queries](#queries)) |
| `--print-compiled`, `--print-parsed` | off | show the generated array program / the parsed program |
| `--print-final-likelihood` | off | print the result |
| `--print-zero-mass` | off | report where weight rows summing to zero drop mass |
| `--print-pal-compilation-time`, `--print-device`, `--print-static-ndim-peak` | off | diagnostics |

`python program.py --help` prints the full list. Setting `PAL_REORDER_DEBUG=1` prints the
reordering pass's candidate orders.

## Tests

```sh
nix develop .#artifact --command python -m pytest unittests -q
```

`unittests/test_examples.py` runs every program in `examples/` and checks its answer.

## Benchmarks

[`popl/`](popl/README.md) holds the paper's benchmarks: the programs, their counterparts
for the baselines, and a Makefile that runs them and typesets the results.

## Licence

MIT; see [`LICENSE`](LICENSE).
