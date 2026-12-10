# Reproducing the evaluation

This directory reproduces the evaluation of *Tensorizing Probabilistic Programs for
Accelerated Exact Inference* (POPL 2027): the experiments of Section 11.2, the
microbenchmarks of Appendix C and the slam results of Appendix D. One command runs them,
checks that the tools agree, and typesets the paper's figures and Table 1 from the new
results.

It runs PAL (`../pal/`) and the baselines: Dice, Pyro, memo, Loaded Dice (Dice in Julia,
via Alea.jl) and BayesTensor. The Nix flake at the repository root provides all of them.

| | |
|---|---|
| Platform | Linux on x86-64, with Nix; an NVIDIA GPU for the grids, slam on the GPU and natlist |
| Memory | 64 GB (each process but Dice's is limited to 64 GB of address space) |
| Disk | about 13 GB for the environment |
| Network | only during installation |
| `make smoke` | every experiment at small sizes |
| `make full` | the paper's sweeps: about 30 hours on the host below |

The paper's results come from an Intel Core i7-7820X (8 cores) with 128 GB of memory and an
NVIDIA GeForce RTX 2080 Ti (11 GB), on Ubuntu 24.04.

## Claims

The claims are the paper's, measured on the host above; on another machine the numbers,
and how the CPU compares with the GPU, can differ. *Report* is `results/<run>/report.pdf`,
which `make full` and `make smoke` write.

| | Claim | Paper | Command | Report |
|---|---|---|---|---|
| C1 | On the Markov models, PAL/XLA scales linearly and outperforms Dice and Pyro by orders of magnitude, except on small instances. | §11.2, Fig. 11, top row | `make markov` | Fig. 11 |
| C2 | JIT compilation (cold minus warm) is a roughly constant overhead. | Fig. 11, middle row | `make markov` | Fig. 11 |
| C3 | The memory PAL/XLA's compiled program allocates is constant in the horizon. | Fig. 11, bottom row | `make memory` | Fig. 11 |
| C4 | On scaling, PAL/XLA is about 35× faster than memo at horizon 5·10⁴. | §11.2 | `make dicefig1` | Fig. 11 |
| C5 | On the Bayesian networks, PAL/NumPy is faster than Dice (geometric mean 17×, compilation and inference) on the 10 networks Dice finishes; Pyro and PAL/NumPy are close, and Pyro fails on Andes and Diabetes; without eager marginalization, 7 of the 12 networks exceed memory. | §11.2, Table 1 | `make bayes` | Table 1 and the speedups below it |
| C6 | On network reliability, PAL outperforms Dice by orders of magnitude; without eager marginalization PAL/XLA runs out of memory on small grids; PAL/XLA's measured peak stays close to the size of the N-joint tensor. | §11.2, Fig. 12 | `make grid GPU=0` | Fig. 12 |
| C7 | Tuning a random list generator (N = 400), PAL converges faster than Loaded Dice and Pyro; on the paper's host, an epoch takes milliseconds in PAL/XLA on the GPU and seconds in the others. | §11.2 | `make natlist GPU=0` | Tuning random generators |
| C8 | BayesTensor's compiled programs and compilation times grow quadratically (value expansion) or exponentially (unbalanced chain, nested observation), while PAL's stay small. | §11.2, Appendix C | `make microbench` | Microbenchmarking BayesTensor |
| C9 | On slam, PAL/XLA's time is linear in the number of readings; on the paper's host, the GPU is faster than the CPU at every size. | Appendix D | `make slam GPU=0` | slam |

Without a GPU (no `GPU=`), the grids and natlist run PAL/XLA on the CPU, and slam runs on
the CPU only.

## Getting started

Install [Nix](https://nixos.org/download) with flakes. The GPU runs work with an NVIDIA driver
for CUDA 12.9 or later (the CUDA version `nvidia-smi` shows); the environment brings its
own CUDA runtime.

From the repository root, enter the environment (the first time, it downloads and builds
it), then download Alea.jl's Julia packages:

```sh
nix --experimental-features 'nix-command flakes' develop
make -C popl setup        # ends with "Alea.jl is ready."; nothing later needs the network
```

All later commands run inside this environment. Then run the sanity test:

```sh
make -C popl smoke GPU=0  # GPU=<index as nvidia-smi shows it>; leave it out without a GPU
```

It runs every experiment at small sizes, writes `popl/results/smoke_<date>/report.pdf` and
ends with `check_agreement.py`'s summary of the answers. At these sizes the curves are
short.

If PAL/XLA does not find the GPU, check that `nvidia-smi` works and that the index is the
one it shows. `../sitecustomize.py` loads the driver's `libcuda.so.1` and
`libnvidia-ml.so.1` from `/usr/lib/x86_64-linux-gnu`, `/usr/lib64` or
`/run/opengl-driver/lib`; a driver elsewhere needs its directory added there.

## Running the evaluation

```sh
make -C popl full GPU=0
```

runs everything, then `make report` and `make check`, into `popl/results/<date>/`. A run
whose CSV exists is skipped, so an interrupted run resumes with
`make -C popl full GPU=0 RESULTS_ROOT=results/<date>`. Parts run on their own the same way:

| Command | Runs | Time on the host above |
|---|---|---|
| `make markov` | the six Markov models: PAL/XLA (CPU), Dice, Pyro; memo on scaling | about 11 h |
| `make memory` | the Markov models' compiled programs' allocation | minutes |
| `make bayes` | the 12 networks: PAL/NumPy with and without eager marginalization, Dice, Pyro | about 2 h 10 min |
| `make grid` | the two grid families: PAL/XLA (on the GPU given `GPU=`) with and without eager marginalization, PAL/NumPy, Dice, Pyro | about 15 h |
| `make natlist` | generator tuning: PAL, Loaded Dice, Pyro | about 1 h 30 min |
| `make microbench` | the three microbenchmarks: PAL/NumPy and BayesTensor | about 1 h |
| `make <suite>`, `make <suite>.<tool>` | one suite, or one tool on it (`make caesar.dice`) | |
| `make report RESULTS_ROOT=results/<run>` | `report.pdf` from a run | under a minute |
| `make check RESULTS_ROOT=results/<run>` | the answers agree across tools | under a minute |

The cipher benchmark's files are named `caesar`, and scaling's are named `dicefig1`.

### What is measured

- Every run is in double precision. Each size runs in fresh processes (5 trials; 3 on the
  grids and the Bayesian networks), and every number is the mean over them.
- **PAL** first compiles and runs an unrelated program (`pal_warmup.py`), so that its time
  excludes starting Python and loading PAL and its back end; the reported time is the
  model's compilation plus its first call (for XLA, tracing and JIT compilation included).
  *Warm* is the compilation plus a later call.
- **Dice** reports its compilation (reading the program and building every BDD) and its
  inference (weighted model counting) from inside its process (`-time-phases`), without
  its start-up; the figures plot their sum.
- **Pyro** first answers a small unrelated query; the reported time is its first query on
  the model, by tensor variable elimination. How PAL programs become Pyro programs is in
  [`pyro/translation.md`](pyro/translation.md).
- **memo** is timed on its first call, which compiles.
- **BayesTensor**'s compile time is its compiler, after compiling an unrelated program in the
  same JVM, plus Python's parse of the program it emits; its inference is the program's
  first call.
- **Limits.** Every tool has the same limit per process: 10 minutes on the Markov models
  and the microbenchmarks, 60 minutes on the grids and the networks. Once a size fails (it times
  out, runs out of memory or crashes), the larger sizes of that sweep are skipped.

`bench.py`'s docstring defines every column of the CSVs.

### Checking the answers

`make check` (`check_agreement.py`) compares every tool's full answer on every case, checks
the answers known in closed form, compares every status with [`expected.py`](expected.py),
and checks that the timing columns are filled; it writes `agree.csv` and fails on any
problem. The expected failures are Pyro's: on Andes and Diabetes and on link-failure grids
from 9 × 9, it needs more tensor dimensions than PyTorch's 64, and on router-failure grids
from 18 × 18 its log-space contraction runs out of dimension names. On natlist, PAL and
Loaded Dice minimize the same exact KL divergence by the same gradient-descent update, so
the check requires their losses to agree at every epoch. Pyro starts from the same loss,
but its gradients are not exact (see `natlist/natlist_pyro.py`), so its loss decreases more
slowly.

### What to compare

On another machine, look for these shapes:

- **Fig. 11.** PAL/XLA's time grows at most linearly with the horizon and lies below
  Dice's and Pyro's except at the smallest horizons. Cold minus warm does not grow with the
  horizon. The memory row is flat.
- **Table 1.** The speedups printed below the table: PAL/NumPy over Dice, and Pyro against
  PAL. The *no marg.* columns show o.o.m. on 7 networks.
- **Fig. 12.** Dice stops at a small grid; PAL/NumPy and PAL/XLA continue, and PAL/XLA without
  eager marginalization (dashed) stops early. In (c) and (d), PAL/XLA's peak follows the
  N-joint curve.
- **Tuning random generators.** PAL/XLA's and Loaded Dice's curves have the same shape
  against time, shifted by each tool's time per epoch; Pyro's starts at the same loss and
  descends more slowly.
- **Microbenchmarks.** BayesTensor's compile time and program size rise steeply with *n*
  and *d*; PAL's program size is constant in *n* and grows linearly in *d*.
- **slam.** PAL/XLA's time grows at most linearly with the number of readings; Dice's rises
  steeply and stops after a few readings.

## Files

```
Makefile              the commands above
bench.py              runs one tool and back end over one suite, and writes a CSV
check_agreement.py    the checks of `make check`; expected.py lists the expected failures
pal_warmup.py         the unrelated program PAL warms up on
xla_memory.py         the compiled programs' allocation (`make memory`)
caesar/ diamond/ ladder/ dicefig1/ casino/ slam/
                      the Markov models: gen_pal.py, gen_dice.py, gen_pyro.py;
                      dicefig1/memo_dicefig1.py; casino/rolls.py and slam/readings.py, the
                      simulated observations
bayesian_networks/    the networks (.bif), their PAL, Dice and Pyro generators, and the
                      queries (networks.py)
grid_networks/        the network-reliability generators
natlist/              generator tuning: natlist.py (PAL), natlist.jl (Loaded Dice),
                      natlist_pyro.py (Pyro)
microbench/           the microbenchmarks' PAL and BayesTensor generators
bayestensor/          BayesTensor's runner (bt_runtime.py) and timing entry point
pyro/                 the runtime every generated Pyro program uses
report/               make_report.py and the paper's figure sources
tests/                pytest (python -m pytest popl/tests, from the repository root)
```

## Other inputs

Inside the environment, in `popl/`:

```sh
python bench.py --tool pal --backend xla-cpu --output-dir results/mine caesar -L 7,70,700
python bench.py --tool dice --output-dir results/mine bayes --networks alarm
python bayesian_networks/gen_pal.py --bif my-network.bif --node 3 > net.py
python net.py --numpy                                  # run a generated PAL program
python natlist/natlist.py --n 50 --epochs 200 --output-csv loss.csv
```

A PAL program is a Python module with a decorated function; `../examples/` and the
programs under `results/*/*/sources/` show the language, and `python <program> --help` lists
PAL's options. `../README.md` describes the language.
