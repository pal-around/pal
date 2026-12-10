"""Benchmark driver for popl/.

Runs one tool, on one backend, over one or more suites, and writes one CSV row per case:

    python bench.py --tool pal --backend xla-cpu --output-dir results/x caesar -L 1,2,5
    python bench.py --tool dice --output-dir results/x bayes --networks cancer,survey

Tools and backends:

    pal   xla-cpu | xla-gpu | numpy   (Bayes nets: numpy only)
    dice  native                      (`dice` unless --dice-cmd says otherwise)
    pyro  cpu | cuda                  (cuda needs a CUDA build of torch)
    memo  cpu | cuda                  (dicefig1 only)
    bayestensor  cpu                  (the microbenchmarks; BAYESTENSOR_HOME,
                                      BAYESTENSOR_CLASSPATH: see bayestensor/bt_runtime.py)

Suites: caesar, diamond, dicefig1, ladder, casino, slam (-L lengths), bayes (--networks), grid-link
and grid-router (-L grid sizes), and §11's microbenchmarks value-expansion (-N domain sizes),
unbalanced and nested-observe (-N nesting depths), whose size is the L column.

**What is timed.** Each case runs ``--trials`` times, each in a fresh process.

* PAL. The generated program is rewritten (``instrument_pal_source``) to compile and call
  a copy of the model (``--pal-warmup unrelated``: pal_warmup.py's unrelated program, CSV
  ``pal-<backend>-unrelated``) ``--warmup`` times, then compile the model itself and call it
  ``--calls`` times, then print the returned distribution -- after all timing.
  ``--no-marg`` compiles with eager marginalization off (``--no-lva``, CSV
  ``pal-<backend>-nomarg``). From
  PAL's ``PAL compilation time`` and ``Run N`` lines:

    cold_compile_s   the first compile in the process: the warm-up copy of the model
                     (empty with ``--pal-warmup unrelated``)
    cold_call_s      its first call: JAX trace + XLA compile + device start-up + the
                     run itself (NumPy: just the run)
    cold_s           cold_compile_s + cold_call_s
    compile_s        compiling the measured model, after the warm-up
    first_call_s     the measured model's first call
    first_query_s    compile_s + first_call_s
    repeated_*       the measured model's later calls

* Pyro. The generated program (``pyro/pyro_runtime.py``) builds the model and computes
  the query's marginal ``--calls`` times. Without ``--pyro-warmup``, building and the
  first computation are cold_compile_s, cold_call_s and cold_s; with it (CSV
  ``pyro-<backend>-warm``), a small unrelated model's query is answered first and they
  are compile_s, first_call_s and first_query_s. repeated_* are the later computations.
* memo. ``dicefig1/memo_dicefig1.py`` calls the model ``--calls`` times in one process;
  memo compiles inside the first call, so that call is cold_call_s and cold_s, and the
  later calls are repeated_*.
* PAL and Pyro. import_s is importing the tool (PAL: the program's imports; Pyro: torch and
  pyro); e2e_cold_s = import_s + cold_s, end to end in a fresh process. peak_rss_bytes is
  the growth of the resident set over compiling or building the measured model and calling
  it; PAL's peak_inference_rss_bytes is the growth over its calls alone; peak_gpu_bytes is the GPU's peak (PAL: JAX's
  ``peak_bytes_in_use``; Pyro: torch's peak allocation, reset before the build);
  static_peak_bytes is Pyro's largest contraction tensor (median over trials) and, for PAL on
  the grids, the compiler's static estimate of its largest array (``--print-static-ndim-peak``,
  from a separate, untimed compile), recorded for every size the sweep reaches.
* Pyro's split. Each query is tracing the model (running it under enumeration and
  collecting its factors) followed by contracting the factors: first_trace_s and
  first_contract_s are the first query's, repeated_trace_s and repeated_contract_s the
  later queries' (means).

* BayesTensor (bayestensor/bt_runtime.py). compile_s is its Scala compiler after a warm-up on
  an unrelated program; parse_s is Python's parse of the generated source; first_call_s is
  the program's first execution (tables, opt_einsum's planning, contraction); first_query_s
  = compile_s + parse_s + first_call_s; repeated_* are later executions of the program as
  written (planning included); repeated_cached_* are the contraction alone with its plan
  made beforehand; plan_s is that planning.
* Dice. Dice runs with ``-time-phases`` (the flake's Dice, patched by
  ``nix/dice/dice-time-phases.patch``), which times its phases inside the
  process, so neither includes process start-up:

    compile_s        reading and parsing the program, desugaring it, and building every
                     BDD: the program's, and the query's (the indicator BDD of each value,
                     conjoined with the evidence); none depends on the flips' weights
    first_call_s     weighted model counting on those BDDs, which gives the query's table
    first_query_s    compile_s + first_call_s
    process_s        the whole process, start-up included

  A Dice run that times out after building its BDDs keeps its compile_s.
* Program size. On the microbenchmarks, program_bytes is the size of the compiled program
  (PAL: the program --print-compiled prints, from a separate, untimed run; BayesTensor:
  the generated Python source), and largest_table_cells is BayesTensor's largest table.

Every per-trial number is the mean over trials, with ``_std`` (standard deviation) and
``_median_s`` columns; the later calls of all trials are pooled: repeated_s is their
mean, with repeated_std, repeated_median_s and repeated_min_s.

**Answers.** Every row records the query's full distribution (``answer``, normalized,
``.17g``) so ``check_agreement.py`` can compare tools. PAL's result is printed after
timing, never inside it.

**Failures.** A case that fails, times out, runs out of memory (``oom``) or crashes gets
that status; in a size sweep the larger sizes are then marked ``skipped``
(``--no-stop-after-failure`` to run them anyway). ``expected_status`` records the failures ``expected.py`` predicts.
"""

from __future__ import annotations

import ast
import copy
import csv
import logging
import os
import re
import resource
import shlex
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import click

from expected import expected_status

logger = logging.getLogger(__name__)

POPL_ROOT = Path(__file__).resolve().parent
REPO_ROOT = POPL_ROOT.parent

PAL_BACKENDS = ("xla-cpu", "xla-gpu", "numpy")
OOM_MESSAGES = ("MemoryError", "RESOURCE_EXHAUSTED", "Out of memory", "out of memory",
                "memory allocation of", "std::bad_alloc")
BACKENDS = {"pal": PAL_BACKENDS, "dice": ("native",), "pyro": ("cpu", "cuda"), "memo": ("cpu", "cuda"),
            "bayestensor": ("cpu",)}

RUN_LINE_RE = re.compile(r"^Run\s+(\d+):\s*([0-9]*\.?[0-9]+)")
PAL_COMPILE_LINE_RE = re.compile(r"^PAL compilation time:\s*([0-9]*\.?[0-9]+)")
PAL_ANSWER_RE = re.compile(r"^POPL-PAL answer:\s*(.*)$")
PAL_DTYPE_RE = re.compile(r"^POPL-PAL dtype:\s*(\S+)")
PAL_STAT_RE = re.compile(r"^POPL-PAL (import|peak-rss-bytes|peak-inference-rss-bytes|peak-gpu-bytes):\s*(\S+)")
PAL_STATIC_PEAK_RE = re.compile(r"^Static peak memory bytes:\s*(\d+)")
DEVICE_RE = re.compile(r"^Device:\s*(.*)$")
MEMO_RE = re.compile(r"^POPL-MEMO (answer|dtype):\s*(.*)$")
DICE_PHASE_RE = re.compile(r"^POPL-DICE (compile|inference):\s*([0-9]*\.?[0-9]+)")
PYRO_RE = re.compile(r"^POPL-PYRO (env|import|warmup|build|call \d+|split \d+|answer|allmarg-maxdiff|status|"
                     r"peak-rss-bytes|peak-gpu-bytes|largest-intermediate-bytes):\s*(.*)$")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _mean_std_median(values: list[float]) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    return (statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0,
            statistics.median(values))


# Per-trial quantities: each is reported as its mean over trials, with _std and
# _median_s columns.
MICROBENCH_SUITES = ("value-expansion", "unbalanced", "nested-observe")
GRID_SUITES = ("grid-link", "grid-router")

TRIAL_COLUMNS = ("cold_compile_s", "cold_call_s", "cold_s", "compile_s", "first_call_s", "first_query_s",
                 "import_s", "warmup_s", "e2e_cold_s", "first_trace_s", "first_contract_s", "parse_s",
                 "plan_s", "process_s")


def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _format_vector(values: list[float]) -> str:
    return " ".join(format(v, ".17g") for v in values)


def _normalize(values: list[float]) -> tuple[list[float], float]:
    mass = sum(values)
    if mass > 0:
        return [v / mass for v in values], mass
    return values, mass


def _setup_logging(log_file: Path) -> None:
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    root.setLevel(logging.DEBUG)
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(message)s"))
    root.addHandler(console)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    root.addHandler(fh)


# ---------------------------------------------------------------------------
# PAL: source instrumentation and output parsing
# ---------------------------------------------------------------------------

def _is_time_execution_call(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "time_execution"
    )


def static_probe_source(source: str) -> str:
    """The generated program without its ``time_execution`` calls: running it compiles the
    model, printing PAL's static estimates, and stops."""
    tree = ast.parse(source)
    tree.body = [node for node in tree.body if not _is_time_execution_call(node)]
    return ast.unparse(tree) + "\n"


def out_of_memory(returncode: int, stderr: str) -> bool:
    """Whether a failed process ran out of memory: the system killed it (SIGKILL), or it
    reported running out."""
    return returncode == -9 or any(m in stderr for m in OOM_MESSAGES)


def _is_pal_decorated(node: ast.stmt) -> bool:
    if not isinstance(node, ast.FunctionDef):
        return False
    for dec in node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Name) and target.id == "pal":
            return True
    return False


# Run before the measured model is compiled: reset the resident high-water mark, so the
# peak reported after its calls is the growth over compiling and running it.
_PAL_RSS_RESET = """
def _popl_status(key):
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith(key + ':'):
                return int(line.split()[1]) * 1024
    return 0
def _popl_reset_rss():
    import ctypes
    try:
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except OSError:
        pass
    try:
        with open('/proc/self/clear_refs', 'w') as f:
            f.write('5')
    except OSError:
        pass
    return _popl_status('VmRSS')
_popl_rss_base = _popl_reset_rss()
"""

# Run after the measured model is compiled, before its first call: the compile's peak, and
# a second reset, so the inference peak is the growth over the calls alone.
_PAL_RSS_COMPILED = """
_popl_rss_compile = max(0, _popl_status('VmHWM') - _popl_rss_base)
_popl_rss_base_inf = _popl_reset_rss()
"""

_PAL_PEAKS = """
_popl_rss_inf = max(0, _popl_status('VmHWM') - _popl_rss_base_inf)
print('POPL-PAL peak-rss-bytes:', max(_popl_rss_compile, _popl_rss_base_inf - _popl_rss_base + _popl_rss_inf))
print('POPL-PAL peak-inference-rss-bytes:', _popl_rss_inf)
try:
    import jax as _popl_jax
    _popl_stats = _popl_jax.devices()[0].memory_stats() or {}
    if 'peak_bytes_in_use' in _popl_stats:
        print('POPL-PAL peak-gpu-bytes:', _popl_stats['peak_bytes_in_use'])
except Exception:
    pass
"""


def instrument_pal_source(source: str, warmup: int, calls: int, unrelated: bool = False) -> str:
    """Rewrite a generated PAL program for timing.

    The generators emit: a preamble, one ``@pal`` function, and trailing
    ``time_execution(f, *args)`` calls. The result is: the preamble; a copy of the function
    named ``<f>_warmup``, called ``warmup`` times; the function itself, called ``calls``
    times; and a print of the last result. Because ``time_execution`` numbers its runs
    across the whole process, the warm-up calls are ``Run 1 .. warmup`` and the measured
    calls follow.
    """
    tree = ast.parse(source)
    funcs = [i for i, node in enumerate(tree.body) if _is_pal_decorated(node)]
    if len(funcs) != 1:
        raise ValueError(f"expected exactly one @pal function, found {len(funcs)}")
    idx = funcs[0]
    func = tree.body[idx]
    timing = [node for node in tree.body[idx + 1:] if _is_time_execution_call(node)]
    if not timing:
        raise ValueError("no time_execution(...) call after the @pal function")
    extra_args = timing[0].value.args[1:]
    rest = [node for node in tree.body[idx + 1:] if not _is_time_execution_call(node)]

    warm = copy.deepcopy(func)
    warm.name = f"{func.name}_warmup"
    if unrelated:
        # The warm-up is pal_warmup.py's program, compiled from its own file: nothing of the
        # measured model is compiled or parsed before the measured compile.
        warm = ast.parse(
            f"import sys as _popl_sys\n_popl_sys.path.insert(0, {str(POPL_ROOT)!r})\n"
            "from pal_warmup import unrelated_warmup").body
        warm_name = "unrelated_warmup"
    else:
        warm = [warm]
        warm_name = warm[0].name

    def call(name: str, args: list[ast.expr]) -> ast.Call:
        return ast.Call(func=ast.Name(id="time_execution", ctx=ast.Load()),
                        args=[ast.Name(id=name, ctx=ast.Load()), *copy.deepcopy(args)],
                        keywords=[])

    body: list[ast.stmt] = ast.parse("print('POPL-PAL import:', _popl_time.perf_counter() - _popl_t0)").body
    body += warm
    # The unrelated program takes no arguments; a copy of the model takes the model's.
    body += [ast.Expr(value=call(warm_name, [] if unrelated else extra_args)) for _ in range(warmup)]
    body += ast.parse(_PAL_RSS_RESET).body
    body.append(func)
    body += ast.parse(_PAL_RSS_COMPILED).body
    body += [ast.Assign(targets=[ast.Name(id="_popl_ret", ctx=ast.Store())], value=call(func.name, extra_args))
             for _ in range(calls)]
    report = ast.parse(_PAL_PEAKS).body + ast.parse(
        "import numpy as _popl_np\n"
        "_popl_out = _popl_np.asarray(_popl_ret[0] if isinstance(_popl_ret, tuple) else _popl_ret)\n"
        "print('POPL-PAL dtype:', _popl_out.dtype)\n"
        "print('POPL-PAL answer:', ' '.join(format(float(v), '.17g') for v in _popl_out.ravel()))\n"
    ).body
    clock = ast.parse("import time as _popl_time\n_popl_t0 = _popl_time.perf_counter()").body
    tree.body = clock + tree.body[:idx] + body + rest + report
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


def pal_program_bytes(stdout: str) -> Optional[int]:
    """The size of the compiled program in the output of a ``--print-compiled`` run: the
    lines between the "Compiled program" banner and the next banner."""
    lines = stdout.splitlines()
    start = next((i for i, line in enumerate(lines) if "Compiled program" in line), None)
    if start is None:
        return None
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("====")), len(lines))
    return len("\n".join(lines[start + 1:end]).encode("utf-8"))


def parse_pal_output(stdout: str) -> dict[str, Any]:
    runs: list[float] = []
    compiles: list[float] = []
    answer: list[float] | None = None
    dtype = device = None
    stats: dict[str, float] = {}
    for line in stdout.splitlines():
        if m := RUN_LINE_RE.match(line):
            runs.append(float(m.group(2)))
        elif m := PAL_COMPILE_LINE_RE.match(line):
            compiles.append(float(m.group(1)))
        elif m := PAL_ANSWER_RE.match(line):
            answer = [float(t) for t in m.group(1).split()]
        elif m := PAL_DTYPE_RE.match(line):
            dtype = m.group(1)
        elif (m := DEVICE_RE.match(line)) and device is None:
            device = m.group(1).strip()
        elif m := PAL_STAT_RE.match(line):
            stats[m.group(1)] = float(m.group(2))
    return {"runs": runs, "compiles": compiles, "answer": answer, "dtype": dtype, "device": device,
            "import": stats.get("import"), "peak_rss": stats.get("peak-rss-bytes"),
            "peak_inf_rss": stats.get("peak-inference-rss-bytes"), "peak_gpu": stats.get("peak-gpu-bytes")}


def parse_memo_output(stdout: str) -> dict[str, Any]:
    runs: list[float] = []
    fields: dict[str, str] = {}
    device = None
    for line in stdout.splitlines():
        if m := RUN_LINE_RE.match(line):
            runs.append(float(m.group(2)))
        elif m := MEMO_RE.match(line):
            fields[m.group(1)] = m.group(2).strip()
        elif (m := DEVICE_RE.match(line)) and device is None:
            device = m.group(1).strip()
    answer = [float(t) for t in fields["answer"].split()] if "answer" in fields else None
    return {"runs": runs, "answer": answer, "dtype": fields.get("dtype"), "device": device}


# ---------------------------------------------------------------------------
# Dice: output parsing
# ---------------------------------------------------------------------------

def parse_dice_output(stdout: str) -> list[float] | None:
    """The query's distribution from Dice's ``Joint Distribution`` table, indexed by value
    (``false``/``true`` are 0/1). Values Dice does not list get probability 0."""
    table: dict[int, float] = {}
    in_block = saw_header = False
    for line in stdout.splitlines():
        if "Joint Distribution" in line:
            in_block, saw_header = True, False
            continue
        if not in_block:
            continue
        parts = line.split()
        if not parts:
            if saw_header:
                break
            continue
        if parts[0].lower() == "value":
            saw_header = True
            continue
        if not saw_header or len(parts) < 2:
            continue
        key = {"false": 0, "true": 1}.get(parts[0].lower())
        if key is None:
            try:
                key = int(parts[0])
            except ValueError:
                return None
        table[key] = float(parts[1])
    if not table:
        return None
    return [table.get(i, 0.0) for i in range(max(table) + 1)]


def parse_dice_phases(stderr: str) -> dict[str, float]:
    """The ``POPL-DICE compile`` and ``inference`` times that ``dice -time-phases`` prints."""
    return {m.group(1): float(m.group(2)) for line in stderr.splitlines()
            if (m := DICE_PHASE_RE.match(line))}


# ---------------------------------------------------------------------------
# Pyro: output parsing
# ---------------------------------------------------------------------------

BT_RE = re.compile(r"^POPL-BT (env|compile|program-bytes|parse|largest-table-cells|call \d+|plan|cached \d+|"
                   r"peak-inference-rss-bytes|dtype|answer):\s*(.*)$")


def parse_bt_output(stdout: str) -> dict[str, Any]:
    """The ``POPL-BT`` lines of bayestensor/bt_runtime.py."""
    out: dict[str, Any] = {"env": None, "compile": None, "program_bytes": None, "parse": None,
                           "largest_table_cells": None, "calls": [], "plan": None, "cached": [],
                           "peak_inf_rss": None, "dtype": None, "answer": None}
    for line in stdout.splitlines():
        m = BT_RE.match(line)
        if not m:
            continue
        key, value = m.group(1), m.group(2).strip()
        if key in ("env", "dtype"):
            out[key] = value
        elif key in ("compile", "parse", "plan"):
            out[key] = float(value)
        elif key in ("program-bytes", "largest-table-cells"):
            out[key.replace("-", "_")] = int(value)
        elif key.startswith("call"):
            out["calls"].append(float(value))
        elif key.startswith("cached"):
            out["cached"].append(float(value))
        elif key == "peak-inference-rss-bytes":
            out["peak_inf_rss"] = float(value)
        else:
            out["answer"] = [float(t) for t in value.split()]
    return out


def parse_pyro_output(stdout: str) -> dict[str, Any]:
    """The ``POPL-PYRO`` lines of pyro_runtime.py. ``status`` is ``ok``, ``fail:<category>``
    or None when the program never reported one."""
    out: dict[str, Any] = {"env": None, "import": None, "warmup": None, "build": None, "calls": [], "splits": [],
                           "answer": None, "allmarg_maxdiff": None, "status": None, "error": None,
                           "peak_rss": None, "peak_gpu": None, "largest": None}
    numbers = {"import": "import", "warmup": "warmup", "peak-rss-bytes": "peak_rss",
               "peak-gpu-bytes": "peak_gpu", "largest-intermediate-bytes": "largest"}
    for line in stdout.splitlines():
        m = PYRO_RE.match(line)
        if not m:
            continue
        key, value = m.group(1), m.group(2).strip()
        if key == "env":
            out["env"] = value
        elif key in numbers:
            out[numbers[key]] = float(value)
        elif key == "build":
            out["build"] = float(value)
        elif key.startswith("call"):
            out["calls"].append(float(value))
        elif key.startswith("split"):
            parts = dict(p.split("=", 1) for p in value.split())
            out["splits"].append((float(parts["trace"]), float(parts["contract"])))
        elif key == "answer":
            out["answer"] = [float(t) for t in value.split()]
        elif key == "allmarg-maxdiff":
            out["allmarg_maxdiff"] = float(value)
        elif value == "ok":
            out["status"] = "ok"
        else:
            cm = re.match(r"fail category=(\S+) stage=(\S+)\s*(.*)", value)
            out["status"] = f"fail:{cm.group(1)}" if cm else "fail:error"
            out["error"] = f"{cm.group(2)}: {cm.group(3)}" if cm else value
    return out


# ---------------------------------------------------------------------------
# Running cases
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkContext:
    tool: str
    backend: str
    output_dir: Path
    trials: int
    timeout: int
    warmup: int
    calls: int
    dice_cmd: list[str]
    dtype: str
    gpu: Optional[str]
    mem_limit_gb: Optional[float]
    stop_after_failure: bool
    check_allmarg: bool = False
    pyro_warmup: bool = False
    pal_warmup: str = "same"
    no_marg: bool = False
    _rows_written: int = field(default=0, init=False)
    _failed_suites: set[str] = field(default_factory=set, init=False)

    @property
    def label(self) -> str:
        if self.tool == "dice":
            return self.tool
        suffix = ""
        if self.tool == "pyro" and self.pyro_warmup:
            suffix = "-warm"
        if self.tool == "pal" and self.no_marg:
            suffix += "-nomarg"
        if self.tool == "pal" and self.pal_warmup == "unrelated":
            suffix += "-unrelated"
        return f"{self.tool}-{self.backend}{suffix}"

    @property
    def csv_path(self) -> Path:
        return self.output_dir / f"{self.label}.csv"

    def env(self) -> dict[str, str]:
        env = dict(os.environ)
        # `import pal` resolves to this checkout, and sitecustomize.py (repo root)
        # preloads the CUDA driver library for JAX.
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (str(REPO_ROOT), env.get("PYTHONPATH", "")) if p
        )
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if self.tool == "pal":
            env["JAX_PLATFORMS"] = "cuda,cpu" if self.backend == "xla-gpu" else "cpu"
        if self.tool == "memo":
            env["JAX_PLATFORMS"] = "cuda,cpu" if self.backend == "cuda" else "cpu"
        if self.tool == "pyro":
            env["PYTHONPATH"] = os.pathsep.join((str(POPL_ROOT / "pyro"), env["PYTHONPATH"]))
            env["JAX_PLATFORMS"] = "cpu"
        if self.gpu is not None:
            # CUDA numbers devices fastest-first unless told otherwise; PCI order makes
            # --gpu mean the same card as nvidia-smi's index.
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = self.gpu
        return env

    @property
    def uses_gpu(self) -> bool:
        return self.backend in ("xla-gpu", "cuda")

    def gpu_name(self) -> str:
        """The selected card's name, so a row records which physical GPU it ran on."""
        if self.gpu is None:
            return "?"
        out = subprocess.run(["nvidia-smi", "-i", self.gpu, "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True)
        return out.stdout.strip() or "?"

    def pal_args(self) -> list[str]:
        args = ["--dtype", self.dtype, "--print-pal-compilation-time", "--print-device"]
        if self.backend == "numpy":
            args.append("--numpy")
        if self.no_marg:
            args.append("--no-lva")
        return args

    def _limit_memory(self):
        if self.mem_limit_gb is None or self.uses_gpu:
            return None  # CUDA reserves far more address space than it uses

        limit = int(self.mem_limit_gb * 2**30)

        def apply():
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        return apply

    def run_case(self, *, suite: str, case_id: str, generator_argv: list[str],
                 case_params: dict[str, Any], sweep: bool) -> dict[str, Any]:
        logger.info("[%s] %s :: %s", suite, case_id, self.label)
        base = {"suite": suite, "case_id": case_id, "tool": self.tool, "backend": self.backend,
                **case_params,
                "expected_status": expected_status(suite, case_id, self.tool, self.label)}
        if sweep and self.stop_after_failure and suite in self._failed_suites:
            return self._record({**base, "status": "skipped",
                                 "error_message": "a smaller size already failed"})

        sources = self.output_dir / "sources" / self.label
        sources.mkdir(parents=True, exist_ok=True)
        ext = {"dice": "dice", "memo": "args", "bayestensor": "dice"}.get(self.tool, "py")
        raw = None
        source_path = sources / f"{suite}_{case_id}.{ext}"
        try:
            if self.tool == "memo":
                # memo's program takes the size as an argument: record the command instead.
                source_path.write_text(shlex.join(generator_argv) + "\n")
            else:
                logger.debug("  $ %s", shlex.join(generator_argv))
                gen = subprocess.run(generator_argv, capture_output=True, text=True,
                                     timeout=self.timeout, cwd=POPL_ROOT, check=True)
                text = raw = gen.stdout
                if self.tool == "pal":
                    text = instrument_pal_source(text, self.warmup, self.calls,
                                                 unrelated=self.pal_warmup == "unrelated")
                source_path.write_text(text)
        except subprocess.CalledProcessError as exc:
            return self._fail(suite, sweep, {**base, "status": "gen_failed",
                                             "error_message": exc.stderr.strip()[-300:]})
        except subprocess.TimeoutExpired:
            return self._fail(suite, sweep, {**base, "status": "gen_timeout",
                                             "error_message": f"generator timed out after {self.timeout}s"})
        except (SyntaxError, ValueError) as exc:
            return self._fail(suite, sweep, {**base, "status": "instrument_failed",
                                             "error_message": str(exc)})

        if self.tool == "pal":
            command = [sys.executable, str(source_path), *self.pal_args()]
        elif self.tool == "pyro":
            command = [sys.executable, str(source_path), "--device", self.backend,
                       "--repeats", str(self.calls)]
            if self.check_allmarg:
                command.append("--check-allmarg")
            if self.pyro_warmup:
                command.append("--warmup")
        elif self.tool == "memo":
            command = [*generator_argv, "--calls", str(self.calls)]
        elif self.tool == "bayestensor":
            command = [sys.executable, str(POPL_ROOT / "bayestensor" / "bt_runtime.py"), str(source_path),
                       "--calls", str(self.calls)]
        else:
            command = [*self.dice_cmd, "-time-phases", str(source_path)]

        per_trial: dict[str, list[float]] = {}
        hot: list[float] = []
        hot_split: list[tuple[float, float]] = []
        hot_cached: list[float] = []
        program_bytes = largest_cells = None
        static_peak = None
        if self.tool == "pal" and suite in GRID_SUITES:
            static_peak = self._pal_static_peak(sources / f"{suite}_{case_id}.static.py", raw)
        memory: dict[str, list[float]] = {}
        answer = None
        mass = None
        dtype = device = versions = allmarg = None
        status, error = "ok", None

        for trial in range(1, self.trials + 1):
            logger.debug("  trial %d/%d: $ %s", trial, self.trials, shlex.join(command))
            try:
                started = time.perf_counter()
                done = subprocess.run(command, capture_output=True, text=True, timeout=self.timeout,
                                      cwd=POPL_ROOT, env=self.env(), preexec_fn=self._limit_memory())
                elapsed = time.perf_counter() - started
            except subprocess.TimeoutExpired as exc:
                status, error = "timeout", f"timed out after {self.timeout}s"
                if self.tool == "dice":
                    # Dice prints its compile time as soon as it has built its BDDs, so a run
                    # that times out during inference still says how long compiling took.
                    partial = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                    if "compile" in (phases := parse_dice_phases(partial)):
                        per_trial.setdefault("compile_s", []).append(phases["compile"])
                        error += f", in inference (compiled in {phases['compile']:.3g}s)"
                break
            for line in done.stdout.splitlines():
                logger.debug("  | %s", line)
            for line in done.stderr.splitlines():
                logger.debug("  ! %s", line)
            if done.returncode != 0:
                status = "oom" if out_of_memory(done.returncode, done.stderr or "") else "crash"
                tail = (done.stderr or done.stdout).strip().splitlines()
                error = f"exit {done.returncode}: {tail[-1][:300] if tail else ''}"
                break
            per_trial.setdefault("process_s", []).append(elapsed)

            if self.tool == "pal":
                out = parse_pal_output(done.stdout)
                runs, compiles = out["runs"], out["compiles"]
                if len(runs) != self.warmup + self.calls or len(compiles) != 2 or out["answer"] is None:
                    status = "crash"
                    error = f"unexpected output: {len(runs)} runs, {len(compiles)} compiles"
                    break
                w = self.warmup
                timings = {"compile_s": compiles[-1], "first_call_s": runs[w],
                           "first_query_s": compiles[-1] + runs[w]}
                if w and self.pal_warmup == "same":
                    # The warm-up is the model itself, compiled and called first in the process.
                    timings.update(cold_compile_s=compiles[0], cold_call_s=runs[0],
                                   cold_s=compiles[0] + runs[0])
                if out["import"] is not None:
                    timings["import_s"] = out["import"]
                    if "cold_s" in timings:
                        timings["e2e_cold_s"] = out["import"] + timings["cold_s"]
                for k, v in timings.items():
                    if v is not None:
                        per_trial.setdefault(k, []).append(v)
                for k in ("peak_rss", "peak_inf_rss", "peak_gpu"):
                    if out[k] is not None:
                        memory.setdefault(k, []).append(out[k])
                hot += runs[w + 1:]
                answer, mass = _normalize(out["answer"])
                dtype = out["dtype"]
                device = device or out["device"]
            elif self.tool == "pyro":
                out = parse_pyro_output(done.stdout)
                if out["status"] is None:
                    status = "crash"
                    tail = (done.stderr or done.stdout).strip().splitlines()
                    error = f"no status line: {tail[-1][:300] if tail else ''}"
                    break
                if out["status"] != "ok":
                    status, error = out["status"], out["error"]
                    break
                calls = out["calls"]
                if len(calls) != self.calls or out["answer"] is None:
                    status, error = "crash", f"unexpected output: {len(calls)} calls"
                    break
                prefix = ("compile_s", "first_call_s", "first_query_s") if self.pyro_warmup else \
                    ("cold_compile_s", "cold_call_s", "cold_s")
                timings = dict(zip(prefix, (out["build"], calls[0], out["build"] + calls[0])))
                if out["import"] is not None:
                    timings["import_s"] = out["import"]
                    if not self.pyro_warmup:
                        timings["e2e_cold_s"] = out["import"] + timings["cold_s"]
                if out["warmup"] is not None:
                    timings["warmup_s"] = out["warmup"]
                if out["splits"]:
                    timings["first_trace_s"], timings["first_contract_s"] = out["splits"][0]
                    hot_split += out["splits"][1:]
                for k, v in timings.items():
                    per_trial.setdefault(k, []).append(v)
                for k in ("peak_rss", "peak_gpu", "largest"):
                    if out[k] is not None:
                        memory.setdefault(k, []).append(out[k])
                hot += calls[1:]
                answer, mass = _normalize(out["answer"])
                dtype = "float64"
                env_fields = dict(f.split("=", 1) for f in (out["env"] or "").split() if "=" in f)
                device = env_fields.get("device")
                versions = f"torch={env_fields.get('torch')} pyro={env_fields.get('pyro')}"
                if out["allmarg_maxdiff"] is not None:
                    allmarg = max(allmarg or 0.0, out["allmarg_maxdiff"])
            elif self.tool == "memo":
                out = parse_memo_output(done.stdout)
                runs = out["runs"]
                if len(runs) != self.calls or out["answer"] is None:
                    status, error = "crash", f"unexpected output: {len(runs)} runs"
                    break
                for k in ("cold_call_s", "cold_s"):
                    per_trial.setdefault(k, []).append(runs[0])
                hot += runs[1:]
                answer, mass = _normalize(out["answer"])
                dtype = out["dtype"]
                device = device or out["device"]
            elif self.tool == "bayestensor":
                out = parse_bt_output(done.stdout)
                calls, cached = out["calls"], out["cached"]
                if len(calls) != self.calls or len(cached) not in (0, self.calls) or out["answer"] is None:
                    status, error = "crash", f"unexpected output: {len(calls)} calls, {len(cached)} cached"
                    break
                timings = {"compile_s": out["compile"], "parse_s": out["parse"], "first_call_s": calls[0],
                           "first_query_s": out["compile"] + out["parse"] + calls[0]}
                if out["plan"] is not None:
                    timings["plan_s"] = out["plan"]
                program_bytes, largest_cells = out["program_bytes"], out["largest_table_cells"]
                for k, v in timings.items():
                    per_trial.setdefault(k, []).append(v)
                memory.setdefault("peak_inf_rss", []).append(out["peak_inf_rss"])
                hot += calls[1:]
                hot_cached += cached
                answer, mass = _normalize(out["answer"])
                dtype = out["dtype"]
                device = "cpu"
                versions = out["env"]
            else:
                dist = parse_dice_output(done.stdout)
                if dist is None:
                    status, error = "crash", "no Joint Distribution table in Dice's output"
                    break
                phases = parse_dice_phases(done.stderr)
                if set(phases) != {"compile", "inference"}:
                    status, error = "crash", "no POPL-DICE phase times (is this Dice patched for -time-phases?)"
                    break
                per_trial.setdefault("compile_s", []).append(phases["compile"])
                per_trial.setdefault("first_call_s", []).append(phases["inference"])
                per_trial.setdefault("first_query_s", []).append(phases["compile"] + phases["inference"])
                answer, mass = _normalize(dist)
                device = "cpu"

        if self.tool == "pal" and status == "ok" and suite in MICROBENCH_SUITES:
            program_bytes = self._pal_program_bytes(sources / f"{suite}_{case_id}.raw.py", raw)
        row = {**base, "status": status, "error_message": error, "trials": len(per_trial.get("process_s", []))}
        for key in TRIAL_COLUMNS:
            stem = key.removesuffix("_s")
            row[key], row[stem + "_std"], row[stem + "_median_s"] = _mean_std_median(per_trial.get(key, []))
        row["repeated_s"], row["repeated_std"], row["repeated_median_s"] = _mean_std_median(hot)
        row["repeated_min_s"] = min(hot) if hot else None
        row["repeated_cached_s"], row["repeated_cached_std"], row["repeated_cached_median_s"] = \
            _mean_std_median(hot_cached)
        if hot_split:
            row["repeated_trace_s"] = statistics.mean(t for t, _ in hot_split)
            row["repeated_contract_s"] = statistics.mean(c for _, c in hot_split)
        row["answer"] = _format_vector(answer) if answer is not None else None
        row["answer_mass"] = mass
        row["dtype"] = dtype
        row["versions"] = versions
        row["allmarg_maxdiff"] = allmarg
        for k, col in (("peak_rss", "peak_rss_bytes"), ("peak_inf_rss", "peak_inference_rss_bytes"),
                       ("peak_gpu", "peak_gpu_bytes"),
                       ("largest", "static_peak_bytes")):
            row[col] = int(statistics.median(memory[k])) if memory.get(k) else None
        if static_peak is not None:
            row["static_peak_bytes"] = static_peak
        row["program_bytes"], row["largest_table_cells"] = program_bytes, largest_cells
        row["device"] = f"{device} [{self.gpu_name()}]" if (device and self.uses_gpu) else device
        if status != "ok":
            return self._fail(suite, sweep, row)
        return self._record(row)

    def _pal_program_bytes(self, path: Path, source: str) -> Optional[int]:
        """The size of PAL's compiled program for ``source``, from a separate, untimed run
        with --print-compiled (which formats the program with ruff while compiling)."""
        path.write_text(source)
        try:
            done = subprocess.run([sys.executable, str(path), *self.pal_args(), "--print-compiled"],
                                  capture_output=True, text=True, timeout=self.timeout, cwd=POPL_ROOT,
                                  env=self.env(), preexec_fn=self._limit_memory())
        except subprocess.TimeoutExpired:
            return None
        return pal_program_bytes(done.stdout)

    def _pal_static_peak(self, path: Path, source: str) -> Optional[int]:
        """PAL's static estimate of the largest array ``source`` allocates, in bytes, from a
        separate, untimed compile that does not run the model."""
        path.write_text(static_probe_source(source))
        try:
            done = subprocess.run([sys.executable, str(path), *self.pal_args(), "--print-static-ndim-peak"],
                                  capture_output=True, text=True, timeout=self.timeout, cwd=POPL_ROOT,
                                  env={**self.env(), "JAX_PLATFORMS": "cpu"}, preexec_fn=self._limit_memory())
        except subprocess.TimeoutExpired:
            return None
        return next((int(m.group(1)) for line in done.stdout.splitlines()
                     if (m := PAL_STATIC_PEAK_RE.match(line))), None)

    def _fail(self, suite: str, sweep: bool, row: dict[str, Any]) -> dict[str, Any]:
        logger.error("  %s: %s", row["status"], row.get("error_message"))
        if sweep:
            self._failed_suites.add(suite)
        return self._record(row)

    COLUMNS = (
        "suite", "case_id", "tool", "backend", "L", "nodes", "mode", "p", "network",
        "status", "expected_status", "error_message", "trials",
        *(c for key in TRIAL_COLUMNS
          for c in (key, key.removesuffix("_s") + "_std", key.removesuffix("_s") + "_median_s")),
        "repeated_s", "repeated_std", "repeated_median_s", "repeated_min_s",
        "repeated_trace_s", "repeated_contract_s",
        "repeated_cached_s", "repeated_cached_std", "repeated_cached_median_s",
        "program_bytes", "largest_table_cells",
        "peak_rss_bytes", "peak_inference_rss_bytes", "peak_gpu_bytes", "static_peak_bytes",
        "answer", "answer_mass", "dtype", "device", "versions", "allmarg_maxdiff",
    )

    def _record(self, row: dict[str, Any]) -> dict[str, Any]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        mode = "w" if self._rows_written == 0 else "a"
        with self.csv_path.open(mode, newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.COLUMNS, extrasaction="raise")
            if self._rows_written == 0:
                writer.writeheader()
            writer.writerow({k: row.get(k) for k in self.COLUMNS})
        self._rows_written += 1
        parts = [f"  => {row['status']}"]
        for key in ("cold_s", "first_query_s", "repeated_s", "process_s"):
            if row.get(key) is not None:
                parts.append(f"{key}={row[key]:.4g}")
        logger.info("%s", "  ".join(parts))
        return row


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@click.group(chain=True)
@click.option("--tool", required=True, type=click.Choice(sorted(BACKENDS)))
@click.option("--backend", default=None,
              help="pal: xla-cpu | xla-gpu | numpy (default numpy); dice: native; "
                   "pyro, memo: cpu | cuda (default cpu)")
@click.option("--output-dir", required=True, type=click.Path(path_type=Path))
@click.option("--trials", default=5, type=int, help="fresh processes per case")
@click.option("--timeout", default=600, type=int, help="per-process timeout (seconds)")
@click.option("--warmup", default=1, type=int, help="PAL: warm-up compile+calls before the measured model")
@click.option("--calls", default=5, type=int,
              help="PAL, memo: calls of the measured model; Pyro: marginal computations")
@click.option("--dice-cmd", default="dice",
              help="Dice invocation; -time-phases and the source path are appended")
@click.option("--dtype", default="float64", type=click.Choice(["float32", "float64"]))
@click.option("--gpu", default=None,
              help="GPU for the benchmarked processes, as nvidia-smi numbers it")
@click.option("--mem-limit-gb", default=None, type=float,
              help="address-space limit for CPU runs (not applied to GPU runs)")
@click.option("--stop-after-failure/--no-stop-after-failure", default=True,
              help="in a size sweep, skip the sizes after the first failure")
@click.option("--pal-warmup", default="same", type=click.Choice(["same", "unrelated"]),
              help="pal: warm up on a copy of the measured model, or on pal_warmup.py's program")
@click.option("--no-marg", is_flag=True,
              help="pal: eager marginalization off (--no-lva)")
@click.option("--pyro-warmup", is_flag=True,
              help="pyro: answer a small unrelated model's query before the measured model's")
@click.option("--check-allmarg", is_flag=True,
              help="pyro: cross-check each answer against compute_marginals (untimed)")
@click.pass_context
def cli(ctx, tool, backend, output_dir, trials, timeout, warmup, calls, dice_cmd, dtype, gpu,
        mem_limit_gb, stop_after_failure, pal_warmup, no_marg, pyro_warmup, check_allmarg):
    backend = backend or {"pal": "numpy", "dice": "native", "pyro": "cpu", "memo": "cpu",
                          "bayestensor": "cpu"}[tool]
    if backend not in BACKENDS[tool]:
        raise click.UsageError(f"--tool {tool} supports backends {BACKENDS[tool]}, got {backend}")
    if no_marg and tool != "pal":
        raise click.UsageError("--no-marg applies to --tool pal only")
    if calls < 1:
        raise click.UsageError("--calls must be at least 1")
    ctx.obj = BenchmarkContext(
        tool=tool, backend=backend, output_dir=output_dir.resolve(), trials=trials,
        timeout=timeout, warmup=warmup, calls=calls, dice_cmd=shlex.split(dice_cmd),
        dtype=dtype, gpu=gpu, mem_limit_gb=mem_limit_gb, stop_after_failure=stop_after_failure,
        check_allmarg=check_allmarg, pyro_warmup=pyro_warmup, pal_warmup=pal_warmup,
        no_marg=no_marg,
    )
    _setup_logging(ctx.obj.output_dir / f"{ctx.obj.label}.log")
    logger.info("$ %s", shlex.join(sys.argv))
    if tool == "dice":
        logger.info("dice command: %s", shlex.join(ctx.obj.dice_cmd))


def _generator(suite_dir: str, tool: str, name: str = "gen_{tool}.py") -> list[str]:
    """The command that writes ``tool``'s programs."""
    path = POPL_ROOT / suite_dir / name.format(tool=tool)
    if not path.exists():
        raise click.UsageError(f"--tool {tool} has no programs for {suite_dir}")
    return [sys.executable, str(path)]


def _markov_suite(ctx, suite: str, lengths: str) -> None:
    bc: BenchmarkContext = ctx.obj
    if bc.tool == "memo" and suite != "dicefig1":
        raise click.UsageError("memo runs on the dicefig1 suite only")
    for L in _parse_int_list(lengths):
        if bc.tool == "memo":
            argv = [sys.executable, str(POPL_ROOT / "dicefig1" / "memo_dicefig1.py"), "--n", str(L)]
        else:
            argv = [*_generator(suite, bc.tool), "--len", str(L)]
        bc.run_case(suite=suite, case_id=f"l{L}", sweep=True, generator_argv=argv,
                    case_params={"L": L})


@cli.command("caesar")
@click.option("-L", "lengths", default="1,2,5,10,25,50,100")
@click.pass_context
def caesar_cmd(ctx, lengths):
    _markov_suite(ctx, "caesar", lengths)


@cli.command("diamond")
@click.option("-L", "lengths", default="1,2,5,10,25,50,100")
@click.pass_context
def diamond_cmd(ctx, lengths):
    _markov_suite(ctx, "diamond", lengths)


@cli.command("dicefig1")
@click.option("-L", "lengths", default="10,100,1000")
@click.pass_context
def dicefig1_cmd(ctx, lengths):
    _markov_suite(ctx, "dicefig1", lengths)


@cli.command("ladder")
@click.option("-L", "lengths", default="1,2,5,10,25,50,100")
@click.pass_context
def ladder_cmd(ctx, lengths):
    _markov_suite(ctx, "ladder", lengths)


@cli.command("casino")
@click.option("-L", "lengths", default="1,2,5,10,25,50,100", help="the number of observed rolls")
@click.pass_context
def casino_cmd(ctx, lengths):
    """The paper's Section 2 example, on the first L of casino/rolls.py's simulated rolls."""
    _markov_suite(ctx, "casino", lengths)


@cli.command("slam")
@click.option("-L", "lengths", default="1,2,5,10,25,50,100", help="the number of sensor readings")
@click.pass_context
def slam_cmd(ctx, lengths):
    """SLAM in a corridor (examples/slam.py, on slam/readings.py's corridor), on the first L
    of slam/readings.py's simulated readings."""
    _markov_suite(ctx, "slam", lengths)


@cli.command("bayes")
@click.option("--networks", default="cancer,survey,alarm,insurance,hepar2,pigs,water,munin,andes,link,diabetes,hailfinder")
@click.pass_context
def bayes_cmd(ctx, networks):
    """Bayesian networks, each queried at networks.NODE_IDS[name]. PAL runs on NumPy only."""
    bc: BenchmarkContext = ctx.obj
    if bc.tool == "pal" and bc.backend != "numpy":
        raise click.UsageError("the bayes suite runs PAL on the numpy backend only")
    for name in (n.strip() for n in networks.split(",") if n.strip()):
        bif = POPL_ROOT / "bayesian_networks" / "bif" / f"{name}.bif"
        bc.run_case(suite="bayes", case_id=name, sweep=False,
                    generator_argv=[*_generator("bayesian_networks", bc.tool), "--bif", str(bif)],
                    case_params={"network": name})


@cli.command("grid-link")
@click.option("-L", "sizes", default="1,2,4,8,16", help="grid sizes (n = m = L)")
@click.option("--mode", default="3-flow", type=click.Choice(["3-flow", "2-flow"]))
@click.option("-p", "prob", default=0.5, type=float)
@click.pass_context
def grid_link_cmd(ctx, sizes, mode, prob):
    bc: BenchmarkContext = ctx.obj
    gen = _generator("grid_networks", bc.tool, "gen_{tool}_link_failure.py")
    for L in _parse_int_list(sizes):
        bc.run_case(suite="grid-link", case_id=f"l{L}", sweep=True,
                    generator_argv=[*gen, "--mode", mode, "--n", str(L), "--m", str(L), "--p", str(prob)],
                    case_params={"L": L, "nodes": L * L, "mode": mode, "p": prob})


@cli.command("grid-router")
@click.option("-L", "sizes", default="1,2,4,8,16", help="grid sizes (n = m = L)")
@click.option("--p-init", default=0.5, type=float)
@click.option("--p-edge", default=(0.51, 0.52), type=(float, float))
@click.option("--p-inner", default=(0.53, 0.54, 0.55, 0.56), type=(float, float, float, float))
@click.pass_context
def grid_router_cmd(ctx, sizes, p_init, p_edge, p_inner):
    bc: BenchmarkContext = ctx.obj
    gen = _generator("grid_networks", bc.tool, "gen_{tool}_router_failure.py")
    for L in _parse_int_list(sizes):
        argv = [*gen, "--n", str(L), "--m", str(L), "--p-init", str(p_init),
                "--p-edge", *map(str, p_edge), "--p-inner", *map(str, p_inner)]
        bc.run_case(suite="grid-router", case_id=f"l{L}", sweep=True,
                    generator_argv=argv, case_params={"L": L, "nodes": L * L})


def _microbench(ctx, suite: str, sizes: str) -> None:
    bc: BenchmarkContext = ctx.obj
    gen = _generator(f"microbench/{suite.replace('-', '_')}", bc.tool)
    for n in _parse_int_list(sizes):
        bc.run_case(suite=suite, case_id=f"n{n}", sweep=True, generator_argv=[*gen, "--n", str(n)],
                    case_params={"L": n})


@cli.command("value-expansion")
@click.option("-N", "sizes", default="2,4,8,16,32,64", help="domain sizes of the expanded variable")
@click.pass_context
def value_expansion_cmd(ctx, sizes):
    """§11: a branch that returns a variable of N values (BayesTensor's value expansion)."""
    _microbench(ctx, "value-expansion", sizes)


@cli.command("unbalanced")
@click.option("-N", "sizes", default="2,3,4,5,6,7,8", help="nesting depths")
@click.pass_context
def unbalanced_cmd(ctx, sizes):
    """§11: an unbalanced chain of N nested conditionals (BayesTensor's flattening)."""
    _microbench(ctx, "unbalanced", sizes)


@cli.command("nested-observe")
@click.option("-N", "sizes", default="2,3,4,5,6,7,8", help="nesting depths")
@click.pass_context
def nested_observe_cmd(ctx, sizes):
    """§11: an observation N nested conditionals deep (BayesTensor's observe hoisting)."""
    _microbench(ctx, "nested-observe", sizes)


if __name__ == "__main__":
    cli()
