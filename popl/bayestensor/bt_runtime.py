"""Run one BayesTensor program (exact mode) and time each phase, for bench.py.

    python bt_runtime.py PROGRAM.dice [--calls N]

BayesTensor is Pan and Shaikhha's compiler as released (doi:10.5281/zenodo.23407840), whose
programs contract with ``np.einsum``; programs that call ``opt_einsum.contract`` run too. Its
build must include the timing runner ``TimeCompile.scala`` (in this directory, package
``bayestensor.driver``), which changes no compiler code.
``BAYESTENSOR_HOME`` is the build, ``BAYESTENSOR_CLASSPATH`` its run classpath (the dev
shell sets both from ``nix/bayestensor.nix``) and ``BAYESTENSOR_JVM_HEAP`` the JVM's heap
(default 8g); ``java`` must be on the path. The program is compiled in exact mode
(``Driver.compile(program, linear = false)``).

Phases, printed as ``POPL-BT <key>: <value>`` lines:

    compile        the Scala compiler on PROGRAM, in a JVM that has first compiled an
                   unrelated program (``progs/dice/grass.dice``): excludes the JVM's start
                   and the compiler's warm-up, as PAL's times exclude Python's
    parse          Python's parse and compile of the generated source, whose tables are
                   literals
    program-bytes  the generated program's size
    largest-table-cells   the number of entries of its largest table
    call i         executing the program: building its tables, planning the contraction
                   (opt_einsum.contract plans on every call; np.einsum does not plan) and
                   contracting; call 0 is the first query, the others repeat it as the
                   program is written
    plan           opt_einsum's planning of the program's contraction, alone
    cached i       the contraction with its tables built and its plan made
                   (opt_einsum.contract_expression): the repeated query of a compiled
                   program; for opt_einsum programs only
    peak-inference-rss-bytes   the growth of the resident set over the first call
    dtype          the dtype of every table and of the answer (one value if they agree)
    answer         the query's distribution, normalized by bench.py

Before any of it, a small unrelated contraction warms up NumPy and opt_einsum.
"""

import argparse
import ast
import ctypes
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def status_bytes(key: str) -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(key + ":"):
                return int(line.split()[1]) * 1024
    return 0


def reset_rss() -> int:
    """Return freed memory to the system and reset the resident high-water mark."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        pass
    return status_bytes("VmRSS")


def emit(key: str, value) -> None:
    print(f"POPL-BT {key}: {value}", flush=True)


def compile_program(dice: Path, output: Path) -> float:
    home = Path(os.environ["BAYESTENSOR_HOME"])
    done = subprocess.run(
        ["java", "-Xss1g", f"-Xmx{os.environ.get('BAYESTENSOR_JVM_HEAP', '8g')}",
         "-cp", os.environ["BAYESTENSOR_CLASSPATH"],
         "bayestensor.driver.TimeCompile", str(home / "progs/dice/grass.dice"), str(dice), str(output)],
        capture_output=True, text=True, check=True)
    for line in done.stdout.splitlines():
        if line.startswith("BAYESTENSOR compile:"):
            return float(line.split(":", 1)[1])
    raise RuntimeError(f"no compile time in the compiler's output: {done.stdout[-300:]}")


def contraction(tree: ast.Module) -> ast.Call:
    """The program's one contraction: opt_einsum.contract or np.einsum."""
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and ast.unparse(node.func) in ("opt_einsum.contract", "np.einsum")]
    if len(calls) != 1:
        raise RuntimeError(f"expected one contraction, found {len(calls)}")
    return calls[0]


def table_cells(tree: ast.Module) -> list[int]:
    """The number of entries of each table the program writes as a literal."""
    return [len(node.args[0].elts) for node in ast.walk(tree)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "np.array"
            and node.args and isinstance(node.args[0], ast.List)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("program", type=Path)
    ap.add_argument("--calls", type=int, default=5)
    args = ap.parse_args()

    import numpy as np
    import opt_einsum

    java = subprocess.run(["java", "-version"], capture_output=True, text=True).stderr.split()[2].strip('"')
    emit("env", f"numpy={np.__version__} opt_einsum={opt_einsum.__version__} java={java}")
    rng = np.random.default_rng(0)
    opt_einsum.contract("ab,bc,cd->d", *(rng.random((3, 3)) for _ in range(3)))

    with tempfile.TemporaryDirectory() as tmp:
        generated = Path(tmp) / "program.py"
        emit("compile", f"{compile_program(args.program.resolve(), generated):.10f}")
        source = generated.read_text(encoding="utf-8")

    emit("program-bytes", len(source.encode("utf-8")))
    t0 = time.perf_counter()
    tree = ast.parse(source)
    result = tree.body.pop()
    body = compile(tree, "program", "exec")
    expr = compile(ast.Expression(result.value), "program", "eval")
    emit("parse", f"{time.perf_counter() - t0:.10f}")
    emit("largest-table-cells", max(table_cells(tree), default=0))

    def run():
        env = {"np": np, "opt_einsum": opt_einsum}
        exec(body, env)
        return env, eval(expr, env)

    base = reset_rss()
    t0 = time.perf_counter()
    env, answer = run()
    emit("call 0", f"{time.perf_counter() - t0:.10f}")
    emit("peak-inference-rss-bytes", max(0, status_bytes("VmHWM") - base))
    for i in range(1, args.calls):
        t0 = time.perf_counter()
        _, again = run()
        emit(f"call {i}", f"{time.perf_counter() - t0:.10f}")
        assert np.array_equal(again, answer)

    call = contraction(tree)
    if ast.unparse(call.func) == "opt_einsum.contract":
        equation = ast.literal_eval(call.args[0])
        operands = [eval(compile(ast.Expression(arg), "operand", "eval"), env) for arg in call.args[1:]]
        t0 = time.perf_counter()
        planned = opt_einsum.contract_expression(equation, *(op.shape for op in operands))
        emit("plan", f"{time.perf_counter() - t0:.10f}")
        for i in range(args.calls):
            t0 = time.perf_counter()
            cached = planned(*operands)
            emit(f"cached {i}", f"{time.perf_counter() - t0:.10f}")
        if not np.allclose(cached, answer, rtol=1e-12, atol=0):
            raise RuntimeError("the cached contraction's answer differs from the program's")

    tables = [v for v in env.values() if isinstance(v, np.ndarray)]
    dtypes = sorted({str(v.dtype) for v in tables} | {str(np.asarray(answer).dtype)})
    emit("dtype", " ".join(dtypes))
    emit("answer", " ".join(format(float(v), ".17g") for v in np.asarray(answer, dtype=float).ravel()))


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        # The JVM reports a failure to start on stdout, the compiler its exceptions on stderr:
        # report the exception's line rather than the stack trace below it.
        lines = (exc.stderr.strip() or exc.stdout.strip()).splitlines()
        cause = next((line for line in lines if "Exception" in line or "Error" in line), lines[-1] if lines else "")
        print(f"compiler failed: exit {exc.returncode}: {cause.strip()[:300]}", file=sys.stderr)
        sys.exit(1)
