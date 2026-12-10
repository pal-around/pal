"""bench.py's source instrumentation and output parsers, and the generators it drives."""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import bench
from bench import (POPL_ROOT, REPO_ROOT, instrument_pal_source, pal_program_bytes, parse_bt_output,
                   parse_dice_output, parse_dice_phases, parse_pal_output)

PY = sys.executable


def _env():
    env = dict(os.environ, JAX_PLATFORMS="cpu", PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO_ROOT), env.get("PYTHONPATH", "")) if p)
    return env


def _generate(argv: list[str]) -> str:
    return subprocess.run([PY, *argv], cwd=POPL_ROOT, capture_output=True, text=True, check=True).stdout


GRID_ROUTER = ["--p-init", "0.4", "--p-edge", "0.51", "0.52", "--p-inner", "0.53", "0.54", "0.55", "0.56"]
PAL_PROGRAMS = {
    "caesar": ["caesar/gen_pal.py", "--len", "2"],
    "diamond": ["diamond/gen_pal.py", "--len", "2"],
    "dicefig1": ["dicefig1/gen_pal.py", "--len", "2"],
    "ladder": ["ladder/gen_pal.py", "--len", "2"],
    "casino": ["casino/gen_pal.py", "--len", "2"],
    "slam": ["slam/gen_pal.py", "--len", "2"],
    "grid-link": ["grid_networks/gen_pal_link_failure.py", "--mode", "3-flow", "--n", "2", "--m", "2", "--p", "0.3"],
    "grid-router": ["grid_networks/gen_pal_router_failure.py", "--n", "2", "--m", "2", *GRID_ROUTER],
    "bayes": ["bayesian_networks/gen_pal.py", "--bif", "bayesian_networks/bif/cancer.bif"],
}


# ---------------------------------------------------------------------------
# Instrumentation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(PAL_PROGRAMS))
def test_instrumented_programs_run(name, tmp_path):
    source = instrument_pal_source(_generate(PAL_PROGRAMS[name]), warmup=1, calls=3)
    path = tmp_path / "program.py"
    path.write_text(source)
    done = subprocess.run([PY, str(path), "--numpy", "--print-pal-compilation-time"],
                          capture_output=True, text=True, env=_env(), timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    out = parse_pal_output(done.stdout)
    assert len(out["runs"]) == 4
    assert len(out["compiles"]) == 2
    assert out["answer"] and abs(sum(out["answer"])) > 0
    assert out["dtype"] == "float64"


def test_instrumentation_orders_warmup_before_the_measured_model():
    source = instrument_pal_source(_generate(PAL_PROGRAMS["dicefig1"]), warmup=2, calls=3)
    lines = source.splitlines()
    warm_def = next(i for i, ln in enumerate(lines) if ln.startswith("def dicefig1_warmup"))
    real_def = next(i for i, ln in enumerate(lines) if ln.startswith("def dicefig1("))
    warm_calls = [i for i, ln in enumerate(lines) if ln == "time_execution(dicefig1_warmup)"]
    real_calls = [i for i, ln in enumerate(lines) if ln == "_popl_ret = time_execution(dicefig1)"]
    assert len(warm_calls) == 2 and len(real_calls) == 3
    assert warm_def < max(warm_calls) < real_def < min(real_calls)
    assert "time_execution(dicefig1)" not in lines  # the generator's own calls are gone
    assert source.index("POPL-PAL answer") > max(real_calls)


def test_instrumentation_keeps_call_arguments():
    source = (
        "from pal import pal, parse_command_line_arguments, time_execution, Bool\n"
        "@pal(**parse_command_line_arguments())\n"
        "def f(n):\n"
        "    x: Bool = sample([0.5, 0.5])\n"
        "    return x\n"
        "time_execution(f, 7)\n"
    )
    out = instrument_pal_source(source, warmup=1, calls=1)
    assert "time_execution(f_warmup, 7)" in out and "time_execution(f, 7)" in out
    # The unrelated warm-up program takes no arguments.
    out = instrument_pal_source(source, warmup=1, calls=1, unrelated=True)
    assert "time_execution(unrelated_warmup)" in out and "time_execution(f, 7)" in out


def test_instrumentation_rejects_unexpected_shapes():
    with pytest.raises(ValueError):
        instrument_pal_source("x = 1\n", warmup=1, calls=1)


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

def test_parse_pal_output():
    out = parse_pal_output(
        "PAL compilation time: 0.5\nRun 1: 1.25\nDevice: numpy (CPU)\nPAL compilation time: 0.25\n"
        "Run 2: 0.5\nRun 3: 0.125\nPOPL-PAL dtype: float64\nPOPL-PAL answer: 0.25 0.75\n"
    )
    assert out == {"runs": [1.25, 0.5, 0.125], "compiles": [0.5, 0.25], "answer": [0.25, 0.75],
                   "dtype": "float64", "device": "numpy (CPU)", "import": None, "peak_rss": None,
                   "peak_inf_rss": None, "peak_gpu": None}


def test_parse_memo_output():
    out = bench.parse_memo_output(
        "Run 1: 1.5\nRun 2: 0.25\nDevice: {CpuDevice(id=0)}\nPOPL-MEMO dtype: float64\n"
        "POPL-MEMO answer: 0.375 0.625\n"
    )
    assert out == {"runs": [1.5, 0.25], "answer": [0.375, 0.625], "dtype": "float64",
                   "device": "{CpuDevice(id=0)}"}


def _dicefig1_last(n: int) -> list[float]:
    """The distribution of dicefig1's last variable after n steps, by hand."""
    p = [0.9, 0.1]
    for _ in range(n):
        p = [p[0] * 0.6 + p[1] * 0.7, p[0] * 0.4 + p[1] * 0.3]
    return p


@pytest.mark.skipif(importlib.util.find_spec("memo") is None, reason="memo not installed")
def test_memo_dicefig1_runs_and_agrees():
    done = subprocess.run([PY, "dicefig1/memo_dicefig1.py", "--n", "5", "--calls", "3"], cwd=POPL_ROOT,
                          capture_output=True, text=True, env=_env(), timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    out = bench.parse_memo_output(done.stdout)
    assert len(out["runs"]) == 3
    assert out["dtype"] == "float64"
    # nix/memo-float64.patch keeps memo's weights in float64.
    assert out["answer"] == pytest.approx(_dicefig1_last(5), rel=1e-12)


def _casino_posterior(n: int) -> list[float]:
    sys.path.insert(0, str(POPL_ROOT / "casino"))
    import rolls

    return rolls.posterior(rolls.simulate(n))


@pytest.mark.parametrize("n", [10, 200])
def test_casino_pal_program_agrees_with_the_forward_algorithm(n, tmp_path):
    path = tmp_path / "casino.py"
    path.write_text(instrument_pal_source(_generate(["casino/gen_pal.py", "--len", str(n)]), warmup=0, calls=1))
    done = subprocess.run([PY, str(path)], capture_output=True, text=True, env=_env(), timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    answer = parse_pal_output(done.stdout)["answer"]
    assert [a / sum(answer) for a in answer] == pytest.approx(_casino_posterior(n), rel=1e-9)


@pytest.mark.skipif(shutil.which("dice") is None, reason="needs dice")
@pytest.mark.parametrize("n", [10, 200])
def test_casino_dice_program_agrees_with_the_forward_algorithm(n, tmp_path):
    path = tmp_path / "casino.dice"
    path.write_text(_generate(["casino/gen_dice.py", "--len", str(n)]))
    done = subprocess.run(["dice", str(path)], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    # Dice prints 9 decimals.
    assert parse_dice_output(done.stdout) == pytest.approx(_casino_posterior(n), abs=1e-8)


def _slam_posterior(n: int) -> list[float]:
    sys.path.insert(0, str(POPL_ROOT / "slam"))
    import readings

    return readings.posterior(readings.simulate(n))


@pytest.mark.parametrize("n", [10, 100])
def test_slam_pal_program_agrees_with_the_forward_algorithm(n, tmp_path):
    path = tmp_path / "slam.py"
    path.write_text(instrument_pal_source(_generate(["slam/gen_pal.py", "--len", str(n)]), warmup=0, calls=1))
    done = subprocess.run([PY, str(path)], capture_output=True, text=True, env=_env(), timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    answer = parse_pal_output(done.stdout)["answer"]
    assert [a / sum(answer) for a in answer] == pytest.approx(_slam_posterior(n), rel=1e-9, abs=1e-15)


@pytest.mark.skipif(shutil.which("dice") is None, reason="needs dice")
@pytest.mark.parametrize("n", [2])  # Dice takes 9 s at 2 readings and 45 s at 6
def test_slam_dice_program_agrees_with_the_forward_algorithm(n, tmp_path):
    path = tmp_path / "slam.dice"
    path.write_text(_generate(["slam/gen_dice.py", "--len", str(n)]))
    done = subprocess.run(["dice", str(path)], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    # Dice prints 9 decimals; the cells its 4-bit integer can hold beyond the corridor's 10
    # have probability 0.
    dist = parse_dice_output(done.stdout)
    assert dist[10:] == pytest.approx([0.0] * (len(dist) - 10))
    assert dist[:10] == pytest.approx(_slam_posterior(n), abs=1e-8)


def test_memo_runs_dicefig1_only(tmp_path):
    from click.testing import CliRunner

    result = CliRunner().invoke(bench.cli, ["--tool", "memo", "--output-dir", str(tmp_path), "caesar", "-L", "1"])
    assert result.exit_code != 0
    assert "dicefig1 suite only" in result.output


def test_parse_bt_output():
    out = parse_bt_output(
        "POPL-BT env: numpy=2.2.5 opt_einsum=3.4.0 java=11\nPOPL-BT compile: 0.5\nPOPL-BT parse: 0.01\n"
        "POPL-BT call 0: 0.25\nPOPL-BT peak-inference-rss-bytes: 4096\nPOPL-BT call 1: 0.125\n"
        "POPL-BT plan: 0.0625\nPOPL-BT cached 0: 0.03125\nPOPL-BT cached 1: 0.03125\n"
        "POPL-BT dtype: float64\nPOPL-BT answer: 0.25 0.75\n"
    )
    assert out == {"env": "numpy=2.2.5 opt_einsum=3.4.0 java=11", "compile": 0.5, "program_bytes": None,
                   "parse": 0.01, "largest_table_cells": None, "calls": [0.25, 0.125], "plan": 0.0625,
                   "cached": [0.03125, 0.03125], "peak_inf_rss": 4096.0, "dtype": "float64",
                   "answer": [0.25, 0.75]}


def test_parse_bt_output_sizes():
    out = parse_bt_output("POPL-BT program-bytes: 166\nPOPL-BT largest-table-cells: 8\n")
    assert (out["program_bytes"], out["largest_table_cells"]) == (166, 8)


def test_pal_program_bytes():
    stdout = ("==================== Compiled program ====================\ndef f():\n    return 1\n"
              "==========================================================\nRun 1: 0.5\n")
    assert pal_program_bytes(stdout) == len("def f():\n    return 1")
    assert pal_program_bytes("Run 1: 0.5\n") is None


DICE_BOOL = """================[ Joint Distribution ]================
Value\tProbability\t
false\t0.61\t
true\t0.39\t

"""
DICE_INT = """================[ Joint Distribution ]================
Value\tProbability\t
0\t0.5\t
2\t0.5\t

================[ Final compiled BDD size ]================
15
"""


def test_parse_dice_booleans_are_zero_and_one():
    assert parse_dice_output(DICE_BOOL) == [0.61, 0.39]


def test_parse_dice_fills_missing_values_with_zero():
    assert parse_dice_output(DICE_INT) == [0.5, 0.0, 0.5]


def test_parse_dice_without_a_table():
    assert parse_dice_output("Error: something\n") is None


def test_parse_dice_phases():
    stderr = "POPL-DICE compile: 0.014670618\nsome warning\nPOPL-DICE inference: 0.000290582\n"
    assert parse_dice_phases(stderr) == {"compile": 0.014670618, "inference": 0.000290582}
    assert parse_dice_phases("") == {}


def test_bench_keeps_dice_compile_time_when_inference_times_out(tmp_path):
    import csv

    from click.testing import CliRunner

    fake = tmp_path / "fake_dice.sh"  # a Dice that compiles in 0.5 s and then never finishes
    fake.write_text("#!/bin/sh\necho 'POPL-DICE compile: 0.5' >&2\nexec sleep 30\n")
    fake.chmod(0o755)
    result = CliRunner().invoke(bench.cli, ["--tool", "dice", "--dice-cmd", str(fake), "--timeout", "1",
                                            "--output-dir", str(tmp_path / "out"), "dicefig1", "-L", "2"])
    assert result.exit_code == 0, result.output
    [row] = list(csv.DictReader((tmp_path / "out" / "dice.csv").open()))
    assert row["status"] == "timeout"
    assert float(row["compile_s"]) == 0.5
    assert row["first_call_s"] == ""


def _dice_times_phases() -> bool:
    if shutil.which("dice") is None:
        return False
    return "-time-phases" in subprocess.run(["dice", "-help"], capture_output=True, text=True).stdout


@pytest.mark.skipif(not _dice_times_phases(), reason="needs the flake's dice, patched for -time-phases")
def test_bench_splits_dice_into_compile_and_inference(tmp_path):
    import csv

    from click.testing import CliRunner

    result = CliRunner().invoke(bench.cli, ["--tool", "dice", "--trials", "2", "--output-dir", str(tmp_path),
                                            "dicefig1", "-L", "50"])
    assert result.exit_code == 0, result.output
    [row] = list(csv.DictReader((tmp_path / "dice.csv").open()))
    assert row["status"] == "ok"
    compile_s, inference_s = float(row["compile_s"]), float(row["first_call_s"])
    assert float(row["first_query_s"]) == pytest.approx(compile_s + inference_s)
    # Both phases are inside the process, which also starts up.
    assert 0 < compile_s + inference_s < float(row["process_s"])


# ---------------------------------------------------------------------------
# Generators agree on what they compute
# ---------------------------------------------------------------------------

@pytest.mark.skipif(shutil.which("bngen-upstream") is None, reason="the generators need bngen")
@pytest.mark.parametrize("net", ["cancer", "survey", "alarm", "andes"])
def test_bayes_generators_query_the_same_node(net):
    bif = f"bayesian_networks/bif/{net}.bif"
    pal = _generate(["bayesian_networks/gen_pal.py", "--bif", bif])
    dice = _generate(["bayesian_networks/gen_dice.py", "--bif", bif])
    pal_target = [ln.split()[1] for ln in pal.splitlines() if ln.strip().startswith("return ")][0]
    dice_target = dice.strip().splitlines()[-1].strip()
    assert pal_target == dice_target


def test_expected_pal_failures_are_without_eager_marginalization():
    from expected import EXPECTED
    assert EXPECTED and all(who == "pyro" or "-nomarg" in who for (_, _, who) in EXPECTED)


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------

POPL_SOURCES = [p for p in POPL_ROOT.rglob("*") if p.suffix in (".py", ".sh", ".jl") or p.name == "Makefile"]
POPL_SOURCES = [p for p in POPL_SOURCES if "results" not in p.parts and "tests" not in p.parts
                and not any(part.startswith(".") for part in p.relative_to(POPL_ROOT).parts)]


@pytest.mark.parametrize("needle", ["associative_scan", "vectorized_markov", "TraceMarkovEnum",
                                    "sequential_sum_product", "import funsor", "from funsor"])
def test_no_parallel_scan(needle):
    offenders = [str(p) for p in POPL_SOURCES if needle in p.read_text()]
    offenders += [str(p) for p in (REPO_ROOT / "pal").rglob("*.py") if needle in p.read_text()]
    assert not offenders


def test_default_dice_command_has_no_eager_eval():
    assert "-eager-eval" not in (POPL_ROOT / "Makefile").read_text()
    defaults = [p.default for p in bench.cli.params if p.name == "dice_cmd"]
    assert defaults == ["dice"]
