"""The Pyro side of the pipeline: output parsing, the generated programs, and (when Pyro is
installed) that they run and agree with the closed-form answers."""

import ast
import importlib.util
import os
import subprocess
import sys

import pytest

from bench import POPL_ROOT, REPO_ROOT, parse_pyro_output

PY = sys.executable
HAVE_PYRO = importlib.util.find_spec("pyro") is not None

ROUTER = ["--p-init", "0.4", "--p-edge", "0.51", "0.52", "--p-inner", "0.53", "0.54", "0.55", "0.56"]
PYRO_PROGRAMS = {
    "caesar": ["caesar/gen_pyro.py", "--len", "2"],
    "diamond": ["diamond/gen_pyro.py", "--len", "1"],
    "dicefig1": ["dicefig1/gen_pyro.py", "--len", "1"],
    "ladder": ["ladder/gen_pyro.py", "--len", "1"],
    "grid-link": ["grid_networks/gen_pyro_link_failure.py", "--mode", "3-flow", "--n", "2", "--m", "2", "--p", "0.3"],
    "grid-router": ["grid_networks/gen_pyro_router_failure.py", "--n", "2", "--m", "2", *ROUTER],
    "bayes": ["bayesian_networks/gen_pyro.py", "--bif", "bayesian_networks/bif/cancer.bif"],
}
# Closed-form answers (index 0) for the programs above.
KNOWN = {"diamond": 0.0005, "dicefig1": 0.61, "ladder": 0.5005, "bayes": 0.208141}


def _generate(argv):
    return subprocess.run([PY, *argv], cwd=POPL_ROOT, capture_output=True, text=True, check=True).stdout


def test_parse_pyro_output_ok():
    out = parse_pyro_output(
        "POPL-PYRO env: torch=2.7.0 pyro=1.9.1 device=cpu dtype=float64 threads=8\n"
        "POPL-PYRO build: 0.5\nPOPL-PYRO call 1: 0.25\nPOPL-PYRO call 2: 0.125\n"
        "POPL-PYRO answer: 0.25 0.75\nPOPL-PYRO allmarg-maxdiff: 0\nPOPL-PYRO status: ok\n"
    )
    assert out["build"] == 0.5 and out["calls"] == [0.25, 0.125]
    assert out["answer"] == [0.25, 0.75] and out["allmarg_maxdiff"] == 0.0
    assert out["status"] == "ok" and "device=cpu" in out["env"]


def test_parse_pyro_output_failure():
    out = parse_pyro_output(
        "POPL-PYRO build: 0.5\n"
        "POPL-PYRO status: fail category=dim_cap stage=call RuntimeError: only tensors with up to 64 dims\n"
    )
    assert out["status"] == "fail:dim_cap"
    assert out["error"].startswith("call: RuntimeError")


def test_parse_pyro_output_without_status_is_a_crash():
    assert parse_pyro_output("Traceback (most recent call last):\n")["status"] is None


@pytest.mark.parametrize("name", sorted(PYRO_PROGRAMS))
def test_generated_programs_are_valid_python(name):
    ast.parse(_generate(PYRO_PROGRAMS[name]))


@pytest.mark.parametrize("net", ["cancer", "alarm", "andes"])
def test_bayes_pyro_model_has_pal_s_variables_and_no_markov(net):
    bif = f"bayesian_networks/bif/{net}.bif"
    pyro_src = _generate(["bayesian_networks/gen_pyro.py", "--bif", bif])
    pal_src = _generate(["bayesian_networks/gen_pal.py", "--bif", bif])
    pal_vars = [ln.split(":")[0].strip() for ln in pal_src.splitlines() if " = sample(" in ln]
    pyro_vars = [ln.split("R.cat(")[1].split(",")[0].strip("'\"") for ln in pyro_src.splitlines() if "R.cat(" in ln]
    assert pyro_vars == pal_vars
    assert "markov" not in pyro_src


@pytest.mark.skipif(not HAVE_PYRO, reason="Pyro is not installed")
@pytest.mark.parametrize("name", sorted(PYRO_PROGRAMS))
def test_pyro_programs_run(name, tmp_path):
    path = tmp_path / "model.py"
    path.write_text(_generate(PYRO_PROGRAMS[name]))
    env = dict(os.environ, JAX_PLATFORMS="cpu", PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(POPL_ROOT / "pyro"), str(REPO_ROOT), env.get("PYTHONPATH", "")) if p
    )
    done = subprocess.run([PY, str(path), "--device", "cpu", "--repeats", "2", "--check-allmarg"],
                          capture_output=True, text=True, env=env, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    out = parse_pyro_output(done.stdout)
    assert out["status"] == "ok", out["error"]
    assert len(out["calls"]) == 2
    assert abs(sum(out["answer"]) - 1) < 1e-9
    assert out["allmarg_maxdiff"] <= 1e-9
    if name in KNOWN:
        assert abs(out["answer"][0] - KNOWN[name]) < 1e-6
