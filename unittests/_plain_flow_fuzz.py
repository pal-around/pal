"""Differential testing of ``if``/``for`` against the model in ``_plain_flow_spec``.

For each random program, the model's checker decides validity and its interpreter the
distribution. PAL must reject an invalid program in its front end (``SyntaxError``),
and compile a valid one to the model's distribution. Anything else is a disagreement.

    python _plain_flow_fuzz.py FIRST_SEED COUNT [--jax]   # prints a summary and the disagreements
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from _plain_flow_spec import ARGS, HEADER, PARAMS, Generator, _Empty, check, run  # noqa: E402

from pal.src.main import _pal_impl  # noqa: E402


@dataclass
class Case:
    seed: int
    source: str
    verdict: str | None  # the model's reason to reject, or None
    outcome: str  # "agree-valid", "agree-invalid", or a disagreement


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_cases(first_seed: int, count: int, workdir: Path, numpy: bool = True) -> list[Case]:
    # Two programs in three make no deliberate mistakes, so that enough are valid.
    sources = [
        Generator(seed, 0.08 if seed % 3 == 0 else 0.0).program(f"prog_{seed}")
        for seed in range(first_seed, first_seed + count)
    ]
    path = workdir / f"plain_flow_fuzz_{first_seed}.py"
    path.write_text(HEADER + "\n\n" + "\n\n".join(sources))
    module = _load(path)
    args = [PARAMS[k] for k in ARGS]
    cases = []
    for seed, source in zip(range(first_seed, first_seed + count), sources):
        func = ast.parse(source).body[0]
        verdict = check(func)
        fn = getattr(module, f"prog_{seed}")
        try:
            tensor, log_scale = _pal_impl(fn, numpy=numpy)(*args)
            out = np.asarray(tensor) * np.exp(float(log_scale))
            pal = "ok"
        except SyntaxError as e:
            pal, out = "rejected", str(e).splitlines()[-1]
        except Exception as e:  # noqa: BLE001
            pal, out = f"error {type(e).__name__}: {str(e).splitlines()[-1] if str(e) else ''}", None
        if verdict is not None:
            outcome = "agree-invalid" if pal == "rejected" else f"PAL accepts an invalid program ({verdict}): {pal}"
        elif pal != "ok":
            outcome = f"PAL fails on a valid program: {pal} {out if pal == 'rejected' else ''}"
        else:
            try:
                want = run(func)
                same = want.shape == out.shape and np.allclose(out, want, rtol=1e-9, atol=1e-12)
                outcome = "agree-valid" if same else "different distributions"
            except _Empty:
                outcome = "agree-valid" if np.allclose(out, 0) else "different distributions"
            except Exception as e:  # noqa: BLE001
                outcome = f"the model fails: {type(e).__name__}: {e}"
        cases.append(Case(seed, source, verdict, outcome))
    return cases


def main():
    first, count = int(sys.argv[1]), int(sys.argv[2])
    numpy = "--jax" not in sys.argv
    with tempfile.TemporaryDirectory() as d:
        cases = []
        for start in range(first, first + count, 200):
            cases += run_cases(start, min(200, first + count - start), Path(d), numpy)
    tally = Counter(c.outcome if c.outcome.startswith("agree") else "DISAGREE" for c in cases)
    print(dict(tally))
    reasons = Counter(c.verdict.split(" ")[0] if c.verdict else "-" for c in cases)
    print("model's reasons to reject:", dict(reasons))
    for c in cases:
        if not c.outcome.startswith("agree"):
            print(f"--- seed {c.seed}: {c.outcome}\n{c.source}")


if __name__ == "__main__":
    main()
