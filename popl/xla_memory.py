"""The memory each PAL/XLA program allocates, from XLA's buffer assignment.

    JAX_PLATFORMS=cpu python xla_memory.py OUT_DIR SUITE -L 1,2,5

For each length, the suite's generated PAL program is compiled -- not run -- and
``memory_analysis()`` of the compiled executable gives the sizes XLA allocates when it runs
the program: its arguments (casino's rolls), its output, and the temporaries (the loop's
carry and every intermediate tensor, with buffers reused once dead). These are fixed by the
compiled program, so one compile per length suffices. Writes
``OUT_DIR/<suite>/pal-xla-cpu-memory.csv``.
"""

import argparse
import ast
import csv
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

POPL_ROOT = Path(__file__).resolve().parent
GENERATORS = {"caesar", "diamond", "dicefig1", "ladder", "casino", "slam"}
COLUMNS = ["L", "argument_bytes", "output_bytes", "temp_bytes", "alias_bytes"]


def compiled_memory(source: str):
    """Exec a generated program without its time_execution calls; compile the model on the
    arguments those calls pass, and return XLA's memory analysis."""
    tree = ast.parse(source)
    calls = [node.value for node in tree.body
             if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
             and getattr(node.value.func, "id", None) == "time_execution"]
    tree.body = [node for node in tree.body if not (isinstance(node, ast.Expr) and node.value in calls)]
    # As __main__, the model takes PAL's command-line options. PAL reads the model's
    # source, so the program runs from a file.
    sys.argv = [sys.argv[0], "--dtype", "float64"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "program.py"
        path.write_text(ast.unparse(tree) + "\n")
        namespace = runpy.run_path(str(path), run_name="__main__")
    model = namespace[calls[0].args[0].id]
    args = [eval(compile(ast.Expression(a), "<arg>", "eval"), namespace) for a in calls[0].args[1:]]
    return model.lower(*args).compile().memory_analysis()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("suite", choices=sorted(GENERATORS))
    ap.add_argument("-L", dest="lengths", required=True)
    a = ap.parse_args()
    out = a.out_dir / a.suite / "pal-xla-cpu-memory.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for L in (int(x) for x in a.lengths.split(",") if x.strip()):
            source = subprocess.run([sys.executable, str(POPL_ROOT / a.suite / "gen_pal.py"), "--len", str(L)],
                                    cwd=POPL_ROOT, capture_output=True, text=True, check=True).stdout
            m = compiled_memory(source)
            row = [L, m.argument_size_in_bytes, m.output_size_in_bytes, m.temp_size_in_bytes, m.alias_size_in_bytes]
            writer.writerow(row)
            f.flush()
            print(dict(zip(COLUMNS, row)), flush=True)


if __name__ == "__main__":
    main()
