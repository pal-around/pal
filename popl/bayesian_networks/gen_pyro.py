"""Emit a Pyro model for one Bayesian network.

The same variables, in the same order and with the same weights as gen_pal.py:
one Categorical site per variable, whose probabilities are the variable's table indexed
by its parents' (enumerated) values. There is no ``pyro.markov`` annotation, so Pyro
gives every variable its own tensor dimension, and networks whose query has more than 64
ancestors (andes, diabetes) fail -- the expected result. See pyro/translation.md.

Writes the program to stdout.
"""

import argparse
import sys

from bngen import program_order
from gen_pal import bngen_weight
from networks import load


def nested(var: str, values: dict, cpt: dict):
    """The variable's table as nested lists, indexed by its parents in .bif order."""
    parents, rows = cpt[var]

    def rec(i: int, prefix: tuple):
        if i == len(parents):
            return [float(bngen_weight(w)) for w in rows[prefix]]
        return [rec(i + 1, prefix + (v,)) for v in values[parents[i]]]

    return rec(0, ())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bif", required=True, help="path to the .bif network file")
    parser.add_argument("--node", type=int, default=None,
                        help="node id to query; default = NODE_IDS[<network>] (falls back to the last node)")
    args = parser.parse_args()

    _, values, cpt, target = load(args.bif, args.node)
    variables = program_order(args.bif, cpt, target)

    lines = ["import pyro_runtime as R", "torch, pyro, dist = R.setup()", "", "", "def build():",
             "    T = {}"]
    for v in variables:
        lines.append(f"    T[{v!r}] = torch.tensor({nested(v, values, cpt)})")
    lines += ["", "    @pyro.infer.config_enumerate", "    def model():", "        x = {}"]
    for v in variables:
        parents = cpt[v][0]
        index = "[" + ", ".join(f"x[{p!r}]" for p in parents) + "]" if parents else ""
        lines.append(f"        x[{v!r}] = R.cat({v!r}, T[{v!r}]{index})")
    lines += ["", "    return model", "", "", f"R.run(build, {target!r})"]
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
