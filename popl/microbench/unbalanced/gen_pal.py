"""The unbalanced-conditional microbenchmark (§11) as a PAL program.

N fair coins, each sampled only if the previous ones landed 1; the query is whether all
landed 1. BayesTensor's flattening [§4.6] turns the unbalanced chain of N nested
conditionals into a table of 2^(N+1) entries; PAL's compiled program grows linearly with N.
gen_bayestensor.py writes the same model for BayesTensor.
"""
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, required=True,
                    help="Nesting depth (number of coins c_0..c_{N-1}).")
args = parser.parse_args()

if args.n < 2:
    raise SystemExit("--n must be >= 2 (depth-1 has no inner if branches)")
lines = ["from pal import Bool, pal, time_execution", "", "", "@pal", "def unbalanced():",
         "    r: Bool"]
for d in range(args.n):
    pad = "    " * (1 + d)
    lines.append(f"{pad}c{d}: Bool = sample(0.5)")
    lines.append(f"{pad}if c{d}:")
lines.append("    " * (1 + args.n) + "r = True")
for d in range(args.n - 1, -1, -1):
    lines.append("    " * (1 + d) + "else:")
    lines.append("    " * (2 + d) + "r = False")
lines += ["    return r", "", "", "time_execution(unbalanced)", "time_execution(unbalanced)"]
print("\n".join(lines))
