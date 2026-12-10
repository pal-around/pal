"""The nested-observation microbenchmark (§11) as a PAL program.

y and N further coins c_0..c_{N-1} are fair; each c_i is sampled only if the previous ones
landed 1, and the innermost conditional observes y; the query is y, which is 1 with
probability 1 / (2 - 2^-N). BayesTensor's observe hoisting [§4.1] guards the observation
with the coins around it, as observe (c_0 ~> (c_1 ~> ... ~> y)); each e1 ~> e2 desugars to
if e1 then e2 else true, so the guard becomes an unbalanced chain of N conditionals, which
flattening [§4.6] tabulates in 2^(N+2) entries. PAL's compiled program grows linearly with N.
gen_bayestensor.py writes the same model for BayesTensor.
"""
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, required=True, help="Nesting depth (number of coins c_0..c_{N-1}).")
args = parser.parse_args()

if args.n < 1:
    raise SystemExit("--n must be >= 1")
lines = ["from pal import Bool, pal, time_execution", "", "", "@pal", "def nested_observe():",
         "    y: Bool = sample(0.5)"]
for d in range(args.n):
    pad = "    " * (1 + d)
    lines.append(f"{pad}c{d}: Bool = sample(0.5)")
    lines.append(f"{pad}if c{d}:")
lines.append("    " * (1 + args.n) + "condition(y)")
lines += ["    return y", "", "", "time_execution(nested_observe)", "time_execution(nested_observe)"]
print("\n".join(lines))
