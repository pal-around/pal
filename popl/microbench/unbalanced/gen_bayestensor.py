"""The unbalanced-conditional microbenchmark (§11) as a BayesTensor program: gen_pal.py's model.

N fair coins, each sampled only if the previous ones landed 1; the query is whether all
landed 1. The program is written so that the released BayesTensor's front end accepts it,
with the same distribution:

* its DiceDesugar reads `if (v == int(w, k)) then A else B` as A for v = k and B for
  v = k + 1 (the form bngen writes), so each test compares against 0 and the branches are
  swapped;
* it accepts `true` and `false` but not `int(1, _)` as a branch's value;
* its own fresh names are x1, x2, ..., which would capture variables named that way, so
  the coins are c0, c1, ....
"""
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, required=True, help="Nesting depth (number of coins c_0..c_{N-1}).")
args = parser.parse_args()

if args.n < 2:
    raise SystemExit("--n must be >= 2 (depth-1 has no inner if branches)")
lines = []
for d in range(args.n):
    lines.append("  " * d + f"let c{d} = discrete(0.5, 0.5) in")
    lines.append("  " * d + f"if (c{d} == int(1, 0)) then false else")
lines.append("  " * args.n + "true")
print("\n".join(lines))
