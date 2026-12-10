"""The nested-observation microbenchmark (§11) as a BayesTensor program: gen_pal.py's model.

y and N further coins c_0..c_{N-1} are fair; each c_i is sampled only if the previous ones
landed 1, and the innermost conditional observes y. Every branch returns y, so the query is
y. The program is written so that the released BayesTensor's front end accepts it, with the
same distribution:

* each conditional tests its coin directly (`if c then`), the form of the release's own
  evidence1 and evidence2 programs; with a comparison (`if (c == int(1, 0))`), normalization
  rejects the observation even at N = 1;
* its own fresh names are x1, x2, ..., which would capture variables named that way, so
  the coins are c0, c1, ....
"""
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, required=True, help="Nesting depth (number of coins c_0..c_{N-1}).")
args = parser.parse_args()

if args.n < 1:
    raise SystemExit("--n must be >= 1")
lines = ["let y = flip 0.5 in"]
for d in range(args.n):
    lines.append("  " * d + f"let c{d} = flip 0.5 in")
    lines.append("  " * d + f"if c{d} then")
lines.append("  " * args.n + "let o = observe y in y")
for d in range(args.n - 1, -1, -1):
    lines.append("  " * d + "else y")
print("\n".join(lines))
