"""The value-expansion microbenchmark (§11) as a BayesTensor program: gen_pal.py's model.

A fair coin b chooses z: the variable x, uniform over 0..N-1, if b is 1, else 0. The
program is written so that the released BayesTensor's front end accepts it, with the same
distribution: its DiceDesugar reads `if (v == int(w, k)) then A else B` as A for v = k and
B for v = k + 1 (the form bngen writes), so the test compares b against 0 and the branches
are swapped.
"""
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, required=True, help="Domain size of x (uniform over 0..N-1).")
args = parser.parse_args()

n = args.n
if n < 2:
    raise SystemExit("--n must be >= 2")
weights = ", ".join(f"{1.0 / n:.10f}" for _ in range(n))
point = ", ".join(["1.0"] + ["0.0"] * (n - 1))
print(f"""let b = discrete(0.5, 0.5) in
let x = discrete({weights}) in
let z = if (b == int(1, 0)) then discrete({point}) else x in
z""")
