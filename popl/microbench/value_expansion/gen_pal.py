"""The value-expansion microbenchmark (§11) as a PAL program.

A fair coin b chooses z: the variable x, uniform over 0..N-1, if b is 1, else 0; the query
is z. BayesTensor's value expansion [§4.5] turns the branch that returns x into a table of
2N^2 entries; PAL compiles the same branch to code whose size does not depend on N.
gen_bayestensor.py writes the same model for BayesTensor.
"""
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, required=True, help="Domain size of T = Fin(N).")
args = parser.parse_args()

if args.n < 2:
    raise SystemExit("--n must be >= 2")

print(f"""from pal import Bool, Fin, pal, time_execution

T = Fin({args.n})


@pal
def value_expansion():
    b: Bool = sample(0.5)
    x: T = sample(1 / {args.n})
    z: T
    if b:
        z = x
    else:
        z = 0
    return z


time_execution(value_expansion)
time_execution(value_expansion)""")
