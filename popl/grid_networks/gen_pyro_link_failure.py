"""Emit the link-failure grid (gen_pal_link_failure.py) for Pyro; see pyro/translation.md.

Row 0 is PAL's code before the loop, run as step 0 of the same pyro.markov loop. Each
connectivity value, which the next row reads, is a site, and so is every coin PAL flips
(statement by statement); with about 4 sites per cell alive across two rows, Pyro runs
out of its 64 tensor dimensions on larger grids."""

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--mode", type=str, required=True, choices=["3-flow", "2-flow"])
parser.add_argument("--n", type=int, required=True)
parser.add_argument("--m", type=int, required=True)
parser.add_argument("--p", type=float, required=True)
args = parser.parse_args()

print(f"""import pyro_runtime as R
torch, pyro, dist = R.setup()
N, M = {args.n}, {args.m}
THREE_FLOW = {args.mode == "3-flow"}


def build():
    coin = R.bern({args.p})

    @pyro.infer.config_enumerate
    def model():
        prev = None
        for r in pyro.markov(range(N)):
            if r == 0:
                row = [torch.tensor(1)]                       # conn_1: Bool = True
                for j in range(2, M + 1):
                    flip = R.cat(f"init_flip_{{j}}", coin)      # init_flip_j: Bool = sample([1 - p, p])
                    row.append(R.cat(f"init_conn_{{j}}", R.onehot(row[-1] & flip)))  # conn_j = conn_{{j-1}} and init_flip_j
            else:                                             # for _ in range(N - 1):
                flip = R.cat(f"flip_1_{{r}}", coin)             #   flip_1: Bool = sample([1 - p, p])
                row = [R.cat(f"conn_1_{{r}}", R.onehot(prev[0] & flip))]  # next_conn_1 = conn_1 and flip_1
                for j in range(2, M + 1):
                    f1 = R.cat(f"flip1_{{j}}_{{r}}", coin)
                    f2 = R.cat(f"flip2_{{j}}_{{r}}", coin)
                    conn = (row[-1] & f1) | (prev[j - 1] & f2)
                    if THREE_FLOW:
                        f3 = R.cat(f"flip3_{{j}}_{{r}}", coin)
                        conn = conn | (prev[j - 2] & f3)
                    row.append(R.cat(f"conn_{{j}}_{{r}}", R.onehot(conn)))
            prev = row                                        #   conn_j = next_conn_j, for every j
            if r == N - 1:
                R.cat("ret", R.onehot(prev[M - 1]))           # return conn_M

    return model


R.run(build, "ret")""")
