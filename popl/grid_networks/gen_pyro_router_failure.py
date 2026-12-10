"""Emit the router-failure grid (gen_pal_router_failure.py) for Pyro; see
pyro/translation.md. Row 0 is PAL's code before the loop, run as step 0 of the same
pyro.markov loop."""

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, required=True)
parser.add_argument("--m", type=int, required=True)
parser.add_argument("--p-init", type=float, nargs=1, required=True)
parser.add_argument("--p-edge", type=float, nargs=2, required=True)
parser.add_argument("--p-inner", type=float, nargs=4, required=True)
args = parser.parse_args()

pe, pi = args.p_edge, args.p_inner
print(f"""import pyro_runtime as R
torch, pyro, dist = R.setup()
N, M = {args.n}, {args.m}


def build():
    init = R.bern({args.p_init[0]})
    edge = [R.bern({pe[0]}), R.bern({pe[1]})]
    inner = [R.bern({pi[0]}), R.bern({pi[1]}), R.bern({pi[2]}), R.bern({pi[3]})]

    @pyro.infer.config_enumerate
    def model():
        prev = None
        for r in pyro.markov(range(N)):
            if r == 0:
                row = [R.cat("init_conn_1", init)]            # conn_1: Bool = sample([1 - p, p])
                for j in range(2, M + 1):                     # if conn_{{j-1}}: conn_j: Bool = sample(...) else: ...
                    row.append(R.cat(f"init_conn_{{j}}", R.choose(row[-1], edge[0], edge[1])))
            else:                                             # for _ in range(N - 1):
                row = [R.cat(f"conn_1_{{r}}", R.choose(prev[0], edge[0], edge[1]))]
                for j in range(2, M + 1):                     #   if next_conn_{{j-1}}: if conn_j: next_conn_j: Bool = sample(...) ...
                    then = R.choose(prev[j - 1], inner[0], inner[1])
                    other = R.choose(prev[j - 1], inner[2], inner[3])
                    row.append(R.cat(f"conn_{{j}}_{{r}}", R.choose(row[-1], then, other)))
            prev = row                                        #   conn_j = next_conn_j, for every j
            if r == N - 1:
                R.cat("ret", R.onehot(prev[M - 1]))           # return conn_M

    return model


R.run(build, "ret")""")
