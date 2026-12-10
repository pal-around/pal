"""Emit the dicefig1 model (gen_pal.py) for Pyro; see pyro/translation.md."""

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--len", type=int, required=True)
args = parser.parse_args()

print(f"""import pyro_runtime as R
torch, pyro, dist = R.setup()
L = {args.len}


def build():
    x_w = torch.tensor([0.9, 0.1])
    z_then = torch.tensor([0.7, 0.3])
    z_else = torch.tensor([0.6, 0.4])

    @pyro.infer.config_enumerate
    def model():
        y = R.cat("x", x_w)                                   # y: Bool = sample([0.9, 0.1])
        for t in pyro.markov(range(L)):                       # for _ in range(L):
            y = R.cat(f"z_{{t}}", R.choose(y, z_then, z_else))  #   if y: y = sample(...) else: y = sample(...)
            if t == L - 1:
                R.cat("ret", R.onehot(y))                     # return y

    return model


R.run(build, "ret")""")
