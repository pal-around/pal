"""Emit the diamond model (gen_pal.py) for Pyro; see pyro/translation.md."""

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--len", type=int, required=True)
args = parser.parse_args()

print(f"""import pyro_runtime as R
torch, pyro, dist = R.setup()
L = {args.len}


def build():
    half = torch.tensor([0.5, 0.5])
    keep_w = torch.tensor([0.001, 0.999])
    false = torch.tensor(0)

    @pyro.infer.config_enumerate
    def model():
        s1 = torch.tensor(1)                                  # s1: Bool = True
        for t in pyro.markov(range(L)):                       # for _ in range(L):
            route = R.cat(f"route_{{t}}", half)                 #   route: Bool = sample(0.5)
            s2 = torch.where(route.bool(), s1, false)         #   if route: s2 = s1 else: s2 = False
            s3 = torch.where(route.bool(), false, s1)         #   if route: s3 = False else: s3 = s1
            keep = R.cat(f"keep_{{t}}", keep_w)                 #   keep: Bool = sample([0.001, 0.999])
            s4 = s2 | (s3 & keep)                             #   s1 = s2 or (s3 and keep)
            s1 = R.cat(f"s1_{{t}}", R.onehot(s4))               #   (carried to the next step)
            if t == L - 1:
                R.cat("ret", R.onehot(s1))                    # return s1

    return model


R.run(build, "ret")""")
