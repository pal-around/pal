"""Emit the ladder model (gen_pal.py) for Pyro; see pyro/translation.md."""

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--len", type=int, required=True)
args = parser.parse_args()

print(f"""import pyro_runtime as R
torch, pyro, dist = R.setup()
L = {args.len}


def build():
    half = torch.tensor([0.5, 0.5])
    flip_w = torch.tensor([0.999, 0.001])
    false = torch.tensor(0)

    @pyro.infer.config_enumerate
    def model():
        s1, s2 = torch.tensor(1), torch.tensor(0)             # s1: Bool = True; s2: Bool = False
        for t in pyro.markov(range(L)):                       # for _ in range(L):
            # The samples of the `if s1` and `elif s2` arms, as unconditional sites.
            flip = R.cat(f"flip_{{t}}", flip_w)                 #   (s1)  flip: Bool = sample([0.999, 0.001])
            f_a = R.cat(f"f_a_{{t}}", half)                     #   (s1, not flip)  f: Bool = sample(0.5)
            f_b = R.cat(f"f_b_{{t}}", half)                     #   (s2)  f: Bool = sample(0.5)
            inner1 = torch.where(flip.bool(), false, f_a)     #   if flip: s1, s2 = False, False else: s1, s2 = f, not f
            inner2 = torch.where(flip.bool(), false, 1 - f_a)
            y1 = torch.where(s1.bool(), inner1, torch.where(s2.bool(), f_b, false))
            y2 = torch.where(s1.bool(), inner2, torch.where(s2.bool(), 1 - f_b, false))
            s1 = R.cat(f"s1_{{t}}", R.onehot(y1))               #   (s1, s2 carried to the next step)
            s2 = R.cat(f"s2_{{t}}", R.onehot(y2))
            if t == L - 1:
                R.cat("ret", R.onehot(s1 & (1 - s2)))         # ret: Bool = s1 and not s2

    return model


R.run(build, "ret")""")
