"""Emit the caesar model (gen_pal.py) for Pyro; see pyro/translation.md."""

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--len", type=int, required=True)
args = parser.parse_args()

FREQ = [0.04857676, 0.02506715, 0.03412648, 0.04603178, 0.03027796, 0.04411976, 0.04212122, 0.03900026,
        0.03839462, 0.03280276, 0.01331712, 0.0291968, 0.04641515, 0.03141848, 0.03729649, 0.04026981,
        0.03791304, 0.04819902, 0.02475538, 0.03121783, 0.04465087, 0.02770877, 0.03491384, 0.02128941,
        0.0392666, 0.02638507, 0.01410301, 0.01525122, 0.01625581, 0.01364249, 0.01347052, 0.01254452]

print(f"""import pyro_runtime as R
torch, pyro, dist = R.setup()
L = {args.len}
FREQ = {FREQ}


def build():
    uniform = torch.ones(32)
    freq = torch.tensor(FREQ)
    fail_w = torch.tensor([0.999, 0.001])
    zero = torch.tensor(0)
    true = torch.tensor(1)

    @pyro.infer.config_enumerate
    def model():
        key = R.cat("key1", uniform)                          # key: Alphabet = sample(1)
        for t in pyro.markov(range(L)):                       # for _ in range(L):
            drawn = R.cat(f"drawnChar_{{t}}", freq)             #   drawnChar: Alphabet = sample([...])
            fail = R.cat(f"fail_{{t}}", fail_w)                 #   fail: Bool = sample([0.999, 0.001])
            diff = torch.where(fail.bool(), zero, key)        #   if fail: diff = 0 else: diff = key
            R.cat(f"obs_{{t}}", R.onehot((drawn + diff) % 32 == 23), obs=true)  # condition(...)
            if t == L - 1:                                    # (the query, in the last step)
                R.cat("ret", R.onehot(key, 32))               # return key

    return model


R.run(build, "ret")""")
