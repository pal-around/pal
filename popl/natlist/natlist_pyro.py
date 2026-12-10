"""NatList-N with Pyro: tune a random list generator so its length distribution becomes
uniform, by gradient descent on the exact KL computed by tensor variable elimination.

    python natlist_pyro.py [--n 400] [--elem 100] [--epochs 1000] [--lr 0.3]
                           [--device cpu|cuda] [--output-csv path]

The model is natlist.py's, translated statement by statement (see
pyro/translation.md): one `pyro.markov` loop whose step draws the element (uniform over
`elem` values, never read), the stop decision (certain once stopped, else
Bernoulli(sigmoid(theta_t))) and the new length, a one-hot site over 0..N. Each epoch
traces the model, contracts it to the length's log-probabilities (the length is the
returned site), and takes the exact KL(uniform ‖ length distribution) in log space. The
update is plain gradient descent from theta = 0, as on the PAL and Dice sides. The loss
is theirs, but the gradient is not exact: the contraction's logarithm (pyro.ops.special.
safe_log) clamps its derivative at float64's epsilon, so lengths less likely than about
1e-16 contribute too little, and the loss decreases more slowly per epoch than PAL's.

One step is taken first and discarded, untimed: the counterpart of PAL's JIT step, which
warms up torch's kernels and allocator. The CSV has PAL's columns: epoch, loss, and the
time at which the epoch started.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pyro"))
import pyro_runtime as R  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--elem", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=0.3)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--output-csv", type=Path, required=True)
    return ap.parse_args()


def main():
    args = parse_args()
    sys.argv = [sys.argv[0], "--device", args.device]
    torch, pyro, dist = R.setup()
    import torch.nn.functional as F
    from pyro.infer import TraceEnum_ELBO

    n, elem = args.n, args.elem
    # The sites take logits: from probabilities, torch clamps every probability to at least
    # float64's epsilon, so a certain stop and each deterministic length would leak 2e-16
    # to the other values, which bounds every length's log-probability below by -36.
    element = torch.zeros(elem)
    certain_stop = torch.tensor([-torch.inf, 0.0])

    def site(name, logits):
        return pyro.sample(name, dist.Categorical(logits=logits))

    def certain(value, size):
        return torch.where(R.onehot(value, size) > 0, 0.0, -torch.inf)

    def model(theta):
        stopped = torch.tensor(0)                                 # stopped: Bool = False
        length = torch.tensor(0)                                  # lenv: LEN = 0
        for t in pyro.markov(range(n)):                           # for p in theta:
            site(f"x_{t}", element)                               #   x: T = sample(1)
            go = torch.stack([F.logsigmoid(-theta[t]), F.logsigmoid(theta[t])])
            s = site(f"s_{t}", R.choose(stopped, certain_stop, go))   # s: Bool = sample(... if stopped else [1 - p, p])
            # lenv = lenv if s else lenv + 1. Enumeration tries every length 0..N; those
            # above t have probability 0, so clamping N + 1 to N changes no probability.
            new_len = torch.where(s.bool(), length, torch.clamp(length + 1, max=n))
            length = site(f"len_{t + 1}", certain(new_len, n + 1))
            stopped = s                                           #   stopped = s
            if t == n - 1:
                site("ret", certain(length, n + 1))               # return lenv

    def guide(theta):
        pass

    elbo = TraceEnum_ELBO(max_plate_nesting=0)
    target = torch.full((n + 1,), 1 / (n + 1))

    def loss_and_grad(theta):
        theta = theta.detach().requires_grad_(True)
        enumerated = pyro.infer.config_enumerate(lambda: model(theta))
        model_trace, log_factors, sum_dims = R.trace(elbo, enumerated, lambda: guide(theta))
        logits = R.contract(model_trace, log_factors, sum_dims, "ret").logits
        log_q = logits - torch.logsumexp(logits, dim=-1)
        loss = torch.sum(target * (torch.log(target) - log_q))
        loss.backward()
        return loss.detach(), theta.grad.detach()

    theta = torch.zeros(n)
    t0 = time.perf_counter()
    loss_and_grad(theta)                                          # warm-up step, discarded
    warmup_seconds = time.perf_counter() - t0

    losses, times = [], []
    start = time.perf_counter()
    epoch_start = 0.0
    status = "ok"
    for _ in range(args.epochs):
        loss, grad = loss_and_grad(theta)
        theta = theta - args.lr * grad
        loss = float(loss)
        losses.append(loss)
        times.append(epoch_start)
        if loss != loss or loss in (float("inf"), float("-inf")):
            status = "underflow"
            break
        epoch_start = time.perf_counter() - start
    train_seconds = time.perf_counter() - start

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss", "time"])
        for epoch, (loss, elapsed) in enumerate(zip(losses, times, strict=True)):
            writer.writerow([epoch, loss, elapsed])
    print(f"n: {n}  elem: {elem}  epochs: {args.epochs}  lr: {args.lr}  device: {args.device}")
    print(f"Warm-up step: {warmup_seconds:.6f}s")
    print(f"Training: {train_seconds:.6f}s  ({train_seconds / max(len(losses), 1) * 1000:.4f}ms per epoch)")
    print(f"Final loss: {losses[-1]:.8f}")
    print(f"status: {status}")
    print(f"Saved training losses to: {args.output_csv}")


if __name__ == "__main__":
    main()
