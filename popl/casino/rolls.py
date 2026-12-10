"""The casino's observed rolls, and the exact answer they give.

The rolls are simulated from the cheating dealer of the paper's Section 2: the dealer starts
with the fair die, switches to the loaded die with probability ``SWITCH`` per roll and back
with probability ``BACK``; the loaded die rolls a six half the time. Faces are 0..5. The draws
are sequential, so the first n rolls of a longer sequence are the n rolls of a shorter one:
the 10,000 rolls Section 2 learns from are ``simulate(10000)``.
"""

import numpy as np

SWITCH, BACK = 0.05, 0.1
FAIR = np.full(6, 1 / 6)
LOADED = np.array([0.1] * 5 + [0.5])
SEED = 1


def simulate(n: int, seed: int = SEED) -> list[int]:
    rng = np.random.default_rng(seed)
    loaded, rolls = False, []
    for _ in range(n):
        loaded = rng.random() < (1 - BACK if loaded else SWITCH)
        rolls.append(int(rng.choice(6, p=LOADED if loaded else FAIR)))
    return rolls


def posterior(rolls: list[int]) -> list[float]:
    """[P(honest | rolls), P(cheating | rolls)], the cheating branch by the forward algorithm,
    both branches in log space."""
    trans = np.array([[1 - SWITCH, SWITCH], [BACK, 1 - BACK]])
    emit = np.stack([FAIR, LOADED])
    alpha, log_cheating = np.array([1.0, 0.0]), 0.0
    for r in rolls:
        alpha = (alpha @ trans) * emit[:, r]
        log_cheating += np.log(alpha.sum())
        alpha /= alpha.sum()
    log_honest = len(rolls) * np.log(1 / 6)
    top = max(log_honest, log_cheating)
    weights = np.exp(np.array([log_honest, log_cheating]) - top)
    return list(weights / weights.sum())
