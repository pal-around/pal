"""Is the casino cheating? Comparing two models of the same data.

A dealer rolls a die once per observed roll. An honest dealer always rolls a fair die. A
cheating dealer secretly switches between the fair die and a die loaded towards six, which
makes the sequence of dice a hidden Markov chain: the occasionally dishonest casino of
Durbin et al. (Biological Sequence Analysis, 1998). The two models are the two branches of
an if-then-else, and each branch loops over the observed rolls. The program computes the
posterior over whether the dealer cheats. The cheating dealer's switching probabilities,
``switch`` and ``back``, are parameters.

    python casino.py [--numpy]
"""

import numpy as np

from pal import Bool, Fin, pal
from pal.query import posterior

ROLLS = np.array([3, 6, 1, 5, 2, 6, 6, 4, 6, 6])
Face = Fin(6)  # the faces 1..6 as 0..5


@pal
def casino(rolls, switch=0.05, back=0.1):
    cheating: Bool = sample(0.5)
    if cheating:
        # Switch to the loaded die with probability `switch` per roll, and back to the
        # fair die with probability `back`; the loaded die rolls a six half the time.
        loaded: Bool = False
        for r in rolls:
            now: Bool = flip(1 - back if loaded else switch)
            roll: Face = sample((0.5 if roll == 5 else 0.1) if now else 1/6)
            condition(roll == r)
            loaded = now
    else:
        for r in rolls:
            roll: Face = sample(1/6)
            condition(roll == r)
    return cheating


if __name__ == "__main__":
    dist = casino(ROLLS - 1)
    print("P(honest), P(cheating):", np.round(posterior(dist), 10).tolist())
