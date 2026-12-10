"""Gambler's ruin: a random walk with absorbing ends.

A gambler starts with 3 coins and bets one coin per round, winning with probability p.
At 0 coins (ruined) or 6 coins (goal reached) the gambler stops playing. Each round is
a loop iteration whose body branches on whether the game is over. The program computes
the distribution of the gambler's coins after n rounds.

    python gamblers_ruin.py [--numpy]
"""

import numpy as np

from pal import Bool, Fin, pal
from pal.query import posterior

Coins = Fin(7)


@pal
def gamblers_ruin(p=0.45, n=20):
    coins: Coins = 3

    for _ in range(n):
        if 0 < coins < 6:
            win: Bool = sample([1 - p, p])
            coins = coins + 1 if win else coins - 1

    return coins


if __name__ == "__main__":
    dist = gamblers_ruin(0.45, 20)
    print("P(0 coins: ruined), ..., P(6 coins: goal) after 20 rounds:", np.round(posterior(dist), 10).tolist())
