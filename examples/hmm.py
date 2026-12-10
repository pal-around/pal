"""A hidden Markov model: is it raining?

Whether it rains on a day depends on whether it rained the day before; we do not see
the rain, only whether the director brings an umbrella. The loop runs over the umbrellas
seen on each day and observes them. The program computes the distribution of rain on the
last day given all the umbrellas (filtering).

    python hmm.py [--numpy]
"""

import numpy as np

from pal import Bool, pal
from pal.query import posterior

UMBRELLAS = np.array([1, 1, 0, 1, 1, 0, 0, 1, 1, 1])  # 1 = umbrella seen


@pal
def hmm(umbrellas):
    rain: Bool = sample([0.5, 0.5])

    for u in umbrellas:
        rain_today: Bool = sample(rain > [[0.7, 0.3], [0.3, 0.7]])
        umbrella: Bool = sample(rain_today > [[0.8, 0.2], [0.1, 0.9]])
        observe(umbrella, u)
        rain = rain_today

    return rain


if __name__ == "__main__":
    dist = hmm(UMBRELLAS)
    print("P(no rain), P(rain) on the last day:", np.round(posterior(dist), 10).tolist())
