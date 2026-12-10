"""SLAM in a corridor: the robot's door-sensor readings, and the exact answer they give.

A robot moves along a corridor of ``CELLS`` cells with walls at both ends; which cells have
doors is unknown (each does with probability ``DOOR``), and the robot infers the map and its
own position together. It starts at cell 0 facing right, which anchors the map. At each step
it is kidnapped (carried to a random cell) with probability ``KIDNAP``; otherwise it makes
up to ``ATTEMPTS`` attempts to move one cell in its direction, each succeeding with
probability ``OK``, and stops trying once one succeeds; a move into a wall turns it around
instead. Then its door sensor reads: at a door, open half the time, it fires with
probability 0.95 if open and 0.6 if closed; at a wall, whose texture is smooth, ridged or
patterned (0.6, 0.3, 0.1), it fires with probability 0.02, 0.2 or 0.5.

The readings are simulated with the doors at ``TRUE_DOORS`` and a fixed seed; the draws are
sequential, so the first n readings of a longer sequence are the n readings of a shorter one.
"""

import itertools

import numpy as np

CELLS = 10
DOOR = 0.3
TRUE_DOORS = (2, 5, 7)
KIDNAP, OK, ATTEMPTS = 0.01, 0.8, 3
DOOR_OPEN, AT_DOOR = 0.5, (0.95, 0.6)  # fires if open, if closed
TEXTURE, AT_WALL = (0.6, 0.3, 0.1), (0.02, 0.2, 0.5)
SEED = 1


def move(pos: int, right: bool) -> tuple[int, bool]:
    """One successful attempt: a cell in the robot's direction, or a turn at a wall."""
    if right:
        return (pos + 1, True) if pos < CELLS - 1 else (pos, False)
    return (pos - 1, False) if pos > 0 else (pos, True)


def fires(door: bool) -> float:
    """The probability that the sensor fires at a door, or at a wall."""
    if door:
        return DOOR_OPEN * AT_DOOR[0] + (1 - DOOR_OPEN) * AT_DOOR[1]
    return float(np.dot(TEXTURE, AT_WALL))


def simulate(n: int, seed: int = SEED) -> list[int]:
    """n readings (1 if the sensor fired) in the corridor with doors at ``TRUE_DOORS``."""
    rng = np.random.default_rng(seed)
    pos, right, out = 0, True, []
    for _ in range(n):
        if rng.random() < KIDNAP:
            pos = int(rng.integers(CELLS))
        else:
            for _ in range(ATTEMPTS):
                if rng.random() < OK:
                    pos, right = move(pos, right)
                    break
        out.append(int(rng.random() < fires(pos in TRUE_DOORS)))
    return out


def _transition() -> np.ndarray:
    """trans[(cell, right), (new cell, new right)] for one step's motion."""
    moves = 1 - (1 - OK) ** ATTEMPTS  # some attempt succeeds
    n = CELLS
    trans = np.zeros((n, 2, n, 2))
    for pos in range(n):
        for right in (0, 1):
            trans[pos, right, :, right] += KIDNAP / n
            new, new_right = move(pos, bool(right))
            trans[pos, right, new, int(new_right)] += (1 - KIDNAP) * moves
            trans[pos, right, pos, right] += (1 - KIDNAP) * (1 - moves)
    return trans.reshape(2 * n, 2 * n)


def posterior(readings: list[int]) -> list[float]:
    """P(final cell | readings), summing over every map: for each, the forward algorithm over
    (cell, direction) in log space, weighted by the map's prior."""
    trans = _transition()
    start = np.zeros(2 * CELLS)
    start[0 * 2 + 1] = 1.0  # cell 0, facing right
    logs, cells = [], []
    for doors in itertools.product([False, True], repeat=CELLS):
        fire = np.repeat([fires(d) for d in doors], 2)
        alpha, log_mass = start, sum(np.log(DOOR if d else 1 - DOOR) for d in doors)
        for r in readings:
            alpha = (alpha @ trans) * (fire if r else 1 - fire)
            total = alpha.sum()
            log_mass += np.log(total)
            alpha = alpha / total
        logs.append(log_mass)
        cells.append(alpha.reshape(CELLS, 2).sum(axis=1))
    logs = np.array(logs)
    weights = np.exp(logs - logs.max())
    dist = (weights[:, None] * np.array(cells)).sum(axis=0)
    return list(dist / dist.sum())
