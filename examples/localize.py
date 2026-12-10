"""Where is the robot? Localization from a door sensor, with kidnapping.

A robot moves along a corridor of 20 cells with walls at both ends and doors at cells 2, 5
and 11, starting at an unknown cell and facing an unknown way. At each step it may be
kidnapped (carried to a random cell, with probability 0.01); otherwise it makes up to three
attempts to move one cell in its direction, each succeeding with probability 0.8, and stops
trying once one succeeds; a move into a wall turns it around instead. Its door sensor then
reads: at a door, which is open half the time, it fires with probability 0.95 if the door
is open and 0.6 if closed; at a wall, whose texture is smooth, ridged or patterned, it fires
with probability 0.02, 0.2 or 0.5. The program computes the posterior over the robot's cell
after the readings. The kidnapped-robot problem is the classic hard case of localization.

The branches sample different variables (a kidnapped robot's new cell; a door's state or a
wall's texture), and the inner loop exits once an attempt succeeds.

    python localize.py [--numpy]
"""

import numpy as np

from pal import Bool, Fin, pal
from pal.query import posterior

# 1 where the sensor fired.
READINGS = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1])
Cell = Fin(20)
Texture = Fin(3)


@pal
def localize(readings):
    pos: Cell = sample(1)
    right: Bool = sample(0.5)
    for r in readings:
        kidnapped: Bool = flip(0.01)
        if kidnapped:
            pos = sample(1)
        else:
            moved: Bool = False
            for _ in range(3):
                if not moved:
                    ok: Bool = flip(0.8)
                    if ok:
                        if right:
                            if pos < 19:
                                pos = pos + 1
                            else:
                                right = False
                        else:
                            if pos > 0:
                                pos = pos - 1
                            else:
                                right = True
                    moved = ok
        if pos == 2 or pos == 5 or pos == 11:
            door_open: Bool = flip(0.5)
            sensed: Bool = flip(0.95 if door_open else 0.6)
        else:
            texture: Texture = sample([0.6, 0.3, 0.1])
            sensed: Bool = flip(0.02 if texture == 0 else (0.2 if texture == 1 else 0.5))
        condition(sensed == r)
    return pos


if __name__ == "__main__":
    dist = localize(READINGS)
    print("P(cell 0), ..., P(cell 19):", np.round(posterior(dist), 10).tolist())
