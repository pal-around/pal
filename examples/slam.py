"""Where are the doors? Simultaneous localization and mapping (SLAM) in a corridor.

The robot of localize.py, in a corridor of 8 cells whose doors it does not know: each cell
has a door with probability 0.3. It starts at cell 0 facing right, which anchors the map, and
infers the map and its own position together from its door sensor. At each step it may be
kidnapped (carried to a random cell, with probability 0.01); otherwise it makes up to three
attempts to move one cell in its direction, each succeeding with probability 0.8, and stops
trying once one succeeds; a move into a wall turns it around instead. Its sensor fires with
probability 0.95 at an open door and 0.6 at a closed one (a door is open half the time), and
0.02, 0.2 or 0.5 at a smooth, ridged or patterned wall. The program computes the posterior
over the map: each cell's probability of having a door. The readings were simulated with
doors at cells 1, 4 and 6.

The map's cells stay random throughout, so the joint tensor holds the position and every
cell: exact SLAM is exponential in the map, for any exact method, since the readings
correlate the cells through the uncertain position.

    python slam.py [--numpy]
"""

import numpy as np

from pal import Bool, Fin, pal
from pal.query import marginal

# 1 where the sensor fired.
READINGS = np.array([0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1,
                     0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0])
Cell = Fin(8)
Texture = Fin(3)


@pal
def slam(readings):
    # The map: whether each cell has a door.
    door0: Bool = flip(0.3)
    door1: Bool = flip(0.3)
    door2: Bool = flip(0.3)
    door3: Bool = flip(0.3)
    door4: Bool = flip(0.3)
    door5: Bool = flip(0.3)
    door6: Bool = flip(0.3)
    door7: Bool = flip(0.3)
    pos: Cell = 0
    right: Bool = True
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
                            if pos < 7:
                                pos = pos + 1
                            else:
                                right = False
                        else:
                            if pos > 0:
                                pos = pos - 1
                            else:
                                right = True
                    moved = ok
        # The door at the robot's cell, from the map being learned.
        at_door: Bool = door0 if pos == 0 else (door1 if pos == 1 else (door2 if pos == 2 else (
            door3 if pos == 3 else (door4 if pos == 4 else (door5 if pos == 5 else (
                door6 if pos == 6 else door7))))))
        if at_door:
            door_open: Bool = flip(0.5)
            sensed: Bool = flip(0.95 if door_open else 0.6)
        else:
            texture: Texture = sample([0.6, 0.3, 0.1])
            sensed: Bool = flip(0.02 if texture == 0 else (0.2 if texture == 1 else 0.5))
        condition(sensed == r)
    return door0, door1, door2, door3, door4, door5, door6, door7


if __name__ == "__main__":
    dist = slam(READINGS)
    doors = [float(marginal(dist, k)[1]) for k in range(8)]
    print("P(door at cell 0), ..., P(door at cell 7):", np.round(doors, 10).tolist())
