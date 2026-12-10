import argparse

from readings import CELLS, DOOR, simulate

parser = argparse.ArgumentParser()
parser.add_argument("--len", type=int, required=True)
args = parser.parse_args()

last = CELLS - 1
doors = [f"door{c}" for c in range(CELLS)]
# The door at the robot's cell, from the map: PAL reads a variable, not an array, so the
# lookup is a chain of conditionals on the cell.
lookup = doors[-1]
for c in range(CELLS - 2, -1, -1):
    lookup = f"{doors[c]} if pos == {c} else ({lookup})"

# Setup. The readings are a module-level constant before the model, so every call reads them.
print(f"""import numpy as np

from pal import Bool, Fin, pal, time_execution

Cell = Fin({CELLS})
Texture = Fin(3)
READINGS = np.array({simulate(args.len)}, dtype=np.int64)

@pal
def slam(readings):""")

# Function body: examples/slam.py's model, on a corridor of CELLS cells.
print("\n".join(f"    {d}: Bool = flip({DOOR})" for d in doors))
print(f"""    pos: Cell = 0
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
                            if pos < {last}:
                                pos = pos + 1
                            else:
                                right = False
                        else:
                            if pos > 0:
                                pos = pos - 1
                            else:
                                right = True
                    moved = ok
        at_door: Bool = {lookup}
        if at_door:
            door_open: Bool = flip(0.5)
            sensed: Bool = flip(0.95 if door_open else 0.6)
        else:
            texture: Texture = sample([0.6, 0.3, 0.1])
            sensed: Bool = flip(0.02 if texture == 0 else (0.2 if texture == 1 else 0.5))
        condition(sensed == r)
    return pos""")

# Timing
print("time_execution(slam, READINGS)")
print("time_execution(slam, READINGS)")
