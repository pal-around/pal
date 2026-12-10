import argparse

from rolls import simulate

parser = argparse.ArgumentParser()
parser.add_argument("--len", type=int, required=True)
args = parser.parse_args()

# Setup. The rolls are a module-level constant before the model, so every call reads them.
print(f"""import numpy as np

from pal import Bool, Fin, pal, time_execution

Face = Fin(6)  # the faces 1..6 as 0..5
ROLLS = np.array({simulate(args.len)}, dtype=np.int64)

@pal
def casino(rolls, switch=0.05, back=0.1):""")

# Function body: the program of the paper's Section 2.
print("""    cheating: Bool = sample(0.5)
    if cheating:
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
    return cheating""")

# Timing
print("time_execution(casino, ROLLS)")
print("time_execution(casino, ROLLS)")
