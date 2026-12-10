import argparse

from readings import CELLS, DOOR, simulate

parser = argparse.ArgumentParser()
parser.add_argument("--len", type=int, required=True)
args = parser.parse_args()

# The same distribution as gen_pal.py's program, in Dice's idiom (as in casino's gen_dice.py):
# the map's doors are flips drawn once and passed to every step; one step per reading,
# unrolled. Dice has no early exit, so each attempt's flip is drawn and counts only if no
# earlier attempt succeeded; a flip that does not count sums out to 1.
W = max(1, (CELLS - 1).bit_length())  # the width of a cell's integer
LAST = CELLS - 1
UNIFORM = ", ".join([str(1 / CELLS)] * CELLS)
DOORS = [f"door{c}" for c in range(CELLS)]


def cell(c: int) -> str:
    return f"int({W}, {c})"


def attempt(k: int, pos: str, right: str, moved: str) -> str:
    """Attempt k: on success (and no earlier success), a cell in the direction, or a turn."""
    go = f"ok{k}" if moved == "false" else f"(!{moved} && ok{k})"
    return f"""    let ok{k} = flip 0.8 in
    let p{k} = if {go} then (if {right} then (if {pos} < {cell(LAST)} then {pos} + {cell(1)} else {pos})
                            else (if {pos} > {cell(0)} then {pos} - {cell(1)} else {pos})) else {pos} in
    let d{k} = if {go} then (if {right} then {pos} < {cell(LAST)} else !({pos} > {cell(0)})) else {right} in
    let m{k} = {"ok" + str(k) if moved == "false" else f"({moved} || ok{k})"} in"""


lookup = DOORS[-1]
for c in range(CELLS - 2, -1, -1):
    lookup = f"if newpos == {cell(c)} then {DOORS[c]} else ({lookup})"

params = ", ".join(f"{d}: bool" for d in DOORS)
step = f"""fun step(pos: int({W}), right: bool, r: bool, {params}) {{
    let kidnapped = flip 0.01 in
    let fresh = discrete({UNIFORM}) in
{attempt(1, "pos", "right", "false")}
{attempt(2, "p1", "d1", "m1")}
{attempt(3, "p2", "d2", "m2")}
    let newpos = if kidnapped then fresh else p3 in
    let newright = if kidnapped then right else d3 in
    let door = {lookup} in
    let door_open = flip 0.5 in
    let texture = discrete(0.6, 0.3, 0.1) in
    let sensed = if door then (if door_open then flip 0.95 else flip 0.6)
                 else (if texture == int(2, 0) then flip 0.02
                       else (if texture == int(2, 1) then flip 0.2 else flip 0.5)) in
    let tmp = observe (if r then sensed else !sensed) in
    (newpos, newright)
}}"""

print(step)
for d in DOORS:
    print(f"let {d} = flip {DOOR} in")
print(f"let pos = {cell(0)} in")
print("let right = true in")
args_doors = ", ".join(DOORS)
for r in simulate(args.len):
    print(f"let s = step(pos, right, {'true' if r else 'false'}, {args_doors}) in")
    print("let pos = fst s in")
    print("let right = snd s in")
print("pos")
