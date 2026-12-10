import argparse

from rolls import simulate

parser = argparse.ArgumentParser()
parser.add_argument("--len", type=int, required=True)
args = parser.parse_args()

# The same distribution as gen_pal.py's program, in Dice's idiom (as in caesar's
# gen_dice.py): one step per roll, unrolled, with the branch on `cheating` inside the step.
# The honest dealer never holds the loaded die, so it rolls the fair die throughout.
header = """fun step(cheating: bool, loaded: bool, r: int(3)) {
    let now = if cheating then (if loaded then flip 0.9 else flip 0.05) else false in
    let roll = if now then discrete(0.1, 0.1, 0.1, 0.1, 0.1, 0.5)
               else discrete(1/6, 1/6, 1/6, 1/6, 1/6, 1/6) in
    let tmp = observe roll == r in
    now
}
let cheating = flip 0.5 in
let loaded = false in"""

print(header)
for r in simulate(args.len):
    print(f"let loaded = step(cheating, loaded, int(3, {r})) in")
print("cheating")
