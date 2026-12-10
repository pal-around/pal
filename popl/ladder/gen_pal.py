import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--len", type=int, required=True)
args = parser.parse_args()

# Setup
print("""from pal import Bool, pal, time_execution

@pal
def ladder():""")

# Function body
print("    s1: Bool = True")
print("    s2: Bool = False")
print("")
print(f"    for _ in range({args.len}):")
print("        if s1:")
print("            flip: Bool = sample([0.999, 0.001])")
print("            if flip:")
print("                s1 = False")
print("                s2 = False")
print("            else:")
print("                f: Bool = sample(0.5)")
print("                s1 = f")
print("                s2 = not f")
print("        elif s2:")
print("            f: Bool = sample(0.5)")
print("            s1 = f")
print("            s2 = not f")
print("        else:")
print("            s1 = False")
print("            s2 = False")
print("")
print("    ret: Bool = s1 and not s2")
print("    return ret")
print("")

# Timing
print("time_execution(ladder)")
print("time_execution(ladder)")
