import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--len", type=int, required=True)
args = parser.parse_args()

# Setup
print("""from pal import Bool, pal, time_execution

@pal
def diamond():""")

# Function body
print("    s1: Bool = True")
print(f"    for _ in range({args.len}):")
print("        route: Bool = sample(0.5)")
print("        if route:")
print("            s2 = s1")
print("        else:")
print("            s2: Bool = False")
print("        if route:")
print("            s3: Bool = False")
print("        else:")
print("            s3 = s1")
print("        keep: Bool = sample([0.001, 0.999])")
print("        s1 = s2 or (s3 and keep)")
print("    return s1")

# Timing
print("time_execution(diamond)")
print("time_execution(diamond)")
