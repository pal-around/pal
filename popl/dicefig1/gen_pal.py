import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--len", type=int, required=True)
args = parser.parse_args()

# Setup
print("""from pal import Bool, pal, time_execution

@pal
def dicefig1():""")

# Function body
print("    y: Bool = sample([0.9, 0.1])")
print(f"    for _ in range({args.len}):")
print("        if y:")
print("            y = sample([0.7, 0.3])")
print("        else:")
print("            y = sample([0.6, 0.4])")
print("    return y")

# Timing
print("time_execution(dicefig1)")
print("time_execution(dicefig1)")
