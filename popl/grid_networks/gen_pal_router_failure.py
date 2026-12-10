import argparse


def create_program(args: argparse.Namespace) -> str:
    if args.n <= 0 or args.m <= 0:
        raise ValueError("n and m must be positive integers")

    if not all(0 <= p <= 1 for p in args.p_init):
        raise ValueError("p_init values must be between 0 and 1")
    if not all(0 <= p <= 1 for p in args.p_edge):
        raise ValueError("p_edge values must be between 0 and 1")
    if not all(0 <= p <= 1 for p in args.p_inner):
        raise ValueError("p_inner values must be between 0 and 1")

    lines = []

    # Setup
    lines.append("from pal import pal, time_execution, Bool")
    lines.append("")
    lines.append("@pal")
    lines.append("def grid_network():")

    # Function body: conn_j is whether column j of the current row is reached.
    lines.append(f"    conn_1: Bool = sample([1 - {args.p_init[0]}, {args.p_init[0]}])")

    for j in range(2, args.m + 1):
        lines.append(f"    if conn_{j - 1}:")
        lines.append(f"        conn_{j}: Bool = sample([1 - {args.p_edge[0]}, {args.p_edge[0]}])")
        lines.append("    else:")
        lines.append(f"        conn_{j}: Bool = sample([1 - {args.p_edge[1]}, {args.p_edge[1]}])")

    if args.n > 1:
        # Each step computes the next row from the current one, then makes it current.
        lines.append("")
        lines.append(f"    for _ in range({args.n - 1}):")
        lines.append("        if conn_1:")
        lines.append(f"            next_conn_1: Bool = sample([1 - {args.p_edge[0]}, {args.p_edge[0]}])")
        lines.append("        else:")
        lines.append(f"            next_conn_1: Bool = sample([1 - {args.p_edge[1]}, {args.p_edge[1]}])")

        for j in range(2, args.m + 1):
            lines.append(f"        if next_conn_{j - 1}:")
            lines.append(f"            if conn_{j}:")
            lines.append(f"                next_conn_{j}: Bool = sample([1 - {args.p_inner[0]}, {args.p_inner[0]}])")
            lines.append("            else:")
            lines.append(f"                next_conn_{j}: Bool = sample([1 - {args.p_inner[1]}, {args.p_inner[1]}])")
            lines.append("        else:")
            lines.append(f"            if conn_{j}:")
            lines.append(f"                next_conn_{j}: Bool = sample([1 - {args.p_inner[2]}, {args.p_inner[2]}])")
            lines.append("            else:")
            lines.append(f"                next_conn_{j}: Bool = sample([1 - {args.p_inner[3]}, {args.p_inner[3]}])")

        lines.append("")
        for j in range(1, args.m + 1):
            lines.append(f"        conn_{j} = next_conn_{j}")

    lines.append("")
    lines.append(f"    return conn_{args.m}")

    # Timing
    lines.append("")
    lines.append("time_execution(grid_network)")
    lines.append("time_execution(grid_network)")

    return "\n".join(lines)


parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, required=True)
parser.add_argument("--m", type=int, required=True)
parser.add_argument("--p-init", type=float, nargs=1, required=True)
parser.add_argument("--p-edge", type=float, nargs=2, required=True)
parser.add_argument("--p-inner", type=float, nargs=4, required=True)
args = parser.parse_args()

print(create_program(args))
