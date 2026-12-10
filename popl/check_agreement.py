"""Check a results directory: do the tools agree, and did every run do what it should?

    python check_agreement.py RESULTS_ROOT [--tol 1e-6] [--dtype float64] [--dice-cmd dice]

Reads every ``<suite>/<tool-backend>.csv`` under RESULTS_ROOT and checks:

* every row's status is the one ``expected.py`` predicts (``ok`` unless listed), except
  where a size sweep stops: a timeout or running out of memory there, and the sizes skipped
  after it, are the sweep's limit, reported as a note;
* for each case, every successful row's distribution agrees with every other within
  ``--tol`` (shorter vectors are padded with zeros: Dice sizes integers in bits);
* the few answers known in closed form have their known values;
* PAL and BayesTensor rows ran at ``--dtype`` (BayesTensor: every table and the answer);
  GPU rows ran on a GPU;
* the timing columns each tool reports are filled in;
* Dice ran exactly as ``--dice-cmd`` (from the ``dice command:`` line of its log).

Writes ``agree.csv`` (one line per case) to RESULTS_ROOT, prints every problem, and
exits nonzero if there is one.
"""

import argparse
import csv
import itertools
import re
import sys
from collections import defaultdict
from pathlib import Path

from expected import expected_status

# Closed-form answers: (suite, case_id) -> {index: probability}.
KNOWN = {
    ("dicefig1", "l1"): {0: 0.61},       # P(False) = 0.9*0.6 + 0.1*0.7
    ("diamond", "l1"): {0: 0.0005},      # route 0 and keep false
    ("ladder", "l1"): {0: 0.5005},       # 0.001 + 0.999 * 0.5
    ("caesar", "l1"): {0: 0.0212962},
    ("bayes", "cancer"): {0: 0.208141, 1: 0.791859},
    ("bayes", "survey"): {0: 0.561834},
}

# Statuses that end a size sweep (or follow its end) without being an error.
LIMITS = ("timeout", "oom", "skipped")

def closed_form(suite: str, case_id: str) -> dict[int, float]:
    """KNOWN's answers, and the microbenchmarks' at every size: value expansion returns 0
    with probability 1/2 + 1/(2N) and each other value with 1/(2N); the unbalanced chain of
    N coins returns 1 with probability 2^-N; the observation nested N deep leaves y = 1 with
    probability 1 / (2 - 2^-N)."""
    if suite == "value-expansion":
        n = int(case_id[1:])
        return {0: 0.5 + 0.5 / n, **{i: 0.5 / n for i in range(1, n)}}
    if suite == "unbalanced":
        n = int(case_id[1:])
        return {0: 1 - 0.5 ** n, 1: 0.5 ** n}
    if suite == "nested-observe":
        n = int(case_id[1:])
        return {0: 1 - 1 / (2 - 0.5 ** n), 1: 1 / (2 - 0.5 ** n)}
    return KNOWN.get((suite, case_id), {})


# Columns each tool must fill for an ok row (Pyro: cold_s, or first_query_s after a warm-up).
REQUIRED_TIMINGS = {
    "pal": ("first_query_s", "repeated_s"),
    "dice": ("process_s",),
    "pyro": ("repeated_s",),
    "memo": ("cold_s", "repeated_s"),
    "bayestensor": ("first_query_s", "repeated_s"),
}


def vector(text: str) -> list[float]:
    return [float(t) for t in text.split()]


def max_diff(a: list[float], b: list[float]) -> float:
    n = max(len(a), len(b))
    a, b = a + [0.0] * (n - len(a)), b + [0.0] * (n - len(b))
    return max(abs(x - y) for x, y in zip(a, b))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--dtype", default="float64")
    ap.add_argument("--dice-cmd", default="dice")
    a = ap.parse_args()

    problems: list[str] = []
    cases: dict[tuple[str, str], list[dict]] = defaultdict(list)
    # xla_memory.py's *-memory.csv files are compile-only measurements, not bench rows.
    csvs = sorted(p for p in a.root.glob("*/*.csv")
                  if p.parent.name != "natlist" and not p.name.endswith("-memory.csv"))
    if not csvs and not (a.root / "natlist").is_dir():
        print(f"no results under {a.root}")
        return 1

    for path in csvs:
        with path.open() as f:
            for row in csv.DictReader(f):
                row["_label"] = path.stem
                cases[(row["suite"], row["case_id"])].append(row)

    for log in sorted(p for p in a.root.glob("*/dice.log") if p.parent.name != "natlist"):
        m = re.search(r"dice command: (.*)$", log.read_text(), re.M)
        if m is None or m.group(1).strip() != a.dice_cmd:
            problems.append(f"{log}: Dice did not run as '{a.dice_cmd}' ({m.group(1) if m else 'no command line'})")

    agree_rows = []
    limits: list[str] = []
    for (suite, case_id), rows in sorted(cases.items()):
        where = f"{suite}/{case_id}"
        for row in rows:
            who = f"{where} [{row['_label']}]"
            expected = expected_status(suite, case_id, row["tool"], row["_label"])
            if row["status"] != expected:
                if row.get("L") and row["status"] in LIMITS:
                    if row["status"] != "skipped":
                        limits.append(f"{row['_label']} on {suite} stops at {case_id}: {row['status']}")
                else:
                    problems.append(f"{who}: status {row['status']}, expected {expected}"
                                    f" ({row['error_message']})")
            if row["status"] != "ok":
                continue
            if row["tool"] in ("pal", "bayestensor") and row["dtype"] != a.dtype:
                problems.append(f"{who}: dtype {row['dtype']}, expected {a.dtype}")
            if row["backend"] in ("xla-gpu", "cuda") and "cuda" not in row["device"].lower():
                problems.append(f"{who}: ran on {row['device']}, not a GPU")
            for col in REQUIRED_TIMINGS.get(row["tool"], ()):
                if not row.get(col):
                    problems.append(f"{who}: {col} is empty")
            if row["tool"] == "pyro" and not (row.get("cold_s") or row.get("first_query_s")):
                problems.append(f"{who}: cold_s and first_query_s are both empty")
            if row.get("allmarg_maxdiff") and float(row["allmarg_maxdiff"]) > 1e-9:
                problems.append(f"{who}: single-marginal and all-marginals differ by {row['allmarg_maxdiff']}")

        ok = [r for r in rows if r["status"] == "ok"]
        worst = 0.0
        for r1, r2 in itertools.combinations(ok, 2):
            d = max_diff(vector(r1["answer"]), vector(r2["answer"]))
            worst = max(worst, d)
            if d > a.tol:
                problems.append(f"{where}: {r1['_label']} and {r2['_label']} differ by {d:.3g}")
        for r in ok:
            v = vector(r["answer"])
            for i, p in closed_form(suite, case_id).items():
                if abs(v[i] - p) > a.tol:
                    problems.append(f"{where} [{r['_label']}]: P({i}) = {v[i]:.9g}, known to be {p}")
        agree_rows.append({"suite": suite, "case_id": case_id,
                           "ok": " ".join(sorted(r["_label"] for r in ok)),
                           "failed": " ".join(sorted(f"{r['_label']}:{r['status']}" for r in rows
                                                     if r["status"] != "ok")),
                           "max_diff": f"{worst:.3g}" if len(ok) > 1 else ""})

    notes: list[str] = sorted(limits)
    natlist = a.root / "natlist"
    if natlist.is_dir():
        curves = {}
        for name in ("pal_loss.csv", "dice_loss.csv"):
            path = natlist / name
            if not path.exists():
                problems.append(f"natlist: {name} missing")
                continue
            with path.open() as f:
                losses = [float(r["loss"]) for r in csv.DictReader(f)]
            if not losses or any(x != x or x in (float("inf"), float("-inf")) for x in losses):
                problems.append(f"natlist: {name} has no losses or non-finite ones")
            else:
                curves[name] = losses
        if len(curves) == 2:
            # Same objective, same start, same gradient-descent update: the two curves are
            # the same sequence of losses, epoch by epoch.
            pal, dice = curves["pal_loss.csv"], curves["dice_loss.csv"]
            worst = max(abs(x - y) / max(abs(y), 1.0) for x, y in zip(pal, dice))
            notes.append(f"natlist: {min(len(pal), len(dice))} epochs compared, "
                         f"largest relative difference {worst:.3g}")
            if worst > a.tol:
                problems.append(f"natlist: PAL and Dice losses differ by up to {worst:.3g} (relative)")

    with (a.root / "agree.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["suite", "case_id", "ok", "failed", "max_diff"])
        writer.writeheader()
        writer.writerows(agree_rows)

    print(f"{len(cases)} cases, {sum(len(r) for r in cases.values())} rows checked")
    for n in notes:
        print("NOTE:", n)
    for p in problems:
        print("PROBLEM:", p)
    print("all checks passed" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
