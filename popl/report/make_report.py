"""Write the report of a run: the paper's figures and Table 1, from RESULTS.

    python report/make_report.py RESULTS

Writes RESULTS/report/: the figure sources and ``report.tex`` (copied from this directory),
``data/*.csv`` (the plotted data), ``table1.tex`` and ``limits.tex`` (the time limits, from
the runs' logs). ``make report`` then typesets ``report.tex``. A plot whose runs are
missing from RESULTS is drawn empty, and a network that PAL did not run is left out of
Table 1.

What is plotted:

* PAL's time is the model's compile and first call, after an unrelated warm-up
  (``first_query_s``); "warm" is its compile and a later call (``compile_s`` +
  ``repeated_s``).
* Dice's time is its compilation and answer to the query inside its process, without its
  start-up (``first_query_s``, which ``dice -time-phases`` reports).
* Pyro's time is its first query after an unrelated warm-up (``first_query_s``); memo's is
  its first call, which compiles (``cold_s``).
* Figure 11's memory row is what the compiled program allocates on the CPU, its output and
  temporaries, from XLA's buffer assignment (``xla_memory.py``).
* Figure 12's PAL/XLA runs on the GPU, or on the CPU when the run had no GPU; its memory
  panels are PAL/XLA's measured peak (GPU memory, or the growth of resident memory) and, as
  N-joint, PAL's static estimate of its largest array at every size the sweep reached
  (``static_peak_bytes``).
* The microbenchmarks' compile time for BayesTensor is its compiler after a warm-up plus
  Python's parse of the source it emits; inference is the program's first call; program
  size is ``program_bytes``.

Table 1 gives PAL/NumPy's compile, first call and peak memory during the calls
(``peak_inference_rss_bytes``), the same without eager marginalization, Dice's compilation
and inference (``compile_s`` and ``first_call_s``) and Pyro's first query. The speedups the
paper quotes follow the table.
"""

import csv
import math
import re
import shutil
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = ["report.tex", "preamble.tex", "markov.tex", "grid.tex", "natlist.tex", "micro.tex", "slam.tex"]
MIB = 2**20
MARKOV = ["caesar", "diamond", "ladder", "dicefig1", "casino", "slam"]
GRIDS = {"grid-link": "link", "grid-router": "router"}
MICRO = ["value-expansion", "unbalanced", "nested-observe"]
NETWORKS = ["cancer", "survey", "alarm", "insurance", "hepar2", "pigs", "water", "munin", "andes", "link",
            "diabetes", "hailfinder"]


def read(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open())) if path.exists() else []


def by_length(path: Path) -> dict[int, dict]:
    return {int(r["L"]): r for r in read(path) if r["status"] == "ok"}


def num(row: dict | None, key: str) -> float | None:
    if row is None or row.get(key) in (None, ""):
        return None
    return float(row[key])


def total(*values: float | None) -> float | None:
    return None if any(v is None for v in values) else sum(values)


def mib(value: float | None) -> float | None:
    return None if value is None else value / MIB


def cell(v) -> str:
    return "" if v is None else v if isinstance(v, (int, str)) else f"{v:.6g}"


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    """Rows whose values are all missing are left out; the header is always written."""
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows([cell(v) for v in row] for row in rows if any(v is not None for v in row[1:]))


def curve(path: Path, *columns) -> list[list]:
    """One row per length that ran: the length, then each column, a function of the row."""
    return [[L, *(f(r) for f in columns)] for L, r in sorted(by_length(path).items())]


def first_query(r: dict) -> float | None:
    return num(r, "first_query_s")


def warm(r: dict) -> float | None:
    return total(num(r, "compile_s"), num(r, "repeated_s"))


def merged(*columns: dict[int, float | None]) -> list[list]:
    lengths = sorted(set().union(*columns))
    return [[L, *(c.get(L) for c in columns)] for L in lengths]


def column(path: Path, f) -> dict[int, float | None]:
    return {L: f(r) for L, r in by_length(path).items()}


def markov_data(results: Path, data: Path) -> None:
    for suite in MARKOV:
        d = results / suite
        write_csv(data / f"markov-{suite}-xla.csv", ["length", "cold", "warm"],
                  curve(d / "pal-xla-cpu-unrelated.csv", first_query, warm))
        write_csv(data / f"markov-{suite}-dice.csv", ["length", "time"], curve(d / "dice.csv", first_query))
        write_csv(data / f"markov-{suite}-pyro.csv", ["length", "time"], curve(d / "pyro-cpu-warm.csv", first_query))
        # What the compiled program allocates, in KiB; the inputs (casino's rolls) are the
        # data, not the work, and are left out.
        write_csv(data / f"markov-{suite}-xla-mem.csv", ["length", "kib"],
                  [[int(r["L"]), (int(r["output_bytes"]) + int(r["temp_bytes"])) / 1024]
                   for r in read(d / "pal-xla-cpu-memory.csv")])
    write_csv(data / "markov-slam-xla-gpu.csv", ["length", "cold", "warm"],
              curve(results / "slam" / "pal-xla-gpu-unrelated.csv", first_query, warm))
    write_csv(data / "markov-dicefig1-memo.csv", ["length", "time"],
              curve(results / "dicefig1" / "memo-cpu.csv", lambda r: num(r, "cold_s")))


def static_mib(path: Path) -> dict[int, float]:
    """PAL's static estimate of its largest array at every length the sweep reached, whether
    or not the run then succeeded."""
    return {int(r["L"]): mib(num(r, "static_peak_bytes")) for r in read(path) if num(r, "static_peak_bytes")}


def grid_device(results: Path) -> str:
    """Where the grids ran PAL/XLA: ``gpu``, or ``cpu`` when the run had no GPU."""
    return "gpu" if any((results / s / "pal-xla-gpu-unrelated.csv").exists() for s in GRIDS) else "cpu"


def peak_mib(row: dict) -> float | None:
    return mib(num(row, "peak_gpu_bytes") or num(row, "peak_rss_bytes"))


def grid_data(results: Path, data: Path) -> None:
    device = grid_device(results)
    for suite, name in GRIDS.items():
        d = results / suite
        xla, nm = d / f"pal-xla-{device}-unrelated.csv", d / f"pal-xla-{device}-nomarg-unrelated.csv"
        write_csv(data / f"grid-{name}-xla.csv", ["length", "marg", "nomarg"],
                  merged(column(xla, first_query), column(nm, first_query)))
        write_csv(data / f"grid-{name}-xla-mem.csv", ["length", "marg", "nomarg"],
                  merged(column(xla, peak_mib), column(nm, peak_mib)))
        write_csv(data / f"grid-{name}-njoint.csv", ["length", "marg", "nomarg"],
                  merged(static_mib(xla), static_mib(nm)))
        write_csv(data / f"grid-{name}-numpy.csv", ["length", "time"], curve(d / "pal-numpy-unrelated.csv", first_query))
        write_csv(data / f"grid-{name}-dice.csv", ["length", "time"], curve(d / "dice.csv", first_query))
        write_csv(data / f"grid-{name}-pyro.csv", ["length", "time"], curve(d / "pyro-cpu-warm.csv", first_query))


def natlist_data(results: Path, data: Path) -> None:
    for tool in ("pal", "dice", "pyro"):
        source, target = results / "natlist" / f"{tool}_loss.csv", data / f"natlist-{tool}.csv"
        if source.exists():
            shutil.copyfile(source, target)
        else:
            write_csv(target, ["epoch", "loss", "time"], [])


def kib(row: dict | None) -> float | None:
    value = num(row, "program_bytes")
    return None if value is None else value / 1024


def micro_data(results: Path, data: Path) -> None:
    for suite in MICRO:
        bt = by_length(results / suite / "bayestensor-cpu.csv")
        pal = by_length(results / suite / "pal-numpy-unrelated.csv")
        write_csv(data / f"micro-{suite}.csv",
                  ["size", "btcompile", "btinfer", "palcompile", "palinfer", "btkb", "palkb"],
                  [[n, total(num(bt.get(n), "compile_s"), num(bt.get(n), "parse_s")),
                    num(bt.get(n), "first_call_s"), num(pal.get(n), "compile_s"),
                    num(pal.get(n), "first_call_s"), kib(bt.get(n)), kib(pal.get(n))]
                   for n in sorted(bt.keys() | pal.keys())])


# ---------------------------------------------------------------------------
# Time limits, from the command line each log begins with
# ---------------------------------------------------------------------------

def timeouts(logs: list[Path]) -> set[int]:
    found = set()
    for log in logs:
        if log.exists():
            with log.open() as f:
                m = re.search(r"--timeout (\d+)", f.readline())
            if m:
                found.add(int(m.group(1)))
    return found


def limit(seconds: set[int]) -> str:
    if not seconds:
        return "--"
    def one(s: int) -> str:
        return f"\\SI{{{s // 60}}}{{min}}" if s % 60 == 0 else f"\\SI{{{s}}}{{s}}"
    return " to ".join(one(s) for s in sorted(seconds))


def limits_tex(results: Path) -> str:
    def logs(suites) -> list[Path]:
        return [log for s in suites for log in (results / s).glob("*.log")
                if not log.name.startswith("bayestensor")]
    macros = {
        "MarkovLimit": limit(timeouts(logs(MARKOV))),
        "GridLimit": limit(timeouts(logs(GRIDS))),
        "BayesLimit": limit(timeouts(logs(["bayes"]))),
        "GridXLA": {"gpu": "on the GPU; (c) and (d) give its peak GPU memory",
                    "cpu": "on the CPU; (c) and (d) give the growth of its resident memory"}[grid_device(results)],
    }
    return "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())


# ---------------------------------------------------------------------------
# Table 1
# ---------------------------------------------------------------------------

def fmt_time(v: float | None) -> str:
    """Three significant digits, positional (siunitx's S columns align on the point)."""
    if v is None:
        return "{--}"
    if v >= 1000:
        return f"{v:.0f}"
    decimals = max(0, 2 - math.floor(math.log10(v)))
    return f"{v:.{decimals}f}"


def fmt_mem(b: float | None) -> str:
    if b is None:
        return "{--}"
    if b >= MIB:
        return f"{b / MIB:.1f}\\,MB"
    return f"{max(1, round(b / 1024))}\\,KB"


def dice_cells(rows: list[dict]) -> tuple[str, tuple[float, float] | None]:
    """Dice's cells for one network, and its compilation and inference times when it
    finished."""
    statuses = {r["status"] for r in rows}
    if statuses == {"ok"} and all(r.get("compile_s") and r.get("first_call_s") for r in rows):
        comp, inf = num(rows[0], "compile_s"), num(rows[0], "first_call_s")
        return f"{fmt_time(comp)} & {fmt_time(inf)}", (comp, inf)
    if statuses == {"timeout"}:
        # Compiled, then out of time in inference; or out of time while compiling.
        comp = num(rows[0], "compile_s")
        return (f"{fmt_time(comp)} & {{\\TO}}" if comp is not None else "{\\TO} &"), None
    if statuses == {"oom"}:
        return "\\multicolumn{2}{c|}{\\OOM}", None
    return ("\\multicolumn{2}{c|}{" + status_tex(", ".join(sorted(statuses))) + "}" if rows else " & "), None


def status_tex(status: str) -> str:
    return status.replace("_", "\\_")


def geomean(values: list[float]) -> float:
    return math.exp(statistics.mean(math.log(v) for v in values))


def table1(results: Path) -> tuple[str, str]:
    """Table 1's rows, and the summary that follows the table."""
    def by_network(name: str) -> dict[str, dict]:
        return {r["network"]: r for r in read(results / "bayes" / name)}
    pal, nm = by_network("pal-numpy-unrelated.csv"), by_network("pal-numpy-nomarg-unrelated.csv")
    dice, pyro = by_network("dice.csv"), by_network("pyro-cpu-warm.csv")
    lines, speedups, ratios = [], [], []
    for net in NETWORKS:
        p = pal.get(net)
        if p is None:
            continue
        if p["status"] != "ok":
            lines.append(f"{net.capitalize():<11}& \\multicolumn{{3}}{{c|}}{{{status_tex(p['status'])}}} & & & & & \\\\")
            continue
        comp, inf = num(p, "compile_s"), num(p, "first_call_s")
        cells = f"{fmt_time(comp)} & {fmt_time(inf)} & {fmt_mem(num(p, 'peak_inference_rss_bytes'))}"
        n = nm.get(net)
        if n is None:
            nm_cells = " & "
        elif n["status"] == "ok":
            nm_cells = f"{fmt_time(num(n, 'first_call_s'))} & {fmt_mem(num(n, 'peak_inference_rss_bytes'))}"
        else:
            nm_cells = "\\multicolumn{2}{c|}{" + ("\\OOM" if n["status"] == "oom" else status_tex(n["status"])) + "}"
        d_cells, d_times = dice_cells([dice[net]] if net in dice else [])
        if d_times is not None:
            speedups.append(sum(d_times) / (comp + inf))
        y = pyro.get(net)
        if y is None:
            pyro_cell = ""
        elif y["status"] == "ok":
            pyro_cell = fmt_time(first_query(y))
            ratios.append(first_query(y) / (comp + inf))
        else:
            pyro_cell = {"timeout": "{\\TO}", "fail:dim_cap": "{\\DIM}"}.get(y["status"], f"{{{status_tex(y['status'])}}}")
        lines.append(f"{net.capitalize():<11}& {cells} & {nm_cells} & {d_cells} & {pyro_cell} \\\\")

    def summary(what: str, values: list[float]) -> str:
        if not values:
            return ""
        return (f"{what}: geometric mean {geomean(values):.1f}$\\times$ over {len(values)} networks, "
                f"from {min(values):.1f}$\\times$ to {max(values):.1f}$\\times$.\n")
    text = (summary("Speedup over Dice, comp.\\ + inf.", speedups)
            + summary("Pyro's first query over \\PLang's comp.\\ + inf.", ratios))
    return "\n".join(lines), text


TABLE1 = r"""\begin{table}
\fontsize{7.5}{8.0}\selectfont
\caption{Performance of \PLang, Dice, and Pyro on Bayesian networks.
For \PLang/NumPy and Dice we report
compilation (\emph{comp.}) and inference (\emph{inf.}) time separately.
\emph{peak mem.}\ is the measured peak resident memory during inference.
The \emph{no marg.}\ columns report inference time and measured peak memory
with eager marginalization disabled.
\TO: did not finish within \BayesLimit.
\OOM: ran out of memory.
\DIM: Pyro requires more tensor dimensions than PyTorch supports.
An empty cell: not run.}
\centering
\begin{adjustbox}{max width=\linewidth}
\sisetup{group-digits=false}
\begin{tabular}{l|S[table-format=1.6]S[table-format=1.6]r|S[table-format=1.6]r|S[table-format=2.6]S[table-format=1.6]|S[table-format=1.6]}
\toprule
\multirow{2}{*}{benchmark}
 & \multicolumn{3}{c|}{\PLang/NumPy}
 & \multicolumn{2}{c|}{no marg.}
 & \multicolumn{2}{c|}{Dice}
 & {\multirow{2}{*}{Pyro (s)}} \\
 & {comp.\ (s)} & {inf.\ (s)} & {peak mem.} & {inf.\ (s)} & {peak mem.} & {comp.\ (s)} & {inf.\ (s)} & \\
\midrule
ROWS
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
SUMMARY"""


def main() -> None:
    results = Path(sys.argv[1]).resolve()
    out = results / "report"
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    for name in SOURCES:
        shutil.copyfile(HERE / name, out / name)
    markov_data(results, data)
    grid_data(results, data)
    natlist_data(results, data)
    micro_data(results, data)
    (out / "limits.tex").write_text(limits_tex(results))
    rows, summary = table1(results)
    (out / "table1.tex").write_text(TABLE1.replace("ROWS", rows).replace("SUMMARY", summary))
    print(out / "report.tex")


if __name__ == "__main__":
    main()
