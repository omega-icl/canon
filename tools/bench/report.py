#!/usr/bin/env python3
# Copyright (C) Benoit Chachuat, Imperial College London.
# All Rights Reserved.
# This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
"""report.py -- tables from the results of bench.py (see README.md here).

    python tools/bench/report.py OUT [OUT2 ...] [--detail] [--no-file] [options]

OUT is an output directory of bench.py, or a results.csv; several are read together (a later row replaces an
earlier one for the same model and configuration).  Prints, and writes to OUT/report.md unless --no-file:

1. Checks -- correctness before speed.  With the reference values of the models (best known primal and dual
   bounds, from MINLPLib), for a minimization (mirrored for a maximization):
     BOUND_ABOVE_REF     the bound of CANON is above the best known solution: an invalid relaxation is suspected
     INC_BELOW_REFDUAL   the incumbent is below the best known dual bound: the point is infeasible, or the
                         reference is wrong
     WRONG_OPTIMUM       status SUCCESSFUL with an incumbent that is not the known optimum within the tolerances
     INFEASIBLE_BUT_REF  status INFEASIBLE for a model with a known solution
     INC_BELOW_REF       the incumbent improves on the best known solution (not an error in itself)
     SENSE_DIFFERS       the model was read as a minimization and the reference is for a maximization, or the
                         reverse: the other checks of the run mean nothing
   and without any reference:
     BOUND_ABOVE_INC     the bound of one configuration is above the incumbent of another on the same model
     BOUND_ABOVE_OWN_INC the bound is above the incumbent of the same run, beyond the tolerances
   then the runs that failed: ERROR, CRASHED, KILLED, FAILED, ABORTED.
2. Summary by configuration: outcomes, times, gaps.  A run counts as solved with status SUCCESSFUL; the time of a
   run that is not solved is its time limit.  Times are shifted geometric means (shift --shift, default 1 s) over
   the models that every configuration of the table ran.
3. Each configuration against its baseline, on the models both ran: solved by one only, faster or slower, and
   for the runs that neither solved, gaps and final bounds (the root bounds of a campaign with --key MAXITER=1).
4. With --detail, one line per model and configuration.

Options:
    --ref-rtol R  --ref-atol A   tolerance of the comparisons with reference values and between runs
                                 (default 1e-4 relative, 1e-6 absolute)
    --opt-rtol R  --opt-atol A   tolerance for an incumbent to be the known optimum (default 2e-3 and 2e-5, twice
                                 the convergence tolerances CVRTOL and CVATOL of MINLGO)
    --ratio Q                    a run is faster than another if its time is below 1/Q of the other's (default 1.1)
    --shift S                    shift of the geometric means, in seconds (default 1)
    --stage N,M  --config A,B    restrict the report to these stages or configurations

Exits 1 if a check of point 1 other than INC_BELOW_REF is raised, 0 otherwise.
"""
import csv
import fnmatch
import math
import os
import sys

SERIOUS = ("BOUND_ABOVE_REF", "INC_BELOW_REFDUAL", "WRONG_OPTIMUM", "INFEASIBLE_BUT_REF", "SENSE_DIFFERS",
           "BOUND_ABOVE_INC", "BOUND_ABOVE_OWN_INC")
BROKEN = ("ERROR", "CRASHED", "KILLED", "FAILED", "ABORTED")


def num(text):
    try:
        v = float(text)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def parse_args(argv):
    opts = {"ref-rtol": 1e-4, "ref-atol": 1e-6, "opt-rtol": 2e-3, "opt-atol": 2e-5, "ratio": 1.1, "shift": 1.,
            "stage": None, "config": None}
    flags = {"detail": False, "no-file": False}
    paths = []
    i = 1
    while i < len(argv):
        a = argv[i]
        if a in ("-h", "--help"):
            print(__doc__)
            sys.exit(0)
        if a.startswith("--") and a[2:] in flags:
            flags[a[2:]] = True
        elif a.startswith("--") and a[2:] in opts:
            if i + 1 >= len(argv):
                sys.exit("report.py: %s needs a value" % a)
            opts[a[2:]] = argv[i + 1] if a[2:] in ("stage", "config") else float(argv[i + 1])
            i += 1
        elif a.startswith("--"):
            sys.exit("report.py: unknown option %s (see --help)" % a)
        else:
            paths.append(a)
        i += 1
    return opts, flags, paths


def load(paths):
    rows = {}
    for p in paths:
        f = os.path.join(p, "results.csv") if os.path.isdir(p) else p
        with open(f, newline="") as h:
            for r in csv.DictReader(h):
                rows[(r["model"], r["config"])] = r
    out = []
    for r in rows.values():
        r = dict(r)
        for k in ("incumbent", "best_bound", "presolve_incumbent", "presolve_bound", "t_total", "t_wall", "t_presolve",
                  "t_local", "t_mip", "time_limit", "ref_primal", "ref_dual", "iterations", "nodes",
                  "probes", "unresolved_nodes", "maxrss_mb"):
            r[k] = num(r.get(k))
        # objective sense: the reference's, else the model's as the solver reports it
        read, ref = (r.get("sense") or "").strip().lower()[:3], (r.get("ref_sense") or "").strip().lower()[:3]
        r["sense_differs"] = bool(read and ref and read != ref)
        r["sense"] = ref or read or "min"
        r["sign"] = -1. if r["sense"] == "max" else 1.
        r["flags"] = []
        out.append(r)
    return out


def tol(opts, kind, *values):
    scale = max([abs(v) for v in values if v is not None] or [0.])
    return opts[kind + "-atol"] + opts[kind + "-rtol"] * scale


def checks(rows, opts):
    """Flags of each row.  In terms of s*value with s = +1 for a minimization and -1 for a maximization, a bound is
    below the optimum, and an incumbent above it."""
    by_model = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(r)
        s, inc, bnd, rp, rd = r["sign"], r["incumbent"], r["best_bound"], r["ref_primal"], r["ref_dual"]
        if r["sense_differs"]:
            r["flags"].append("SENSE_DIFFERS")
        if bnd is not None and rp is not None and s * bnd > s * rp + tol(opts, "ref", rp):
            r["flags"].append("BOUND_ABOVE_REF")
        if inc is not None and rd is not None and s * inc < s * rd - tol(opts, "ref", rd):
            r["flags"].append("INC_BELOW_REFDUAL")
        elif inc is not None and rp is not None and s * inc < s * rp - tol(opts, "ref", rp):
            r["flags"].append("INC_BELOW_REF")
        known = rp is not None and rd is not None and abs(rp - rd) <= tol(opts, "ref", rp, rd)
        if r["status"] == "SUCCESSFUL" and known and inc is not None and abs(inc - rp) > tol(opts, "opt", rp):
            r["flags"].append("WRONG_OPTIMUM")
        if r["status"] == "SUCCESSFUL" and inc is None and rp is not None:
            r["flags"].append("WRONG_OPTIMUM")
        if r["status"] == "INFEASIBLE" and rp is not None:
            r["flags"].append("INFEASIBLE_BUT_REF")
        if inc is not None and bnd is not None and s * bnd > s * inc + tol(opts, "opt", inc):
            r["flags"].append("BOUND_ABOVE_OWN_INC")
    for model, group in by_model.items():
        # An incumbent that the reference values already contradict is not held against the bounds of the others
        incs = [(r["sign"] * r["incumbent"], r) for r in group if r["incumbent"] is not None
                and "INC_BELOW_REFDUAL" not in r["flags"] and "WRONG_OPTIMUM" not in r["flags"]]
        if not incs:
            continue
        best, owner = min(incs, key=lambda t: t[0])
        for r in group:
            if r is owner or r["best_bound"] is None:
                continue
            if r["sign"] * r["best_bound"] > best + tol(opts, "opt", best):
                r["flags"].append("BOUND_ABOVE_INC")
                r["versus"] = owner["config"]


def gap(r):
    """Absolute and relative gap between incumbent and bound, None without both."""
    if r["incumbent"] is None or r["best_bound"] is None:
        return None, None
    g = max(0., r["sign"] * (r["incumbent"] - r["best_bound"]))
    return g, g / max(1e-10, abs(r["incumbent"]))


def run_time(r):
    """Time of a run for the comparisons: the limit if it is not solved."""
    limit = r["time_limit"] or 0.
    if r["status"] != "SUCCESSFUL":
        return limit
    t = r["t_total"] if r["t_total"] is not None else r["t_wall"]
    return min(t, limit) if t is not None and limit else (t or limit)


def sgm(values, shift):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return math.exp(sum(math.log(max(v, 0.) + shift) for v in values) / len(values)) - shift


def median(values):
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    return v[len(v) // 2] if len(v) % 2 else 0.5 * (v[len(v) // 2 - 1] + v[len(v) // 2])


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def cell(v, spec="%.3g"):
    return "-" if v is None else spec % v


def table(header, lines):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in line) + " |" for line in lines]
    return "\n".join(out)


def report(rows, opts, flags):
    out = []
    # Configurations by stage, then by strategy, then by name: a variant follows what it is named after
    order = {"FSBB": 0, "RSBB": 1, "PWREF": 2, "NCVX": 3}
    first = {}
    for r in rows:
        first.setdefault(r["config"], r)
    configs = sorted(first, key=lambda c: (str(first[c].get("stage", "")), order.get(first[c].get("strategy"), 9), c))
    models = sorted({r["model"] for r in rows})
    by = {(r["model"], r["config"]): r for r in rows}
    out.append("# MINLGO benchmark\n")
    out.append("%d runs: %d models, %d configurations.  Models with reference values: %d.\n"
               % (len(rows), len(models), len(configs),
                  len({r["model"] for r in rows if r["ref_primal"] is not None or r["ref_dual"] is not None})))

    # 1. Checks
    out.append("## 1. Checks\n")
    flagged = [r for r in rows if r["flags"]]
    serious = [r for r in flagged if any(f in SERIOUS for f in r["flags"])]
    if flagged:
        lines = []
        for r in sorted(flagged, key=lambda r: (not any(f in SERIOUS for f in r["flags"]), r["model"], r["config"])):
            note = ", ".join(r["flags"]) + (" (against %s)" % r["versus"] if r.get("versus") else "")
            lines.append([r["model"], r["config"], r["status"], cell(r["incumbent"], "%.8g"),
                          cell(r["best_bound"], "%.8g"), cell(r["ref_primal"], "%.8g"), cell(r["ref_dual"], "%.8g"),
                          note])
        out.append(table(["model", "configuration", "status", "incumbent", "bound", "ref. primal", "ref. dual",
                          "check"], lines))
    else:
        out.append("No check raised.")
    broken = [r for r in rows if r["status"] in BROKEN]
    if broken:
        out.append("\nRuns that failed:\n")
        out.append(table(["model", "configuration", "status", "phase", "message", "log"],
                         [[r["model"], r["config"], r["status"], r.get("phase", ""),
                           (r.get("error") or "").replace("|", "/")[:160], r.get("log", "")]
                          for r in sorted(broken, key=lambda r: (r["config"], r["model"]))]))
    out.append("")

    # 2. Summary by configuration, on the models that every configuration ran
    out.append("## 2. Summary by configuration\n")
    common = [m for m in models if all((m, c) in by for c in configs)]
    out.append("Times: shifted geometric means (shift %g s) of the time to solve, the time limit for a run that is "
               "not solved, over the %d models that every configuration ran.  Gap: median relative gap of the runs "
               "left with an incumbent and a bound.\n" % (opts["shift"], len(common)))
    lines = []
    for c in configs:
        group = [r for r in rows if r["config"] == c]
        n = len(group)
        count = lambda s: sum(1 for r in group if r["status"] == s)
        unsolved = [r for r in group if r["status"] != "SUCCESSFUL"]
        lines.append([c, group[0]["strategy"], n, count("SUCCESSFUL"), count("INTERRUPTED"),
                      count("INFEASIBLE") + count("UNBOUNDED"), sum(1 for r in group if r["status"] in BROKEN),
                      sum(1 for r in group if any(f in SERIOUS for f in r["flags"])),
                      cell(sgm([run_time(by[(m, c)]) for m in common], opts["shift"]), "%.2f"),
                      cell(mean([r["t_presolve"] for r in group]), "%.2f"),
                      cell(median([gap(r)[1] for r in unsolved]), "%.2g"),
                      cell(mean([r["nodes"] for r in group if r["strategy"] in ("FSBB", "RSBB")]), "%.0f"),
                      cell(mean([r["iterations"] for r in group if r["strategy"] in ("NCVX", "PWREF")]), "%.1f")])
    out.append(table(["configuration", "strategy", "runs", "solved", "at limit", "infeas./unb.", "failed", "checks",
                      "time (s)", "presolve (s)", "gap", "nodes", "iterations"], lines))
    out.append("")

    # 3. Against the baseline
    pairs = []
    for c in configs:
        base = next((r["baseline"] for r in rows if r["config"] == c and r.get("baseline")), "")
        if base and base in configs:
            pairs.append((c, base))
    if pairs:
        out.append("## 3. Against the baseline\n")
        out.append("On the models both ran.  Faster / slower: both solved, times apart by a factor above %g.  "
                   "Smaller / larger gap: neither solved, relative gaps apart by a factor above %g.  Bound: "
                   "neither solved, final bound tighter / looser than the baseline's -- the root bounds in a "
                   "campaign run with --key MAXITER=1.\n"
                   % (opts["ratio"], opts["ratio"]))
        lines = []
        for c, base in pairs:
            both = [m for m in models if (m, c) in by and (m, base) in by]
            only_c = only_b = faster = slower = smaller = larger = tighter = looser = 0
            for m in both:
                a, b = by[(m, c)], by[(m, base)]
                sa, sb = a["status"] == "SUCCESSFUL", b["status"] == "SUCCESSFUL"
                if sa and not sb:
                    only_c += 1
                elif sb and not sa:
                    only_b += 1
                elif sa and sb:
                    ta, tb = run_time(a), run_time(b)
                    if ta is not None and tb is not None:
                        faster += (ta + opts["shift"]) * opts["ratio"] < tb + opts["shift"]
                        slower += (tb + opts["shift"]) * opts["ratio"] < ta + opts["shift"]
                else:
                    ga, gb = gap(a)[1], gap(b)[1]
                    if ga is not None and gb is not None:
                        smaller += ga * opts["ratio"] < gb
                        larger += gb * opts["ratio"] < ga
                pa, pb = a["best_bound"], b["best_bound"]
                if not sa and not sb and pa is not None and pb is not None:
                    t = tol(opts, "ref", pa, pb)
                    tighter += a["sign"] * pa > a["sign"] * pb + t
                    looser += a["sign"] * pa < a["sign"] * pb - t
            ratio = None
            ta, tb = sgm([run_time(by[(m, c)]) for m in both], opts["shift"]), \
                sgm([run_time(by[(m, base)]) for m in both], opts["shift"])
            if ta is not None and tb is not None:
                ratio = (ta + opts["shift"]) / (tb + opts["shift"])
            lines.append([c, base, len(both), "%d / %d" % (only_c, only_b), "%d / %d" % (faster, slower),
                          "%d / %d" % (smaller, larger), "%d / %d" % (tighter, looser), cell(ratio, "%.2f")])
        out.append(table(["configuration", "baseline", "models", "solved by it only / baseline only",
                          "faster / slower", "smaller / larger gap", "bound tighter / looser",
                          "time ratio"], lines))
        out.append("")

    # 4. Detail
    if flags["detail"]:
        out.append("## 4. Runs\n")
        lines = []
        for m in models:
            for c in configs:
                r = by.get((m, c))
                if r is None:
                    continue
                t = r["t_total"] if r["t_total"] is not None else r["t_wall"]
                lines.append([m, r.get("class", ""), c, r["status"], cell(t, "%.2f"), cell(r["incumbent"], "%.8g"),
                              cell(r["best_bound"], "%.8g"), cell(gap(r)[1], "%.2g"),
                              cell(r["presolve_bound"], "%.8g"),
                              cell(r["nodes"] if r["strategy"] in ("FSBB", "RSBB") else r["iterations"], "%.0f"),
                              cell(r.get("probes") or None, "%.0f"),
                              ", ".join(r["flags"])])
        out.append(table(["model", "class", "configuration", "status", "time (s)", "incumbent", "bound", "gap",
                          "presolve bound", "nodes / iterations", "probes", "checks"], lines))
        out.append("")
    return "\n".join(out), bool(serious)


def main(argv):
    opts, flags, paths = parse_args(argv)
    if not paths:
        print(__doc__)
        return 2
    rows = load(paths)
    if opts["stage"]:
        stages = set(opts["stage"].split(","))
        rows = [r for r in rows if r.get("stage", "") in stages]
    if opts["config"]:
        rows = [r for r in rows if any(fnmatch.fnmatchcase(r["config"], p) for p in opts["config"].split(","))]
    if not rows:
        sys.exit("report.py: no run to report")
    checks(rows, opts)
    text, serious = report(rows, opts, flags)
    print(text)
    if not flags["no-file"] and os.path.isdir(paths[0]):
        with open(os.path.join(paths[0], "report.md"), "w") as f:
            f.write(text + "\n")
    return 1 if serious else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
