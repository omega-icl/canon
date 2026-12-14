#!/usr/bin/env python3
# Copyright (C) Benoit Chachuat, Imperial College London.
# All Rights Reserved.
# This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
"""bench_worker.py -- one run of the MINLGO benchmark: one model, one configuration, in its own process.

    python tools/bench/bench_worker.py --job JOB.json --result RESULT.json
    python tools/bench/bench_worker.py --info

Started by bench.py, which gives it a time limit and kills it if it overruns; it can also be run by hand on a job
file to reproduce one row.  The job is a JSON object:

    model      model file (.gms, .nl or .mod, as canon.MINLGO.read takes them)
    strategy   NCVX, PWREF, FSBB or RSBB
    mip_solver GUROBI, CPLEX or HIGHS ("" for the first one that can be used here)
    nlp_solver SNOPT, IPOPT, SLSQP or TORCH ("" for the default of the build)
    time_limit seconds, for the presolve and for the search (keys PRETIMELIMIT and TIMELIMIT)
    keys       keys of the option file of MINLGO, {"KEY": value} or {"SECTION.KEY": value}, as in canon.opt
    set        options by attribute path under MINLGO.options, {"MINLPBND.SCMODPROP": 3}: for the options that have
               no key.  An enumeration is given by the name of its value ("MULTILINEAR"), a set by a list

The options are set in this order: STRATEGY (which resets every option to the defaults of the strategy), the
solvers and the time limit, the keys, then the attribute paths.

The result file is rewritten after each phase (read, setup, presolve, optimize), so that a run killed during the
search still tells how far it went and what the presolve gave.  Its fields are those of the columns of bench.py.
--info prints, as JSON, the versions and the solvers that can be used here.

The MC++ module is imported as pymcpp, or pymc if pymcpp is not found; the directories of CANON_PYPATH come first on
the module search path, as for the check scripts of src/interface.
"""
import json
import os
import sys
import tempfile
import time

sys.path[:0] = [d for d in os.environ.get("CANON_PYPATH", "").split(os.pathsep) if d]


def import_modules():
    try:
        import pymcpp
    except ImportError:
        import pymc as pymcpp
    import canon
    return pymcpp, canon


def max_rss_mb():
    """Peak resident memory of this process in MB, None where it cannot be read."""
    try:
        import resource
    except ImportError:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024. * 1024.) if sys.platform == "darwin" else rss / 1024.


def info():
    pymcpp, canon = import_modules()
    out = {"canon": canon.__version__, "canon_file": canon.__file__,
           "pymcpp": getattr(pymcpp, "__version__", None), "pymcpp_file": pymcpp.__file__,
           "mip_solvers": [s.name for s in canon.MIPSLV.available_solvers()],
           "nlp_solvers": [s.name for s in canon.NLPSLV.available_solvers()],
           "python": sys.version.split()[0]}
    try:
        out["build_info"] = canon.build_info()
    except Exception as e:                              # an older module without build_info
        out["build_info"] = str(e)
    return out


def write_option_file(job, mip, path):
    """The keys of the job as an option file of MINLGO: STRATEGY first, since it resets the other options."""
    top, sections = [], {}
    for key, value in (job.get("keys") or {}).items():
        if isinstance(value, bool):
            value = int(value)
        if "." in key:
            section, name = key.split(".", 1)
            sections.setdefault(section, []).append((name, value))
        else:
            top.append((key, value))
    names = {k for k, _ in top}
    lines = ["STRATEGY = %s" % job["strategy"]]
    if "MIPSOLVER" not in names:
        lines.append("MIPSOLVER = %s" % mip)
    if job.get("nlp_solver") and "NLPSOLVER" not in names:
        lines.append("NLPSOLVER = %s" % job["nlp_solver"])
    if job.get("time_limit"):
        for key in ("TIMELIMIT", "PRETIMELIMIT"):
            if key not in names:
                lines.append("%s = %r" % (key, float(job["time_limit"])))
    lines += ["%s = %s" % kv for kv in top]
    for section, items in sections.items():
        lines.append("[%s]" % section)
        lines += ["%s = %s" % kv for kv in items]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return lines


def enum_member(sample, name, parent):
    """The value called name of the enumeration that sample belongs to; else an attribute of parent with that name
    (the values of an enumeration of pymcpp are attributes of the option set that takes them)."""
    members = getattr(type(sample), "__members__", None)
    if members and name in members:
        return members[name]
    if hasattr(parent, name):
        return getattr(parent, name)
    raise ValueError("%r is not a value of %s" % (name, type(sample).__name__))


def set_option(options, path, value):
    """options.<path> = value, with enumerations given by name and sets by lists."""
    parts = path.split(".")
    parent = options
    for p in parts[:-1]:
        parent = getattr(parent, p)
    attr = parts[-1]
    current = getattr(parent, attr)                     # AttributeError for a path that does not exist
    if not isinstance(current, (set, frozenset)) and hasattr(current, "add") and hasattr(current, "discard"):
        # a set type of pymcpp, not a Python set (the relaxations OPELIM.RELAX of the reduced-space operation): it is
        # assigned from a Python set, and its values are attributes of the option set that takes them
        if not isinstance(value, (list, tuple)):
            value = [value]
        setattr(parent, attr, set(getattr(parent, v) if isinstance(v, str) else v for v in value))
        return getattr(parent, attr)
    if isinstance(current, (set, frozenset)):
        if not isinstance(value, (list, tuple)):
            value = [value]
        sample = next(iter(current), None)
        elems = []
        for v in value:
            if isinstance(v, str) and sample is not None and not isinstance(sample, str):
                v = enum_member(sample, v, parent)
            elif isinstance(v, str) and sample is None and hasattr(parent, v):
                v = getattr(parent, v)
            elems.append(v)
        value = set(elems)
    elif isinstance(value, str) and not isinstance(current, str):
        value = enum_member(current, value, parent)
    elif isinstance(current, bool):
        value = bool(value)
    elif isinstance(current, float) and isinstance(value, (int, float)):
        value = float(value)
    elif isinstance(current, int) and isinstance(value, bool):
        value = int(value)
    setattr(parent, attr, value)
    return getattr(parent, attr)


def finite(value, inf):
    """value, or None for the infinity that stands for no incumbent or no bound."""
    return None if value is None or abs(value) >= 0.99 * inf or value != value else float(value)


def run(job, result_path):
    res = {"model": job.get("name") or os.path.basename(job["model"]), "config": job.get("config", ""),
           "strategy": job["strategy"], "phase": "start", "status": "", "error": ""}
    t0 = time.time()

    def save(**fields):
        res.update(fields)
        res["t_wall"] = time.time() - t0
        res["maxrss_mb"] = max_rss_mb()
        tmp = result_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f)
        os.replace(tmp, result_path)

    save()
    pymcpp, canon = import_modules()
    MINLGO = canon.MINLGO
    INF = canon.BASEOPT.INF
    res.update(canon=canon.__version__, pymcpp=getattr(pymcpp, "__version__", None))

    def results(M):
        """What the solver holds now: incumbent, bound, counters and times."""
        S = M.stats
        return dict(incumbent=finite(M.incumbent_value, INF), best_bound=finite(M.best_bound, INF),
                    iterations=getattr(M, "iterations", None), nodes=getattr(M, "nodes", None),
                    probes=getattr(M, "probes", None),
                    unresolved_nodes=M.unresolved_nodes, t_total=S.walltime_all, t_setup=S.walltime_setup,
                    t_presolve=S.walltime_preproc, t_local=S.walltime_slvloc, t_mip=S.walltime_slvrel,
                    threads=S.threads)

    try:
        M = MINLGO()

        # Options: the keys through an option file, then the attribute paths
        mip = job.get("mip_solver") or ""
        if not mip:
            avail = [s.name for s in canon.MIPSLV.available_solvers()]
            if not avail:
                raise RuntimeError("no MIP solver can be used in this build")
            mip = avail[0]
        fd, optfile = tempfile.mkstemp(suffix=".opt", prefix="bench_")
        os.close(fd)
        try:
            lines = write_option_file(job, mip, optfile)
            M.options.read(optfile)
        finally:
            os.remove(optfile)
        for path, value in (job.get("set") or {}).items():
            set_option(M.options, path, value)
        res.update(mip_solver=M.options.MINLPBND.MIPSLV.SOLVER.name,
                   nlp_solver=M.options.MINLPSLV.NLPSLV.SOLVER.name, option_keys=lines)
        route = job.get("gams_route")
        if route:                                       # route of the GAMS reader, the build's own otherwise
            canon.GAMSIO.options.ROUTE = getattr(canon.GAMSIO, route)
        print("# BENCH: %s, %s -- option keys: %s; set: %s%s"
              % (res["model"], res["config"] or job["strategy"], "; ".join(lines), job.get("set") or {},
                 "; GAMS route: %s" % route if route else ""), flush=True)

        # Model
        save(phase="read")
        if not M.read(job["model"]):
            save(status="ERROR", error="the model file cannot be read")
            return 0
        save(phase="setup")
        M.setup()
        sense = None
        try:                                            # objective sense, for the gap and the reference values
            sense = "max" if "MAX" in str(M.var_objective[0][0]).upper() else "min"
        except Exception:
            pass
        nvar = None
        try:
            nvar = len(M.var_decision)
        except Exception:
            pass
        save(phase="presolve", sense=sense, nvar=nvar)

        # Presolve, then the search unless the presolve was interrupted or failed -- as the command-line solver does
        pre = M.presolve()
        after = results(M)
        save(phase="optimize", presolve_status=pre.name, presolve_incumbent=after["incumbent"],
             presolve_bound=after["best_bound"], **after)
        stat = pre
        if pre not in (MINLGO.INTERRUPTED, MINLGO.FAILED, MINLGO.ABORTED):
            stat = M.optimize()
        save(phase="done", status=stat.name, **results(M))
    except Exception as e:                              # a solver that is not available, an option that does not exist
        save(status="ERROR", error="%s: %s" % (type(e).__name__, str(e).strip().replace("\n", " | ")[:500]))
    sys.stdout.flush()
    return 0


def main(argv):
    if "--info" in argv:
        print(json.dumps(info()))
        return 0
    try:
        job_path = argv[argv.index("--job") + 1]
        result_path = argv[argv.index("--result") + 1]
    except (ValueError, IndexError):
        print(__doc__)
        return 2
    with open(job_path) as f:
        job = json.load(f)
    return run(job, result_path)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
