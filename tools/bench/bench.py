#!/usr/bin/env python3
# Copyright (C) Benoit Chachuat, Imperial College London.
# All Rights Reserved.
# This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
"""bench.py -- comparisons of the strategies and options of MINLGO on a set of models (see README.md here).

    python tools/bench/bench.py --models MODELS.csv [--stage 1] [options]
    python tools/bench/bench.py MODEL.gms MODEL2.nl --config FSBB,PWREF

Runs every selected configuration of configs.toml on every selected model, each run in its own process
(bench_worker.py) with a time limit, and appends one row per run to OUT/results.csv; the output of a run goes to
OUT/logs/<model>__<config>.log.  report.py turns the results into tables.

Models: a file written by select_models.py (columns name, file, class, band, sense, primal, dual: the last three
are the reference values of MINLPLib, which the report checks the bounds against), or model files on the command
line (no reference values).

Selection of the runs:
    --stage 1,2        configurations of these stages (default: all)
    --config A,B       configurations by name (shell patterns allowed)
    --model PATTERN    models by name (shell patterns allowed, several separated by commas)
    --class C1,C2      models of these classes
A configuration with a list `classes` only runs on the models of those classes.

Other options:
    --configs FILE     configurations (default: configs.toml beside this script), whose [defaults] pypath lists the
                       directories of local builds of pymcpp, cronos and canon to use (CANON_PYPATH of the workers)
    --time-limit T     time limit of a run in seconds, overriding that of the configurations
    --mip-solver S     MIP solver, overriding the default of the configurations (not the solver a configuration
                       names itself, e.g. GUROBI for NCVX)
    --nlp-solver S     NLP solver, likewise
    --gams-route R     route by which the GAMS reader takes a .gms model, NL or API (default: that of the build);
                       the two hand over the same model written differently, which the relaxations can feel
    --key KEY=VALUE    a key of the option file set in every configuration, after its own (may be repeated), e.g.
                       --key MAXITER=1 stops each run after the first node or relaxation: its bound is the root bound
    --out DIR          output directory (default: bench-out/<date>-<time>)
    --resume           with --out DIR of an earlier campaign: skip the runs that results.csv already holds
    --retry            with --resume: run again those recorded as ERROR, CRASHED or KILLED (the report keeps the
                       last row of a model and configuration)
    --jobs N           runs at a time (default 1: the times of concurrent runs are not comparable)
    --grace G          seconds allowed beyond the time limit before a run is killed (default: 60 + half the limit)
    --python EXE       interpreter of the workers (default: this one)
    --dry-run          list the runs and exit

A run that overruns is killed with its child processes and recorded as KILLED, with what it had reached; one that
ends without a result is recorded as CRASHED.  Exits 0 once every run is recorded, whatever their outcomes.
"""
import concurrent.futures
import csv
import datetime
import fnmatch
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time

try:
    import tomllib
except ImportError:                                     # Python < 3.11
    tomllib = None

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(HERE, "bench_worker.py")

COLUMNS = ["model", "config", "strategy", "stage", "baseline", "class", "band", "status", "phase", "sense",
           "incumbent", "best_bound", "presolve_status", "presolve_incumbent", "presolve_bound",
           "iterations", "nodes", "probes", "unresolved_nodes", "nvar",
           "t_total", "t_setup", "t_presolve", "t_local", "t_mip", "t_wall", "threads", "maxrss_mb",
           "time_limit", "mip_solver", "nlp_solver", "ref_sense", "ref_primal", "ref_dual",
           "canon", "pymcpp", "error", "log"]


def parse_args(argv):
    opts = {"models": None, "configs": os.path.join(HERE, "configs.toml"), "stage": None, "config": None,
            "model": None, "class": None, "time-limit": None, "mip-solver": None, "nlp-solver": None, "out": None,
            "gams-route": None,
            "jobs": "1", "grace": None, "python": sys.executable}
    flags = {"resume": False, "retry": False, "dry-run": False}
    files, keys = [], {}
    i = 1
    while i < len(argv):
        a = argv[i]
        if a in ("-h", "--help"):
            print(__doc__)
            sys.exit(0)
        if a.startswith("--") and a[2:] in flags:
            flags[a[2:]] = True
        elif a == "--key":
            if i + 1 >= len(argv) or "=" not in argv[i + 1]:
                sys.exit("bench.py: --key needs KEY=VALUE")
            key, value = argv[i + 1].split("=", 1)
            keys[key.strip()] = value.strip()
            i += 1
        elif a.startswith("--") and a[2:] in opts:
            if i + 1 >= len(argv):
                sys.exit("bench.py: %s needs a value" % a)
            opts[a[2:]] = argv[i + 1]
            i += 1
        elif a.startswith("--"):
            sys.exit("bench.py: unknown option %s (see --help)" % a)
        else:
            files.append(a)
        i += 1
    opts["keys"] = keys
    if opts["gams-route"] is not None:
        opts["gams-route"] = opts["gams-route"].upper()
        if opts["gams-route"] not in ("NL", "API"):
            sys.exit("bench.py: --gams-route is NL or API")
    return opts, flags, files


def load_configs(path):
    """The configurations of a TOML file: {name: {strategy, stage, baseline, classes, keys, set, ...}}, each with the
    defaults merged in (a configuration's own keys and paths take precedence)."""
    if tomllib is None:
        sys.exit("bench.py: reading %s needs Python 3.11 or later (tomllib)" % path)
    with open(path, "rb") as f:
        data = tomllib.load(f)
    defaults = data.get("defaults", {})
    configs = {}
    for name, c in data.get("config", {}).items():
        if "strategy" not in c:
            sys.exit("bench.py: configuration %s of %s has no strategy" % (name, path))
        cfg = {"name": name, "strategy": c["strategy"], "stage": c.get("stage", 1), "baseline": c.get("baseline", ""),
               "classes": c.get("classes"), "note": c.get("note", ""),
               "time_limit": c.get("time_limit", defaults.get("time_limit", 300)),
               "mip_solver": c.get("mip_solver"), "nlp_solver": c.get("nlp_solver"),
               "default_mip_solver": defaults.get("mip_solver", ""),
               "default_nlp_solver": defaults.get("nlp_solver", ""),
               "keys": dict(defaults.get("keys", {}), **c.get("keys", {})),
               "set": dict(defaults.get("set", {}), **c.get("set", {}))}
        configs[name] = cfg
    for name, cfg in configs.items():
        if cfg["baseline"] and cfg["baseline"] not in configs:
            sys.exit("bench.py: the baseline %s of configuration %s is not a configuration" % (cfg["baseline"], name))
    return configs


def load_models(path, files):
    """Models as dictionaries name, file, class, band, sense, primal, dual."""
    models = []
    if path:
        base = os.path.dirname(os.path.abspath(path))
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if not row.get("name") or row["name"].startswith("#"):
                    continue
                file = row.get("file") or ""
                if file and not os.path.isabs(file):
                    file = os.path.normpath(os.path.join(base, file))
                models.append({"name": row["name"], "file": file, "class": row.get("class", ""),
                               "band": row.get("band", ""), "sense": row.get("sense", ""),
                               "primal": row.get("primal", ""), "dual": row.get("dual", "")})
    for file in files:
        name = os.path.splitext(os.path.basename(file))[0]
        models.append({"name": name, "file": os.path.abspath(file), "class": "", "band": "", "sense": "",
                       "primal": "", "dual": ""})
    seen = set()
    for m in models:
        if m["name"] in seen:
            sys.exit("bench.py: model %s is listed twice" % m["name"])
        seen.add(m["name"])
    return models


def load_pypath(path):
    """The directories of [defaults] pypath of the configurations file, relative to the root of the CANON repository,
    as absolute paths: those that exist, with a warning for the others."""
    with open(path, "rb") as f:
        dirs = tomllib.load(f).get("defaults", {}).get("pypath", [])
    if isinstance(dirs, str):
        dirs = [dirs]
    root = os.path.normpath(os.path.join(HERE, "..", ".."))
    found = []
    for d in dirs:
        full = os.path.normpath(os.path.join(root, os.path.expanduser(d)))
        if os.path.isdir(full):
            found.append(full)
        else:
            print("bench.py: warning: directory %s of pypath (%s) not found, left out" % (d, full))
    return found


def matches(name, patterns):
    return any(fnmatch.fnmatchcase(name, p) for p in patterns.split(","))


def worker_info(python):
    try:
        out = subprocess.run([python, WORKER, "--info"], capture_output=True, text=True, timeout=120)
        if out.returncode == 0:
            return json.loads(out.stdout.strip().splitlines()[-1])
        return {"error": (out.stderr or out.stdout).strip()[-800:]}
    except Exception as e:
        return {"error": str(e)}


def git_commit(directory):
    try:
        out = subprocess.run(["git", "-C", directory, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
        if out.returncode != 0:
            return None
        dirty = subprocess.run(["git", "-C", directory, "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=20)
        return out.stdout.strip() + (" (modified)" if dirty.stdout.strip() else "")
    except Exception:
        return None


def kill(proc):
    """Stop a worker and the processes it started (the executable of a reader, the threads of a solver)."""
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def run_one(job, outdir, python, grace):
    """One run: a row of results."""
    tag = "%s__%s" % (job["name"], job["config"])
    jobfile = os.path.join(outdir, "jobs", tag + ".json")
    resfile = os.path.join(outdir, "jobs", tag + ".result.json")
    logfile = os.path.join(outdir, "logs", tag + ".log")
    workdir = os.path.join(outdir, "work", tag)          # what a reader or a solver writes where it runs stays apart
    os.makedirs(workdir, exist_ok=True)
    with open(jobfile, "w") as f:
        json.dump(job, f, indent=1)
    if os.path.exists(resfile):
        os.remove(resfile)
    limit = float(job["time_limit"])
    t0 = time.time()
    outcome, rc = "", None
    with open(logfile, "w") as log:
        kwargs = {"start_new_session": True} if os.name == "posix" else {}
        proc = subprocess.Popen([python, WORKER, "--job", jobfile, "--result", resfile], stdout=log,
                                stderr=subprocess.STDOUT, cwd=workdir, **kwargs)
        try:
            rc = proc.wait(timeout=limit + grace)
        except subprocess.TimeoutExpired:
            kill(proc)
            proc.wait()
            outcome = "KILLED"
    try:
        os.rmdir(workdir)                               # kept only if the run left something in it
    except OSError:
        pass
    row = {}
    if os.path.exists(resfile):
        try:
            with open(resfile) as f:
                row = json.load(f)
        except ValueError:
            row = {}
    if outcome == "KILLED":
        row["error"] = ("killed %.0f s after the time limit of %.0f s, in phase %s"
                        % (grace, limit, row.get("phase") or "?"))
        row["status"] = "KILLED"
    elif not row or row.get("phase") != "done" and row.get("status") != "ERROR":
        row["error"] = "the worker ended with exit code %s in phase %s (see the log)" % (rc, row.get("phase", "start"))
        row["status"] = "CRASHED"
    row.setdefault("t_wall", time.time() - t0)
    row.update(model=job["name"], config=job["config"], strategy=job["strategy"], stage=job["stage"],
               baseline=job["baseline"], time_limit=limit, ref_sense=job["ref"]["sense"],
               ref_primal=job["ref"]["primal"], ref_dual=job["ref"]["dual"], log=os.path.relpath(logfile, outdir))
    row["class"], row["band"] = job["class"], job["band"]
    return row


def fmt(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value)
    return str(value).replace("\n", " ").replace("\r", " ")


def main(argv):
    opts, flags, files = parse_args(argv)
    if not opts["models"] and not files:
        print(__doc__)
        return 2
    configs = load_configs(opts["configs"])
    models = load_models(opts["models"], files)

    # The modules: the directories of CANON_PYPATH, then those of pypath, before the installed ones -- the workers
    # (and the query of what the build can do) inherit the variable
    env = [d for d in os.environ.get("CANON_PYPATH", "").split(os.pathsep) if d]
    pypath = env + [d for d in load_pypath(opts["configs"]) if d not in env]
    if pypath:
        os.environ["CANON_PYPATH"] = os.pathsep.join(pypath)

    # Selection
    names = list(configs)
    if opts["stage"]:
        stages = {int(s) for s in opts["stage"].split(",")}
        names = [n for n in names if configs[n]["stage"] in stages]
    if opts["config"]:
        names = [n for n in names if matches(n, opts["config"])]
    if opts["model"]:
        models = [m for m in models if matches(m["name"], opts["model"])]
    if opts["class"]:
        classes = set(opts["class"].split(","))
        models = [m for m in models if m["class"] in classes]
    if not names or not models:
        sys.exit("bench.py: nothing to run (%d configurations, %d models selected)" % (len(names), len(models)))

    # What this build can do
    info = worker_info(opts["python"])
    if "error" in info:
        sys.exit("bench.py: the canon module cannot be used with %s:\n%s" % (opts["python"], info["error"]))
    avail = info.get("mip_solvers", [])
    usable, skipped = [], []
    for n in names:
        c = configs[n]
        mip = c["mip_solver"] or opts["mip-solver"] or c["default_mip_solver"] or (avail[0] if avail else "")
        nlp = c["nlp_solver"] or opts["nlp-solver"] or c["default_nlp_solver"] or ""
        if mip not in avail:
            skipped.append("%s: MIP solver %s cannot be used here (available: %s)"
                           % (n, mip, " ".join(avail) or "none"))
        elif nlp and nlp not in info.get("nlp_solvers", []):
            skipped.append("%s: NLP solver %s is not in this build" % (n, nlp))
        else:
            usable.append((n, mip, nlp))
    # Model by model, so that the configurations of a model run one after the other, in the same conditions
    jobs = []
    for m in models:
        for n, mip, nlp in usable:
            c = configs[n]
            if c["classes"] and m["class"] not in c["classes"]:
                continue
            jobs.append({"name": m["name"], "model": m["file"], "class": m["class"], "band": m["band"],
                         "config": n, "strategy": c["strategy"], "stage": c["stage"], "baseline": c["baseline"],
                         "mip_solver": mip, "nlp_solver": nlp, "keys": dict(c["keys"], **opts["keys"]), "set": c["set"],
                         "time_limit": float(opts["time-limit"] or c["time_limit"]),
                         "gams_route": opts["gams-route"],
                         "ref": {"sense": m["sense"], "primal": m["primal"], "dual": m["dual"]}})
    missing = sorted({j["model"] for j in jobs if not os.path.isfile(j["model"])})
    if missing:
        sys.exit("bench.py: model files not found:\n  " + "\n  ".join(missing))

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    outdir = os.path.abspath(opts["out"] or os.path.join("bench-out", stamp))
    results = os.path.join(outdir, "results.csv")
    done = set()
    columns = COLUMNS
    if flags["resume"] and os.path.exists(results):
        with open(results, newline="") as f:
            reader = csv.DictReader(f)
            done = {(r["model"], r["config"]) for r in reader
                    if not (flags["retry"] and r.get("status") in ("ERROR", "CRASHED", "KILLED"))}
            columns = reader.fieldnames or COLUMNS    # a campaign keeps the columns it was started with
    elif os.path.exists(results) and not flags["dry-run"]:
        sys.exit("bench.py: %s exists; give --resume to add to it, or another --out" % results)
    todo = [j for j in jobs if (j["name"], j["config"]) not in done]

    total = sum(j["time_limit"] for j in todo)
    print("canon %s (%s), pymcpp %s (%s); MIP solvers: %s; NLP solvers: %s"
          % (info.get("canon"), info.get("canon_file"), info.get("pymcpp"), info.get("pymcpp_file"),
             " ".join(avail), " ".join(info.get("nlp_solvers", []))))
    for s in skipped:
        print("skipped  " + s)
    print("%d runs (%d models, %d configurations)%s; at most %.1f h at the time limits with --jobs %s"
          % (len(todo), len({j["name"] for j in todo}), len({j["config"] for j in todo}),
             ", %d already in %s" % (len(jobs) - len(todo), results) if done else "",
             total / 3600. / max(1, int(opts["jobs"])), opts["jobs"]))
    if flags["dry-run"]:
        try:
            for j in todo:
                print("  %-28s %-24s %s" % (j["name"], j["config"], j["model"]))
        except BrokenPipeError:                         # the list piped into head
            pass
        return 0

    for d in ("jobs", "logs", "work"):
        os.makedirs(os.path.join(outdir, d), exist_ok=True)
    shutil.copy(opts["configs"], os.path.join(outdir, "configs.toml"))
    if opts["models"]:
        shutil.copy(opts["models"], os.path.join(outdir, "models.csv"))
    meta = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "command": argv, "host": platform.node(),
            "platform": platform.platform(), "processor": platform.processor(), "cpus": os.cpu_count(),
            "info": info, "canon_commit": git_commit(os.path.join(HERE, "..", "..")), "skipped": skipped,
            "pypath": pypath,
            "jobs_at_a_time": int(opts["jobs"])}
    with open(os.path.join(outdir, "meta.json"), "a" if done else "w") as f:
        json.dump(meta, f, indent=1)
        f.write("\n")

    new = not os.path.exists(results)
    lock = threading.Lock()
    count = [0]
    with open(results, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        if new:
            writer.writeheader()

        def do(job):
            grace = float(opts["grace"]) if opts["grace"] else 60. + 0.5 * job["time_limit"]
            row = run_one(job, outdir, opts["python"], grace)
            with lock:
                writer.writerow({k: fmt(row.get(k)) for k in columns})
                f.flush()
                count[0] += 1
                t = row.get("t_total") if isinstance(row.get("t_total"), (int, float)) else row.get("t_wall")
                print("[%d/%d] %-24s %-22s %-12s %8.1f s  incumbent %s  bound %s%s"
                      % (count[0], len(todo), row["model"], row["config"], row.get("status", ""), t or 0.,
                         fmt(row.get("incumbent")) or "-", fmt(row.get("best_bound")) or "-",
                         "  " + row["error"] if row.get("error") else ""), flush=True)

        if int(opts["jobs"]) <= 1:
            for job in todo:
                do(job)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=int(opts["jobs"])) as pool:
                list(pool.map(do, todo))

    try:
        os.rmdir(os.path.join(outdir, "work"))            # empty unless a run left something where it ran
    except OSError:
        pass
    print("\nresults: %s\nreport:  %s %s %s" % (results, os.path.basename(sys.executable),
                                                 os.path.join(os.path.relpath(HERE), "report.py"),
                                                 os.path.relpath(outdir)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
