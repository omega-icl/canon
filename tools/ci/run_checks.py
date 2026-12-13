#!/usr/bin/env python3
# Copyright (C) Benoit Chachuat, Imperial College London.
# All Rights Reserved.
# This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
"""run_checks.py -- the Python checks of CANON against the INSTALLED module (cibuildwheel's test step; usable on any
installation of canon-mcpp):

    python tools/ci/run_checks.py [--expect-wheel] [SCRIPT_DIR]

Runs the check scripts of SCRIPT_DIR (default: src/interface of this repository), as the `check` target of the CMake
build does: the scripts that take a MIP solver once for each MIP solver that can be used here (MIPSLV.available), the
others once.  Exit code 77 of a script (nothing to test in this installation) counts as skipped.  With --expect-wheel,
canon.build_info() must also describe a wheel of canon-mcpp: EPL-2.0, every MIP solver compiled in (Gurobi and CPLEX
loaded at run time), Ipopt, SLSQP (not in the wheels for MS-Windows yet) and TORCH, and the three readers.  Exits
non-zero if a check fails.
"""
import os
import subprocess
import sys

ONCE = ["check_READER.py", "check_MIPSLV.py", "check_NLPSLV.py", "check_FFNLPSLV.py", "check_MINLPSLV.py",
        "check_SQUAD.py"]
PER_MIP = ["check_SELIM.py", "check_SRED.py", "check_MINLPREF.py", "check_MINLPBND.py", "check_MINLGO.py",
           "check_MINLCP.py"]


def main(argv):
    args = argv[1:]
    expect_wheel = "--expect-wheel" in args
    args = [a for a in args if a != "--expect-wheel"]
    here = os.path.dirname(os.path.abspath(__file__))
    sdir = args[0] if args else os.path.join(here, "..", "..", "src", "interface")
    sdir = os.path.abspath(sdir)

    import canon
    info = canon.build_info()
    print("canon", canon.__version__, "from", canon.__file__)
    for k in ("mip_solvers", "nlp_solvers", "readers", "gurobi", "cplex", "gams", "ampl"):
        if k in info:
            print("  %-12s %s" % (k, info[k]))
    bad = []
    if expect_wheel:
        want = {"license": "EPL-2.0"}
        for k, v in want.items():
            if info.get(k) != v:
                bad.append("build_info()[%r] is %r, not %r" % (k, info.get(k), v))
        # SLSQP needs a Fortran compiler, which the build of the wheels for MS-Windows does not have yet
        nlp = ("IPOPT", "TORCH") if sys.platform == "win32" else ("IPOPT", "SLSQP", "TORCH")
        for group, names in (("mip_solvers", ("GUROBI", "CPLEX", "HIGHS")), ("nlp_solvers", nlp),
                             ("readers", ("GAMS", "MP", "AMPL"))):
            for n in names:
                if not info.get(group, {}).get(n):
                    bad.append("build_info()[%r][%r] is not true" % (group, n))
        for b in bad:
            print("  WRONG  " + b)

    mips = [s.name for s in canon.MIPSLV.available_solvers()]
    print("MIP solvers that can be used here:", " ".join(mips) if mips else "(none)")
    runs = [(s, []) for s in ONCE] + [(s, [m]) for s in PER_MIP for m in mips]
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    failed, skipped, passed = [], [], []
    for script, sargs in runs:
        path = os.path.join(sdir, script)
        name = " ".join([script] + sargs)
        if not os.path.exists(path):
            print("== %s: MISSING" % name)
            failed.append(name)
            continue
        print("== %s" % name, flush=True)
        rc = subprocess.call([sys.executable, path] + sargs, cwd=sdir, env=env)
        if rc == 77:
            skipped.append(name)
            print("== %s: SKIPPED (exit code 77: nothing to test here)" % name)
        elif rc:
            failed.append(name)
            print("== %s: FAILED (exit code %d)" % (name, rc))
        else:
            passed.append(name)
    print("run_checks.py: %d passed, %d skipped, %d failed%s" % (len(passed), len(skipped), len(failed),
          (": " + ", ".join(failed)) if failed else ""))
    return 1 if failed or bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
