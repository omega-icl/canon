#!/usr/bin/env python3
# Copyright (C) Benoit Chachuat, Imperial College London.
# All Rights Reserved.
# This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
"""compare_gams_routes.py -- the two routes by which CANON reads a GAMS model, compared on .gms files:

    python compare_gams_routes.py [-v] [MODEL.gms ...]        (default: the .gms files next to this script)

Each model is read with canon.GAMSIO.options.ROUTE = NL (through an AMPL .nl file that GAMS writes) and = API (through
the GAMS libraries), and the two models read are compared: the variables by name -- bounds, types, initial values --,
the sense of the objective, and the values of the objective and of the constraints at a few points drawn inside the
bounds.  The constraints are compared as sets, an inequality as an expression that is at least zero and an equality by
its absolute value, since the routes may order them differently and hold an inequality with either sign.

Prints one line for each model: `same`, `DIFFER` with what differs, or which route could not read it (with -v, its
messages).  Exits with the number of models that differ; a model that only one route reads is not counted.  Needs a
build that reads .gms and .nl files (canon.build_info()["readers"]) and a gams executable.  The MC++ and CANON modules
are looked for in the directories of CANON_PYPATH first, as by the check scripts.
"""
import contextlib
import glob
import io
import math
import os
import random
import re
import shutil
import sys

sys.path[:0] = [d for d in os.environ.get("CANON_PYPATH", "").split(os.pathsep) if d]
import canon

RTOL = 1e-9          # relative tolerance on the values compared
NPOINTS = 3          # points at which the objective and constraints are evaluated


def read(path, route):
    """The model of path read by a route: (reader or None, messages)."""
    canon.GAMSIO.options.ROUTE = route
    reader, buf = canon.ModelReader(), io.StringIO()
    try:
        with contextlib.redirect_stderr(buf):
            ok = reader.read(path)
    except Exception as e:                      # a model that cannot be translated
        ok = False
        buf.write("%s: %s\n" % (type(e).__name__, e))
    msg = buf.getvalue().strip()
    # the scratch directory of a failed read is kept for its listing: removed here
    for d in re.findall(r"Check (.*?)[/\\]listing for details", msg):
        if os.path.basename(d).startswith("canon_gams_"):
            shutil.rmtree(d, ignore_errors=True)
    return (reader if ok else None), msg


def close(a, b):
    if a == b:
        return True
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= RTOL * (1. + max(abs(a), abs(b)))


def variables(reader):
    """name -> (lower bound, upper bound, type, initial value)"""
    ini = reader.ini_decision
    return {str(x): (l, u, t, ini[i] if ini else None) for i, (x, l, u, t) in enumerate(zip(
        reader.var_decision, reader.lb_decision, reader.ub_decision, reader.typ_decision))}


def values(reader, point):
    """Objective value (or None) and sorted constraint values, as = 0 (absolute value) and >= 0, at a point
    given by variable name; None if an expression cannot be evaluated there."""
    X = reader.var_decision
    x = [point[str(v)] for v in X]
    senses, F, _ = reader.var_objective
    types, G, _, _ = reader.var_constraint
    try:
        f = reader.dag().eval(F, X, x)[0] if F else None
        g = reader.dag().eval(G, X, x) if G else []
    except Exception:
        return None
    eq = sorted(abs(v) for t, v in zip(types, g) if t == canon.BASEOPT.EQ)
    ge = sorted((-v if t == canon.BASEOPT.LE else v) for t, v in zip(types, g) if t != canon.BASEOPT.EQ)
    if not all(math.isfinite(v) for v in eq + ge + ([f] if f is not None else [])):
        return None
    return f, eq, ge


def compare(path, verbose):
    """'same', 'DIFFER: ...' or 'not compared: ...' for the model of path."""
    nl, nlmsg = read(path, canon.GAMSIO.NL)
    api, apimsg = read(path, canon.GAMSIO.API)
    if nl is None or api is None:
        which = "neither route reads it" if nl is None and api is None else \
                "read by the route %s only" % ("API" if nl is None else "NL")
        msgs = "".join("\n      %s: %s" % (r, (m or "(no message)").replace("\n", "\n          "))
                       for r, o, m in (("NL", nl, nlmsg), ("API", api, apimsg)) if o is None and verbose)
        return "not compared: " + which + msgs

    diffs = []
    vnl, vapi = variables(nl), variables(api)
    if set(vnl) != set(vapi):
        only = sorted(set(vnl) ^ set(vapi))
        return "DIFFER: variables in one model only: " + " ".join(only[:8]) + (" ..." if len(only) > 8 else "")
    for name in sorted(vnl):
        for what, a, b in zip(("lower bound", "upper bound", "type", "initial value"), vnl[name], vapi[name]):
            if not (a == b or (a is not None and b is not None and close(a, b))):
                diffs.append("%s of %s (NL %s, API %s)" % (what, name, a, b))
    if nl.var_objective[0] != api.var_objective[0]:
        diffs.append("objective (NL %s, API %s)" % tuple(
            [s.name for s in r.var_objective[0]] or "none" for r in (nl, api)))
    if len(nl.var_constraint[1]) != len(api.var_constraint[1]):
        diffs.append("number of constraints (NL %d, API %d)" % (len(nl.var_constraint[1]), len(api.var_constraint[1])))

    # points inside the bounds (within 10 of a finite bound, or of zero), the same for a given model
    rng = random.Random(os.path.basename(path))
    npts = 0
    for _ in range(50 * NPOINTS):
        if npts == NPOINTS or len(diffs) > 5:
            break
        point = {}
        for name, (l, u, t, _) in vnl.items():
            lo = l if l > -1e20 else (u - 10. if u < 1e20 else -5.)
            up = u if u < 1e20 else lo + 10.
            lo, up = max(lo, up - 20.), min(up, lo + 20.)
            v = rng.uniform(lo, up)
            point[name] = float(min(max(round(v), math.ceil(l)), math.floor(u))) if t else v
        a, b = values(nl, point), values(api, point)
        if a is None or b is None:
            if (a is None) != (b is None):
                diffs.append("an expression can be evaluated at a point in one model only")
            continue
        npts += 1
        if a[0] is not None and b[0] is not None and not close(a[0], b[0]):
            diffs.append("objective value (NL %.12g, API %.12g)" % (a[0], b[0]))
        for what, ga, gb in (("equality", a[1], b[1]), ("inequality", a[2], b[2])):
            if len(ga) != len(gb):
                diffs.append("number of %s constraints (NL %d, API %d)" % (what, len(ga), len(gb)))
            else:
                bad = [(x, y) for x, y in zip(ga, gb) if not close(x, y)]
                if bad:
                    diffs.append("%d %s constraint value(s), e.g. NL %.12g, API %.12g" % (len(bad), what, *bad[0]))
    if not diffs and npts == 0:
        return "not compared: no point found at which both models can be evaluated"
    if diffs:
        diffs = list(dict.fromkeys(diffs))
        return "DIFFER: " + "; ".join(diffs[:6]) + (" ..." if len(diffs) > 6 else "")
    return "same (%d variables, %d constraints, %d points)" % (len(vnl), len(nl.var_constraint[1]), npts)


def main(argv):
    args = [a for a in argv[1:] if a != "-v"]
    verbose = "-v" in argv[1:]
    here = os.path.dirname(os.path.abspath(__file__))
    files = args or sorted(glob.glob(os.path.join(here, "*.gms")))
    info = canon.build_info()
    readers, gams = info["readers"], info.get("gams") or {}
    print("canon", canon.__version__, "from", canon.__file__)
    print("gams:", gams.get("executable"), "from", gams.get("from"))
    if not (readers["GAMS"] and readers["MP"] and gams.get("found")):
        print("Nothing to compare: this build reads .gms files through one route only, or no gams executable is found"
              " (readers: %s)" % readers)
        return 77
    default = canon.GAMSIO.options.ROUTE
    ndiff = 0
    try:
        for path in files:
            res = compare(os.path.abspath(path), verbose)
            ndiff += res.startswith("DIFFER")
            print("%-28s %s" % (os.path.basename(path), res), flush=True)
    finally:
        canon.GAMSIO.options.ROUTE = default
    print("compare_gams_routes.py: %d model(s), %d differ" % (len(files), ndiff))
    return ndiff


if __name__ == "__main__":
    sys.exit(main(sys.argv))
