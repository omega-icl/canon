#!/usr/bin/env python3
# Copyright (C) Benoit Chachuat, Imperial College London.
# All Rights Reserved.
# This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
"""check_version.py -- CANON's version is written in several places, and so are the releases of MC++, CRONOS and
pybind11 it is built against; each set must agree (after CRONOS's tools/ci/check_version.py).

CANON's own version (its own line, from 5.0.0; not in step with MC++ and CRONOS):
    CMakeLists.txt                  project(canon VERSION X.Y.Z)  what the CMake build compiles in
    src/interface/canon.cpp         kVersion = "X.Y.Z"            what `canon.__version__` reports (Make build)
    docs/doxygen/CANON.dox          PROJECT_NUMBER                what the Doxygen pages are titled with
    src/makefile                    export version = X.Y.Z        what the makefile build prints
    pyproject.toml                  version = "X.Y.Z"             what pip and the wheels report (once it exists)
    docs/requirements.txt           canon-mcpp==X.Y.Z             the release Read the Docs documents (once it exists)

The MC++ release (FFVar, FFGraph and the operations cross between the canon and pymcpp modules, so the headers
the wheels compile against and the pymcpp they are built with must be the SAME release):
    .github/workflows/wheels.yml    MCPP_REF: vA.B.C              the MC++ sources the wheels compile against
    pyproject.toml                  pymcpp~=A.B.C, pymcpp==A.B.C  the runtime dependency and the build requirements
    --mcpp-root <dir>               that tree's pyproject.toml    the MC++ a local build compiles against

The CRONOS release (ffblock.hpp only, at build time):
    .github/workflows/wheels.yml    CRONOS_REF: vA.B.C
    --cronos-root <dir>             that tree's pyproject.toml

The pins of a release must agree exactly.  The tree a local build compiles against may be a later patch release of
the same line (A.B.D with D >= C): a patch release keeps the layout of the shared objects -- the rule by which the
module itself accepts any pymcpp of its major.minor at import --, so a local tree can move to the next patch release
before the pins of the wheels do.  Another line, or an older patch release, fails.

The pybind11 release (the module and pymcpp share types, so they must be built with the same pybind11):
    CMakeLists.txt                  CANON_PYBIND11_TAG "vA.B.C"   the release CANON_FETCH_PYBIND11 fetches
    --mcpp-root <dir>               pybind11==A.B.C in that tree's pyproject.toml
    pyproject.toml                  pybind11==A.B.C               (once it exists)

A set with a single value has nothing to agree with and is reported, not failed.  CANON's own version must be found
in every file of the list that exists.
Run from the repository root, or with the root as the first argument; exits non-zero on any disagreement, naming
each file's value.  With --expect X.Y.Z, also requires that CANON version (a release workflow passes the tag's).
"""
import os
import re
import sys


def grab(path, pattern, flags=re.M):
    if not path or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        m = re.search(pattern, f.read(), flags)
    return m.group(1) if m else None


def grab_all(path, pattern, flags=re.M):
    if not path or not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return re.findall(pattern, f.read(), flags)


VER = r'([0-9]+\.[0-9]+\.[0-9]+)'


def report(title, entries, required):
    """Print the entries (name, value or None); return 1 on a disagreement or a required value missing"""
    print(title + ":")
    if not entries:
        print("  (nothing to compare: no tree given, no pin yet)")
    for name, v in entries:
        print("  %-42s %s" % (name, v if v else "(not found)"))
    found = {v for _, v in entries if v}
    missing = [name for name, v in entries if not v and name in required]
    if missing:
        print("check_version.py: FAIL -- not found: " + ", ".join(missing))
        return 1
    if len(found) > 1:
        print("check_version.py: FAIL -- %s differs from one file to another: %s" % (title, ", ".join(sorted(found))))
        return 1
    n = sum(1 for _, v in entries if v)
    if n == 1:
        print("  %s, in one place only: nothing to compare yet" % next(iter(found)))
    elif n > 1:
        print("  %s everywhere" % next(iter(found)))
    return 0


def release_line(v):
    """(major, minor), patch of a version A.B.C"""
    a, b, c = (int(x) for x in v.split("."))
    return (a, b), c


def report_release(title, tree, pins):
    """Print the tree's version (name, value or None; None if no tree was given) and the pins (name, value) found;
    return 1 if the pins differ, or if the tree is not a release of their line at least as recent as them"""
    print(title + ":")
    entries = ([tree] if tree else []) + pins
    if not entries:
        print("  (nothing to compare: no tree given, no pin yet)")
    for name, v in entries:
        print("  %-42s %s" % (name, v if v else "(not found)"))
    found = {v for _, v in pins}
    if len(found) > 1:
        print("check_version.py: FAIL -- %s pinned differently from one file to another: %s"
              % (title, ", ".join(sorted(found))))
        return 1
    pin = next(iter(found)) if found else None
    if tree and tree[1] and pin:
        (tline, tpatch), (pline, ppatch) = release_line(tree[1]), release_line(pin)
        if tline != pline or tpatch < ppatch:
            print("check_version.py: FAIL -- %s is %s, the pins %s: the tree must be %s or a later patch release"
                  " of %d.%d" % (tree[0], tree[1], pin, pin, pline[0], pline[1]))
            return 1
        if tree[1] != pin:
            print("  pins at %s; the tree at %s, a later patch release of the same line" % (pin, tree[1]))
        else:
            print("  %s everywhere" % pin)
    elif pin and len(pins) > 1:
        print("  %s everywhere" % pin)
    elif pin or (tree and tree[1]):
        print("  %s, in one place only: nothing to compare yet" % (pin or tree[1]))
    return 0


def main(argv):
    root, expect, mcpp_root, cronos_root = ".", None, None, None
    args = list(argv[1:])
    while args:
        a = args.pop(0)
        if a == "--expect":
            expect = args.pop(0)
        elif a == "--mcpp-root":
            mcpp_root = args.pop(0) or None
        elif a == "--cronos-root":
            cronos_root = args.pop(0) or None
        else:
            root = a
    cmake = os.path.join(root, "CMakeLists.txt")
    pyproject = os.path.join(root, "pyproject.toml")
    wheels = os.path.join(root, ".github", "workflows", "wheels.yml")
    mcpp_pyproject = os.path.join(mcpp_root, "pyproject.toml") if mcpp_root else None
    cronos_pyproject = os.path.join(cronos_root, "pyproject.toml") if cronos_root else None
    rc = 0

    own = [
        ("CMakeLists.txt project(VERSION)", grab(cmake, r'^project\(\s*canon\s+VERSION\s+' + VER)),
        ("src/interface/canon.cpp kVersion", grab(os.path.join(root, "src", "interface", "canon.cpp"),
                                                  r'kVersion\s*=\s*"' + VER + '"')),
        ("docs/doxygen/CANON.dox PROJECT_NUMBER", grab(os.path.join(root, "docs", "doxygen", "CANON.dox"),
                                                       r'^PROJECT_NUMBER[ \t]*=[ \t]*(\S+)[ \t]*$')),
        ("src/makefile version", grab(os.path.join(root, "src", "makefile"), r'^export\s+version\s*=\s*(\S+)')),
    ]
    if os.path.exists(pyproject):
        own.append(("pyproject.toml version", grab(pyproject, r'^version\s*=\s*"([^"]+)"')))
    docs_requirements = os.path.join(root, "docs", "requirements.txt")
    if os.path.exists(docs_requirements):
        own.append(("docs/requirements.txt canon-mcpp==", grab(docs_requirements, r'^canon-mcpp==' + VER + r'\s*$')))
    rc |= report("CANON version", own, {name for name, _ in own})
    if expect is not None and not rc and expect not in {v for _, v in own}:
        print("check_version.py: FAIL -- the files say %s, --expect says %s" % (own[0][1], expect))
        rc = 1

    tree = None
    if mcpp_root:
        tree = ("MCPP_ROOT pyproject.toml version", grab(mcpp_pyproject, r'^version\s*=\s*"' + VER + '"'))
    mcpp = [("wheels.yml MCPP_REF", grab(wheels, r'^\s*MCPP_REF:\s*v?' + VER)),
            ("pyproject.toml pymcpp~=", grab(pyproject, r'"pymcpp~=' + VER + '"'))]
    for k, v in enumerate(grab_all(pyproject, r'"pymcpp==' + VER + '"')):
        mcpp.append(("pyproject.toml pymcpp== (%d)" % (k + 1), v))
    rc |= report_release("MC++ release", tree, [e for e in mcpp if e[1]])

    tree = None
    if cronos_root:
        tree = ("CRONOS_ROOT pyproject.toml version", grab(cronos_pyproject, r'^version\s*=\s*"' + VER + '"'))
    cronos = [("wheels.yml CRONOS_REF", grab(wheels, r'^\s*CRONOS_REF:\s*v?' + VER))]
    rc |= report_release("CRONOS release", tree, [e for e in cronos if e[1]])

    pyb = [("CMakeLists.txt CANON_PYBIND11_TAG", grab(cmake, r'set\(CANON_PYBIND11_TAG\s+"v?' + VER + '"'))]
    if mcpp_root:
        pyb.append(("MCPP_ROOT pyproject.toml pybind11==", grab(mcpp_pyproject, r'"pybind11==' + VER + '"')))
    for k, v in enumerate(grab_all(pyproject, r'"pybind11==' + VER + '"')):
        pyb.append(("pyproject.toml pybind11== (%d)" % (k + 1), v))
    rc |= report("pybind11 release", [e for e in pyb if e[1] or e[0].startswith(("CMakeLists", "MCPP_ROOT"))],
                 {"CMakeLists.txt CANON_PYBIND11_TAG"})
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
