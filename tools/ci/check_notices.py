#!/usr/bin/env python3
# Copyright (C) Benoit Chachuat, Imperial College London.
# All Rights Reserved.
# This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
#
# Fail if a repaired wheel bundles a library that THIRD_PARTY_NOTICES.txt does not cover (after CRONOS's).
#   python tools/ci/check_notices.py THIRD_PARTY_NOTICES.txt WHEEL_OR_DIRECTORY [...]
# The libraries a wheel bundles depend on the platform and the build image (auditwheel, delocate and delvewheel copy
# whatever the module links), so the notices are checked against the wheels themselves.  A directory argument is
# searched for *.whl here, not by the shell, so the same command works under bash and PowerShell.  Bundled libraries
# are found wherever the repair tools put them -- <pkg>.libs/ (auditwheel), <pkg>.dylibs/ (delocate),
# <pkg>-<ver>.data/platlib/ or <pkg>.libs/ (delvewheel) -- as any shared library below the wheel's root.
# A library that holds another one compiled in (INSIDE) needs the notice of that one too.
import glob, os, re, sys, zipfile

# bundled library (normalised name prefix) -> the "Name:" of its notice block
COVER = {
  "libopenblas": "OpenBLAS", "libblas": "LAPACK", "liblapack": "LAPACK", "libsatlas": "ATLAS", "libtatlas": "ATLAS",
  "libgfortran": "GCC runtime", "libquadmath": "GCC runtime", "libgomp": "GCC runtime", "libgcc_s": "GCC runtime",
  "libomp": "LLVM OpenMP runtime",
  "msvcp140": "Microsoft Visual C++ runtime", "vcruntime140": "Microsoft Visual C++ runtime",
  "vcomp140": "Microsoft Visual C++ runtime", "concrt140": "Microsoft Visual C++ runtime",
  "libsuitesparseconfig": "SuiteSparse SuiteSparse_config", "libbtf": "SuiteSparse BTF",
  "libhighs": "HiGHS", "libipopt": "Ipopt", "libcoinmumps": "MUMPS", "libboost_program_options": "Boost",
  # Boost.Container: a dependency of Boost.Program_options in the recent Boost releases of Homebrew and vcpkg
  "libboost_container": "Boost",
  # Windows: SuiteSparse, HiGHS, Ipopt and Boost name their DLLs without the "lib" prefix
  "suitesparseconfig": "SuiteSparse SuiteSparse_config", "btf": "SuiteSparse BTF", "highs": "HiGHS",
  "ipopt": "Ipopt", "boost_program_options": "Boost", "boost_container": "Boost",
  # Windows: Ipopt, MUMPS and OpenBLAS as built by conda-forge (tools/ci/build_deps.sh) -- the sequential MUMPS in
  # double precision is dmumps.dll, OpenBLAS is openblas.dll, and libblas.dll and liblapack.dll (above) pass the calls
  # of Ipopt and MUMPS on to it
  "dmumps": "MUMPS", "openblas": "OpenBLAS",
  # Windows: SLSQP as a library of its own, built by tools/ci/build_deps.sh with a MinGW gfortran
  "slsqp": "SLSQP",
}
# What a bundled library holds compiled in, without it being a file of the wheel: conda-forge builds MUMPS and
# OpenBLAS for Windows with LLVM Flang, whose run-time library is linked into them ...
INSIDE = { "dmumps": ( "LLVM Flang run-time library", ), "openblas": ( "LLVM Flang run-time library", ),
           # ... and slsqp.dll has the run-time libraries of gfortran and of MinGW-w64 linked in
           "slsqp": ( "GCC runtime libraries", "MinGW-w64 runtime" ) }
LIB = re.compile( r"\.(dll|dylib)$|\.so(\.\d+)*$", re.I )

def bundled( wheel ):
    out = set()
    for n in zipfile.ZipFile( wheel ).namelist():
        if "/" not in n or n.endswith( "/" ) or ".dist-info/" in n: continue      # the module itself sits at the root
        base = n.rsplit( "/", 1 )[ -1 ]
        if not LIB.search( base ): continue
        name = re.sub( r"-([0-9a-f]{32}|[0-9a-f]{8})(?=\.)", "", base )             # delvewheel's or auditwheel's hash
        name = re.split( r"[.]", name, maxsplit = 1 )[ 0 ]                                     # extension and version
        name = re.sub( r"-[\d.]+$", "", name ).lower()                              # e.g. libgcc_s_seh-1
        out.add( name )
    return sorted( out )

def main():
    notices, args = sys.argv[ 1 ], sys.argv[ 2: ]
    wheels = []
    for a in args:
        wheels += sorted( glob.glob( os.path.join( a, "*.whl" ) ) ) if os.path.isdir( a ) else [ a ]
    if not wheels:
        print( "check_notices.py: no wheel found in %s" % args ); return 1
    names = re.findall( r"^Name: (.*)$", open( notices, encoding = "utf-8" ).read(), flags = re.M )
    bad = []
    for w in wheels:
        libs = bundled( w ); short = os.path.basename( w )
        for lib in libs:
            key = next( ( k for k in COVER if lib.startswith( k ) ), None )
            if key is None:
                bad.append( "%s: bundles %s, which has no entry in this script's table" % ( short, lib ) )
            elif not any( n.startswith( COVER[ key ] ) for n in names ):
                bad.append( "%s: bundles %s, but '%s' has no notice in %s" % ( short, lib, COVER[ key ], notices ) )
            for inside in INSIDE.get( key, () ):
                if not any( n.startswith( inside ) for n in names ):
                    bad.append( "%s: bundles %s, hence '%s', which has no notice in %s"
                                % ( short, lib, inside, notices ) )
        print( "%s: %d bundled libraries checked (%s)" % ( short, len( libs ), " ".join( libs ) ) )
    for b in bad: print( "  MISSING " + b )
    return 1 if bad else 0

sys.exit( main() )
