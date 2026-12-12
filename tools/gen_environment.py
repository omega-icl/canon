#!/usr/bin/env python3
# Copyright (C) Benoit Chachuat, Imperial College London.
# All Rights Reserved.
# This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
#
# gen_environment.py -- docs/doxygen/ENVIRONMENT.md, GENERATED from the code and a curated registry (after CRONOS's
# src/interface/gen_environment.py).
#
#   gen_environment.py --write [ROOT]    write the document
#   gen_environment.py --check [ROOT]    exit 1 if the code reads an environment variable the registry does not
#                                        document, if the registry documents one no code reads, or if the document is
#                                        not what --write would produce
#
# ROOT defaults to the repository holding this script.  Scanned: the getenv calls of the C++ sources (src/*.hpp,
# src/*.cpp, src/interface/*.cpp) and the os.environ reads of the Python check scripts (src/interface/check_*.py).
# A new environment variable therefore cannot be added silently: `make check` fails until it is described here.
# Read sites are recorded by FILE, not by line, so that ordinary edits do not make the document stale.
import os, re, sys

# ---- the registry: variable -> (group, what it does).  Written from the code (the comment at each read site). ----------
GROUPS = [
  ( 'run', 'Read by CANON at run time',
    'Each takes the place of a value compiled in, for the process that reads it.' ),
  ( 'check', 'Read by the Python checks', 'Set by the `check` target; useful to run a check script by hand.' ),
]
REGISTRY = {
  'AMPL_EXE': ( 'run', 'The AMPL executable that writes the `.nl` file of a `.mod` file (`mc::AMPLIO`, `mc::ModelReader`, '
                       '`canon.ModelReader`): an executable, or a directory holding `ampl`.  Where set, it takes the place of the '
                       'executable compiled in (`CANON__WITH_AMPL`; with CMake, `CANON_AMPL_EXECUTABLE`), and of `ampl` in '
                       'the PATH.  A build without `CANON__WITH_AMPL` reads no `.mod` file, whatever it holds.' ),
  'GAMS_EXE': ( 'run', 'The GAMS executable that converts a `.gms` file (`mc::GAMSIO`, `mc::ModelReader`, `canon.ModelReader`): '
                       'an executable, or the GAMS system directory.  Where set, it takes the place of the value compiled in '
                       '(`CANON__WITH_GAMS`; with CMake, `CANON_GAMS_SYSDIR`), and of `gams` in the PATH.  A build without '
                       '`CANON__WITH_GAMS` reads no `.gms` file, whatever it holds.' ),
  'CANON_GUROBI_LIBRARY': ( 'run', 'The Gurobi library that `mc::MIPSLV_GUROBI` loads (Gurobi 12 or later): the file itself, '
                                   'e.g. `libgurobi140.so`, or a directory holding it.  Where set, it is tried before '
                                   '`GUROBI_HOME`, the package gurobipy and the library search path.  Gurobi is loaded '
                                   'when the first model is built, never linked to CANON.' ),
  'GUROBI_HOME': ( 'run', 'The Gurobi installation: its library (`lib/`, or `bin/` on Windows) is the second place '
                          '`mc::MIPSLV_GUROBI` looks, after `CANON_GUROBI_LIBRARY`.  Also read by the Make setup and '
                          'shown by the CMake configuration, for information only.' ),
  'CANON_CPLEX_LIBRARY': ( 'run', 'The CPLEX library that `mc::MIPSLV_CPLEX` loads (CPLEX 20.1 or later): the file itself, '
                                  'e.g. `libcplex2211.so`, or a directory holding it.  Where set, it is tried before '
                                  '`CPLEX_HOME`, `CPLEX_STUDIO_DIR<release>`, the package cplex and the library search path.  '
                                  'CPLEX is loaded when the first model is built, never linked to CANON.' ),
  'CPLEX_HOME': ( 'run', 'The CPLEX Optimization Studio directory (or its subdirectory `cplex/`): its library '
                         '(`cplex/bin/<platform>/`) is the second place `mc::MIPSLV_CPLEX` looks, after '
                         '`CANON_CPLEX_LIBRARY`, and before the directories `CPLEX_STUDIO_DIR<release>` set by the installer '
                         'of CPLEX.  Also shown by the CMake configuration, for information only.' ),
  'PATH': ( 'run', 'The search path of executables: where the readers look for `gams` and `ampl` last, after `GAMS_EXE` '
                   'and `AMPL_EXE`, the value compiled in and the Python packages that carry them (gamspy_base, '
                   'ampl_module_base); the directory of the `gams` found there is the GAMS system whose libraries are '
                   'loaded.' ),
  'CANON_HSLLIB': ( 'run', 'The library of HSL routines that Ipopt loads at run time (its option `hsllib`, Ipopt 3.14 or '
                           'later), where `options.IPOPT.HSLLIB` is empty; unset, Ipopt\'s default (`libhsl.so`, '
                           '`libhsl.dylib`, `libhsl.dll`).  It decides whether MA57 and MA27 are available, hence the linear '
                           'solver that `LINMETH = AUTO` takes (MA57, then MA27, then MUMPS).' ),
  'CANON_PYPATH': ( 'check', 'Directories, separated by `os.pathsep`, that the check scripts put first on the module search '
                             'path, ahead of their own directory (where the modules of the Make setup may sit).  The `check` '
                             'target sets it to the build directory, then `PYMCPP_DIR`.' ),
}

CPP_READ = re.compile( r'getenv\(\s*"([A-Za-z_][A-Za-z0-9_]*)"\s*\)' )
PY_READ = re.compile( r'os\.environ(?:\.get\(\s*|\[\s*)["\']([A-Za-z_][A-Za-z0-9_]*)["\']' )

def scan( root ):
    """{variable: set of files reading it}, the files relative to root"""
    found = {}
    def add( var, rel ): found.setdefault( var, set() ).add( rel )
    for sub, pat, ok in ( ( 'src', CPP_READ, lambda f: f.endswith( ( '.hpp', '.cpp' ) ) ),
                          ( os.path.join( 'src', 'interface' ), CPP_READ, lambda f: f.endswith( '.cpp' ) ),
                          ( os.path.join( 'src', 'interface' ), PY_READ,
                            lambda f: f.startswith( 'check_' ) and f.endswith( '.py' ) ) ):
        d = os.path.join( root, sub )
        if not os.path.isdir( d ): continue
        for f in sorted( os.listdir( d ) ):
            if not ok( f ) or not os.path.isfile( os.path.join( d, f ) ): continue
            for line in open( os.path.join( d, f ), errors='ignore' ):
                s = line.strip()
                if s.startswith( ( '//', '#' ) ): continue
                for m in pat.finditer( line ):
                    add( m.group( 1 ), os.path.join( sub, f ).replace( os.sep, '/' ) )
    return found

def render( found ):
    out = [ '# Environment variables', '',
            '<!-- GENERATED by tools/gen_environment.py -- do not edit; regenerate with the gen-environment target. -->', '',
            'CANON is configured through its **options** (`MINLGO::Options`, `NLPSLV::Options`, ...) and through the',
            'switches it is compiled with (`BUILD_CMAKE.md`; the CMake variables such as `HIGHS_HOME` are read when the',
            'build is configured, not at run time).  The environment variables below are what remains: where to find an',
            'executable or a library at run time, and what the checks are given.  **None of them is needed to solve a model**',
            'built in code with the open-source solvers.', '' ]
    for key, title, intro in GROUPS:
        rows = sorted( v for v, ( g, _ ) in REGISTRY.items() if g == key )
        out += [ '## ' + title, '', intro, '', '| variable | what it does | read in |', '|---|---|---|' ]
        for v in rows:
            out.append( '| `%s` | %s | %s |' % ( v, REGISTRY[ v ][ 1 ], ', '.join( '`%s`' % f for f in sorted( found.get( v, [] ) ) ) ) )
        out.append( '' )
    return '\n'.join( out )

def main():
    a = sys.argv[ 1: ]
    if not a or a[ 0 ] not in ( '--write', '--check' ) or len( a ) > 2:
        sys.stderr.write( 'usage: gen_environment.py --write|--check [ROOT]\n' ); return 2
    root = a[ 1 ] if len( a ) > 1 else os.path.dirname( os.path.dirname( os.path.abspath( __file__ ) ) )
    doc = os.path.join( root, 'docs', 'doxygen', 'ENVIRONMENT.md' )
    found = scan( root )
    undocumented = sorted( set( found ) - set( REGISTRY ) )
    stale = sorted( set( REGISTRY ) - set( found ) )
    text = render( found )
    if a[ 0 ] == '--write':
        if undocumented or stale:
            print( 'gen_environment.py: undocumented %s, stale %s -- fix the registry first' % ( undocumented, stale ) ); return 1
        open( doc, 'w' ).write( text ); print( 'wrote %s (%d variables)' % ( doc, len( REGISTRY ) ) ); return 0
    bad = []
    if undocumented: bad.append( 'read by the code but NOT documented: ' + ', '.join( undocumented ) )
    if stale: bad.append( 'documented but read by no code: ' + ', '.join( stale ) )
    if not bad and not os.path.exists( doc ):
        bad.append( 'docs/doxygen/ENVIRONMENT.md does not exist (generate it with the gen-environment target)' )
    elif not bad and open( doc ).read() != text:
        bad.append( 'docs/doxygen/ENVIRONMENT.md is out of date (regenerate it with the gen-environment target)' )
    if bad:
        print( 'gen_environment.py --check: ' + '; '.join( bad ) ); return 1
    print( 'gen_environment.py --check: the %d environment variables are documented and docs/doxygen/ENVIRONMENT.md is up to date'
           % len( REGISTRY ) )
    return 0

sys.exit( main() )
