# Tests for the Python binding of mc::ModelReader, the reader of GAMS and AMPL models used on its own:
#  - an AMPL .nl file read into a DAG: variables, names, bounds, types, initial point, objective, constraints
#  - objective and constraints evaluated on the DAG, in floating-point and interval arithmetic, and differentiated
#  - a file that cannot be read, a model replaced by a second read, a model copied into a solver
#  - an AMPL .mod file, with a stand-in for the AMPL executable (AMPL_EXE)
#  - a GAMS .gms file, where a gams executable is found (GAMS_EXE, the GAMS system compiled in, the Python package
#    gamspy_base, or the PATH): the same model as the .nl file, and nothing left where the reader runs
#
# Usage: python3 check_READER.py
# Exit code 77 (nothing to test) in a build without the AMPL MP reader of .nl files.
# The MC++ module is imported as pymcpp, or pymc if pymcpp is not found.

import sys

# The directories of CANON_PYPATH (set by `make check`: the build directory of canon, then that of pymcpp) come first
# on the module search path -- ahead of the directory of this script, where a module of the Make setup may sit
import os
sys.path[:0] = [ d for d in os.environ.get( "CANON_PYPATH", "" ).split( os.pathsep ) if d ]

try:
  import pymcpp as pymc
except ImportError:
  import pymc
import canon
print( "canon:", canon.__file__, "  pymcpp:", pymc.__file__ )

import math, stat, tempfile

READER = canon.ModelReader
nfail = 0

def check( ok, what ):
  global nfail
  print( "  ok    " if ok else "  FAIL  ", what )
  nfail += not ok

def near( a, b, tol=1e-12 ):
  return abs( a - b ) <= tol * ( 1. + abs( b ) )

def refused( f ):
  # ModelReader exceptions are raised as RuntimeError
  try:
    f()
  except RuntimeError as e:
    print( "        ", e )
    return True
  return False

readers = canon.build_info()["readers"]
print( "readers:", readers )

# Without a reader of a kind, a file of that kind is refused; another extension is not read
R = READER()
check( R.dag() is None and R.var_decision == [] and R.ini_decision == [], "no model before read" )
check( R.read( "model.txt" ) is False and R.dag() is None, "extension that is not .gms, .nl or .mod: not read" )
if not readers["GAMS"]:
  check( refused( lambda: READER().read( "model.gms" ) ), "GAMS model in a build without the GAMS reader: refused" )
if not readers["AMPL"]:
  check( refused( lambda: READER().read( "model.mod" ) ), "AMPL .mod file in a build without the AMPL executable: refused" )
if not readers["MP"]:
  check( refused( lambda: READER().read( "model.nl" ) ), "AMPL .nl file in a build without AMPL MP: refused" )
  print( "PASSED" if not nfail else "FAILED: " + str( nfail ) )
  sys.exit( nfail if nfail else 77 )

# The model ex7_2_2 of test/Reader, as AMPL writes it (.nl file, and the names of the variables and constraints):
#   min -x4
#   s.t. e2: 0.09755988 x1 x5 + x1 = 1              e5: 0.03527172 x4 x6 + x4 - x1 + x2 - x3 = 0
#        e3: 0.0965842812 x2 x6 + x2 - x1 = 0       e6: sqrt(x5) + sqrt(x6) <= 4
#        e4: 0.0391908 x3 x5 + x3 + x1 = 1          0 <= x1,...,x4 <= 1,  1e-5 <= x5, x6 <= 16, initially 1e-5
NL = """g3 0 1 0	# problem ex7_2_2
 6 5 1 0 4	# vars, constraints, objectives, ranges, eqns
 5 0	# nonlinear constraints, objectives
 0 0	# network constraints: nonlinear, linear
 6 0 0	# nonlinear vars in constraints, objectives, both
 0 0 0 1	# linear network variables; functions; arith, flags
 0 0 0 0 0	# discrete variables: binary, integer, nonlinear (b,c,o)
 15 1	# nonzeros in Jacobian, gradients
 3 2	# max name lengths: constraints, variables
 0 0 0 0 0	# common exprs: b,c,o,c1,o1
b
0 0 1
0 0 1
0 0 1
0 0 1
0 1e-05 16
0 1e-05 16
x2
4 1e-05
5 1e-05
r
4 1
4 0
4 1
4 0
1 4
C0
o2
o2
n0.09755988
v0
v4
C1
o2
o2
n0.0965842812
v1
v5
C2
o2
o2
n0.0391908
v2
v4
C3
o2
o2
n0.03527172
v3
v5
C4
o0
o39
v4
o39
v5
O0 0
n0
k5
4
6
8
9
12
J0 2
0 1
4 0
J1 3
0 -1
1 1
5 0
J2 3
0 1
2 1
4 0
J3 5
0 -1
1 1
2 -1
3 1
5 0
J4 2
4 0
5 0
G0 1
3 -1
"""

def model( x ):
  # Objective and constraints as the reader holds them, for numbers
  x1, x2, x3, x4, x5, x6 = x
  f = -x4
  g = [ 0.09755988*x1*x5 + x1 - 1.,
        0.0965842812*x2*x6 + x2 - x1,
        0.0391908*x3*x5 + x3 + x1 - 1.,
        0.03527172*x4*x6 + x4 - x1 + x2 - x3,
        4. - ( math.sqrt( x5 ) + math.sqrt( x6 ) ) ]
  return f, g

EQ, LE, GE = canon.BASEOPT.EQ, canon.BASEOPT.LE, canon.BASEOPT.GE
MIN = canon.BASEOPT.MIN
xpt = [ 0.3, 0.6, 0.2, 0.7, 4., 9. ]

with tempfile.TemporaryDirectory() as tmp:
  stub = os.path.join( tmp, "ex7_2_2" )
  open( stub + ".nl", "w" ).write( NL )
  open( stub + ".col", "w" ).write( "".join( "x%d\n" % i for i in range( 1, 7 ) ) )
  open( stub + ".row", "w" ).write( "".join( "e%d\n" % i for i in range( 2, 7 ) ) + "obj\n" )

  # .nl file
  R = READER()
  check( R.read( stub + ".nl" ) is True, ".nl file read" )
  DAG, X = R.dag(), R.var_decision
  check( isinstance( DAG, pymc.FFGraph ) and len( X ) == 6 and all( isinstance( x, pymc.FFVar ) for x in X ),
         "DAG and 6 variables, of the types of pymcpp" )
  check( [ str( x ) for x in X ] == [ "x1", "x2", "x3", "x4", "x5", "x6" ], "variables named as in the file" )
  check( R.lb_decision == [0.]*4 + [1e-5]*2 and R.ub_decision == [1.]*4 + [16.]*2 and R.typ_decision == [0]*6,
         "bounds and types of the variables" )
  check( R.ini_decision == [0.]*4 + [1e-5]*2, "initial point of the file" )
  osense, F, _ = R.var_objective
  ctype, G, _, _ = R.var_constraint
  check( osense == [MIN] and len( F ) == 1, "one objective, to minimize" )
  check( ctype == [EQ]*4 + [GE] and len( G ) == 5, "4 equality constraints, and the inequality as >= 0" )

  # Evaluation on the DAG
  fref, gref = model( xpt )
  fval = DAG.eval( F, X, xpt )
  gval = DAG.eval( G, X, xpt )
  check( len( fval ) == 1 and near( fval[0], fref ), "objective evaluated on the DAG: %g" % fval[0] )
  check( len( gval ) == 5 and all( near( a, b ) for a, b in zip( gval, gref ) ),
         "constraints evaluated on the DAG: " + " ".join( "%.6g" % g for g in gval ) )
  fref0, gref0 = model( R.ini_decision )
  check( all( near( a, b ) for a, b in zip( DAG.eval( F + G, X, R.ini_decision ), [fref0] + gref0 ) ),
         "objective and constraints evaluated together at the initial point" )
  Ibox = [ pymc.Interval( l, u ) for l, u in zip( R.lb_decision, R.ub_decision ) ]
  Ig = DAG.eval( G, X, Ibox )
  check( all( i.l <= g <= i.u for i, g in zip( Ig, gref ) ) and near( Ig[4].l, -4. ) and near( Ig[4].u, 4. - 2.*1e-5**.5 ),
         "constraints evaluated in interval arithmetic over the box of the variables: e6 in [%g, %g]" % ( Ig[4].l, Ig[4].u ) )
  rows, cols, dG = DAG.bdiff( [G[0]], X )
  dGval = dict( zip( cols, DAG.eval( dG, X, xpt ) ) )
  check( rows == [0, 0] and sorted( cols ) == [0, 4] and near( dGval[0], 0.09755988*xpt[4] + 1. ) and near( dGval[4], 0.09755988*xpt[0] ),
         "gradient of a constraint by differentiation of the DAG: 2 nonzero entries" )

  # Without the initial point; with the display of the model, which goes to sys.stdout
  R2 = READER()
  check( R2.read( stub + ".nl", init=False ) and R2.ini_decision == [], "read without the initial point" )
  import io, contextlib
  buf = io.StringIO()
  with contextlib.redirect_stdout( buf ):
    ok = READER().read( stub + ".nl", verb=1 )
  check( ok and "x5:" in buf.getvalue() and "min:" in buf.getvalue() and "e6:" in buf.getvalue(),
         "display of the model read sent to sys.stdout (%d lines)" % len( buf.getvalue().splitlines() ) )

  # File that cannot be read: False, message on sys.stderr, model left as it was
  buf = io.StringIO()
  with contextlib.redirect_stderr( buf ):
    ok = R2.read( os.path.join( tmp, "missing.nl" ) )
  check( ok is False and len( buf.getvalue() ) > 0 and len( R2.var_decision ) == 6,
         "missing file: read returns False, with a message on sys.stderr: " + buf.getvalue().strip() )

  # A second read replaces the model
  open( stub + "b.nl", "w" ).write( NL.replace( "O0 0\n", "O0 1\n" ).replace( "0 1e-05 16\n0 1e-05 16", "0 1e-05 16\n0 1e-05 25" ) )
  check( R2.read( stub + "b.nl" ) and R2.var_objective[0] == [canon.BASEOPT.MAX] and R2.ub_decision[5] == 25.
         and len( R2.var_constraint[1] ) == 5 and [ str( x ) for x in R2.var_decision ] == [ "x%d" % i for i in range( 6 ) ]
         and near( R2.dag().eval( R2.var_constraint[1], R2.var_decision, xpt )[4], gref[4] ),
         "second read: model replaced (5 constraints, not 10), variables x0,... without a .col file" )

  # The model read copied into a solver, where it stays valid for as long as the solver
  if canon.NLPSLV.available_solvers():
    NLP = canon.NLPSLV()
    NLP.set( R )
    NLP.options.DISPLEVEL = 0
    NLP.setup()
    NLP.solve( [ max( 0.5, x ) for x in R.ini_decision ] )
    xs, fs = NLP.solution.x, NLP.solution.f
    check( NLP.status == canon.NLPSLV.SUCCESSFUL and max( abs( g ) for g in DAG.eval( G[:4], X, xs ) ) < 1e-6
           and DAG.eval( G[4:], X, xs )[0] > -1e-6 and near( fs[0], DAG.eval( F, X, xs )[0], 1e-9 ),
           "model copied into NLPSLV with set, solved by " + NLP.solver.name + ": local solution f = %.6f, feasible in the DAG of the reader" % fs[0] )

  # .mod file: the AMPL executable writes the .nl file that is read; here a stand-in, given with AMPL_EXE, which
  # writes the .nl file above
  if readers["AMPL"]:
    exe = os.path.join( tmp, "ampl_standin" )
    open( exe, "w" ).write( "#!/bin/sh\ncp '%s.nl' '%s.nl'\ncp '%s.col' '%s.col'\n" % ( stub, stub + "m", stub, stub + "m" ) )
    os.chmod( exe, os.stat( exe ).st_mode | stat.S_IXUSR )
    open( stub + "m.mod", "w" ).write( "# model text, not read by the stand-in\n" )
    env = os.environ.get( "AMPL_EXE" )
    os.environ["AMPL_EXE"] = exe
    R3 = READER()
    ok = R3.read( stub + "m.mod" )
    check( ok and len( R3.var_decision ) == 6 and near( R3.dag().eval( R3.var_objective[1], R3.var_decision, xpt )[0], fref ),
           ".mod file read through the executable of AMPL_EXE (a stand-in)" )
    os.environ["AMPL_EXE"] = os.path.join( tmp, "no_such_ampl" )
    buf = io.StringIO()
    with contextlib.redirect_stderr( buf ):
      ok = READER().read( stub + "m.mod" )
    check( ok is False and "not found" in buf.getvalue(), "AMPL executable not found: read returns False, with a message on sys.stderr" )
    if env is None: del os.environ["AMPL_EXE"]
    else: os.environ["AMPL_EXE"] = env

  # The DAG keeps its reader: variables and expressions stay valid once the name of the reader is gone
  del R
  import gc; gc.collect()
  check( near( DAG.eval( F, X, xpt )[0], fref ), "DAG still valid after the reader went out of scope" )

# The same model in a GAMS file, read through the gams executable that canon.build_info()["gams"] names
GMS = """Variables  x1,x2,x3,x4,x5,x6,objvar;
Positive Variables  x1,x2,x3,x4;
Equations  e1,e2,e3,e4,e5,e6;
e1..    x4 + objvar =E= 0;
e2.. 0.09755988*x1*x5 + x1 =E= 1;
e3.. 0.0965842812*x2*x6 + x2 - x1 =E= 0;
e4.. 0.0391908*x3*x5 + x3 + x1 =E= 1;
e5.. 0.03527172*x4*x6 + x4 - x1 + x2 - x3 =E= 0;
e6.. x5**0.5 + x6**0.5 =L= 4;
x1.up = 1; x2.up = 1; x3.up = 1; x4.up = 1;
x5.lo = 1E-5; x5.up = 16; x6.lo = 1E-5; x6.up = 16;
Model m / all /;
Solve m using NLP minimizing objvar;
"""
gams = canon.build_info().get( "gams" )
if readers["GAMS"] and gams and gams["found"]:
  print( "GAMS:", gams["executable"], "from", gams["from"] )
  with tempfile.TemporaryDirectory() as tmp:
    gms = os.path.join( tmp, "ex7 2 2.gms" )          # a space in the path
    open( gms, "w" ).write( GMS )
    cwd = os.getcwd()
    os.chdir( tmp )
    try:
      RG = READER()
      ok = RG.read( gms )
    finally:
      os.chdir( cwd )
    check( ok is True, ".gms file read through " + gams["executable"] )
    check( sorted( os.listdir( tmp ) ) == [ "ex7 2 2.gms" ], "nothing left where the reader ran: " + " ".join( sorted( os.listdir( tmp ) ) ) )
    if ok:
      XG = RG.var_decision
      osense, FG, _ = RG.var_objective
      ctype, GG, _, _ = RG.var_constraint
      xg = { str( x ): v for x, v in zip( XG, xpt + [ -xpt[3] ] ) }   # objvar, if kept, at its value -x4
      vals = [ xg.get( str( x ), 0. ) for x in XG ]
      fref, gref = model( xpt )
      fG = RG.dag().eval( FG, XG, vals )[0] if FG else None
      check( osense == [MIN] and fG is not None and near( fG, fref, 1e-9 ),
             "objective of the GAMS model at the point of the .nl checks: %s (%g)" % ( fG, fref ) )
      gG = sorted( abs( g ) for g in RG.dag().eval( GG, XG, vals ) )
      check( all( any( near( abs( a ), b, 1e-9 ) for b in gG ) for a in gref ),
             "constraints of the GAMS model at that point: those of the .nl file, up to the sign" )
else:
  print( "GAMS: no reader in this build, or no gams executable found -- .gms file not read" )

# Options of the AMPL reader
check( canon.AMPLIO.options.PRESOLVE is False, "AMPLIO.options.PRESOLVE is off by default" )

print( "PASSED" if not nfail else "FAILED: " + str( nfail ) )
sys.exit( nfail )
