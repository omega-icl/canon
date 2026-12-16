# Tests for the Python binding of mc::ModelReader, the reader of GAMS and AMPL models used on its own:
#  - an AMPL .nl file read into a DAG: variables, names, bounds, types, initial point, objective, constraints
#  - objective and constraints evaluated on the DAG, in floating-point and interval arithmetic, and differentiated
#  - a file that cannot be read, a model replaced by a second read, a model copied into a solver
#  - an AMPL .mod file, with a stand-in for the AMPL executable (AMPL_EXE)
#  - a GAMS .gms file, where a gams executable is found (GAMS_EXE, the GAMS system compiled in, the Python package
#    gamspy_base, or the PATH), by each route of canon.GAMSIO.options.ROUTE -- through an AMPL .nl file that GAMS
#    writes (NL, the default), and through the GAMS libraries (API): the same model as the .nl file, and nothing left
#    where the reader runs; indexed names; functions that GAMS does not write in a .nl file; a model without
#    objective, and one with complementarity conditions, which is refused; the constant factors of the products
#    gathered by both routes (AMPLIO.options.FORM). The route API is not tested where the
#    GAMS libraries cannot be loaded for want of a recent C++ runtime library (libstdc++), nor on MS-Windows where
#    they do not load the control file that GAMS wrote (a known gap: see CHANGES.md)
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
    if os.name == "nt":
      # MS-Windows: a batch file, which cmd.exe runs by its name
      exe = os.path.join( tmp, "ampl_standin.cmd" )
      open( exe, "w" ).write( '@echo off\ncopy /y "%s.nl" "%s.nl" > nul\ncopy /y "%s.col" "%s.col" > nul\n'
                              % ( stub, stub + "m", stub, stub + "m" ) )
    else:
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
# A model with indexed variables and equations, an integer variable, a maximum, and initial levels
GMS_INDEXED = """Set i /a,b-1/; Set j /p,q/;
Variables x(i,j), z; Integer Variable n; Equations obj, c1(i);
x.lo(i,j) = -1; x.up(i,j) = 2; x.l(i,j) = 0.5; n.up = 7; n.l = 3;
obj.. z =E= sum((i,j), sqr(x(i,j))) + n;
c1(i).. sum(j, x(i,j)) - n =G= 0.5;
Model m / all /;
Solve m using MINLP maximizing z;
"""
# Models that GAMS does not write as a .nl file (errorf), or not correctly (arctan2)
GMS_FUNCTION = """Variables x, y, z; Equations obj, c1;
x.lo = 0.1; x.up = 3; y.lo = 0.2; y.up = 2;
obj.. z =E= x + y;
c1.. %s =L= 5;
Model m / all /;
Solve m using NLP minimizing z;
"""
# A model without objective, and a complementarity model
GMS_NOOBJ = """Variables x, y; Equations e1, e2; x.l = 1; y.l = 2;
e1.. x*y =E= 2;
e2.. x + sqr(y) =E= 5;
Model m / all /;
Solve m using CNS;
"""
GMS_MCP = """Positive Variables x, y; Equations e1, e2;
e1.. x + 2*y - 2 =G= 0;
e2.. sqr(x) + y - 1 =G= 0;
Model m / e1.x, e2.y /;
Solve m using MCP;
"""
# A model that GAMS does not compile: y is not declared
GMS_ERROR = """Variable x; Equation e;
e.. x =E= y;
Model m / all /;
Solve m using NLP minimizing x;
"""

# Functions that are not quadratic, with constant factors spread over their products
GMS_FACTORS = """Variables x, y, z, w, obj;
Equations e1, e2, e3;
e1.. obj =E= x + y;
e2.. 3*x*y*z + x*(5*y)*w =G= 1;
e3.. 2*x*y*exp(z) - 7*y*x*exp(z) =L= 4;
x.lo = 0; x.up = 1; y.lo = 0; y.up = 1; z.lo = 0; z.up = 1; w.lo = 0; w.up = 1;
Model m / all /;
Solve m using NLP minimizing obj;
"""

def read_gams( text, name="model.gms" ):
  # Read a GAMS model from a new directory, which is also the current one during the read. Returns the reader,
  # whether the model was read, the messages sent to sys.stderr, and what the read left in the directory
  import io, contextlib, re, shutil
  with tempfile.TemporaryDirectory() as tmp:
    gms = os.path.join( tmp, name )
    open( gms, "w" ).write( text )
    cwd = os.getcwd()
    os.chdir( tmp )
    buf = io.StringIO()
    try:
      RG = READER()
      with contextlib.redirect_stderr( buf ):
        ok = RG.read( gms )
    finally:
      os.chdir( cwd )
    left = sorted( f for f in os.listdir( tmp ) if f != name )
  # The scratch directory of a failed read is kept for its log and listing, and named in the message: removed here
  for d in re.findall( r"Check (.*?)[/\\](?:listing|gams\.log)", buf.getvalue() ):
    if os.path.basename( d ).startswith( "canon_gams_" ): shutil.rmtree( d, ignore_errors=True )
  return RG, ok, buf.getvalue(), left

gams = canon.build_info().get( "gams" )
if readers["GAMS"] and gams and gams["found"]:
  print( "GAMS:", gams["executable"], "from", gams["from"] )
  NLROUTE, APIROUTE = canon.GAMSIO.NL, canon.GAMSIO.API
  default = canon.GAMSIO.options.ROUTE
  check( default == ( NLROUTE if readers["MP"] else APIROUTE ),
         "GAMSIO.options.ROUTE is " + default.name + " by default" )
  fref, gref = model( xpt )
  api_usable = True
  for route in ( [ NLROUTE ] if readers["MP"] else [] ) + [ APIROUTE ]:
    canon.GAMSIO.options.ROUTE = route
    tag = "route " + route.name + ": "
    RG, ok, msg, left = read_gams( GMS, "ex7 2 2.gms" )                    # a space in the path
    if route == APIROUTE and not ok and "GLIBCXX" in msg:
      # GAMS libraries built with a more recent compiler than the C++ runtime library of this system
      api_usable = False
      print( "  --    ", tag + "not tested, the GAMS libraries cannot be loaded here:" )
      print( "        ", msg.strip().replace( "\n", "\n         " ) )
      check( "LD_PRELOAD" in msg and ( "GAMSIO::NL" in msg or not readers["MP"] ),
             tag + "the message tells how to load them, and the other route" )
      check( left == [], tag + "nothing left where the reader ran" )
      continue
    if route == APIROUTE and not ok and os.name == "nt" and "control file" in msg:
      # Known gap on MS-Windows: the GAMS libraries do not load the control file that GAMS wrote
      api_usable = False
      print( "  --    ", tag + "not tested, a known gap on MS-Windows:" )
      print( "        ", msg.strip().replace( "\n", "\n         " ) )
      check( "scratch directory holds" in msg and ( "GAMSIO::NL" in msg or not readers["MP"] ),
             tag + "the message tells what GAMS left in its scratch directory, and the other route" )
      check( left == [], tag + "nothing left where the reader ran" )
      continue
    check( ok is True, tag + ".gms file read through " + gams["executable"] + ( "" if ok else ": " + msg.strip() ) )
    check( left == [], tag + "nothing left where the reader ran" + ( "" if not left else ": " + " ".join( left ) ) )
    if not ok: continue
    XG = RG.var_decision
    osense, FG, _ = RG.var_objective
    ctype, GG, _, _ = RG.var_constraint
    xg = { str( x ): v for x, v in zip( XG, xpt + [ -xpt[3] ] ) }   # objvar, if kept, at its value -x4
    vals = [ xg.get( str( x ), 0. ) for x in XG ]
    fG = RG.dag().eval( FG, XG, vals )[0] if FG else None
    check( osense == [MIN] and fG is not None and near( fG, fref, 1e-9 ),
           tag + "objective of the GAMS model at the point of the .nl checks: %s (%g)" % ( fG, fref ) )
    gG = sorted( abs( g ) for g in RG.dag().eval( GG, XG, vals ) )
    check( len( GG ) == 5 and all( any( near( abs( a ), b, 1e-9 ) for b in gG ) for a in gref ),
           tag + "constraints of the GAMS model at that point: those of the .nl file, up to the sign" )
    ini = dict( zip( ( str( x ) for x in XG ), RG.ini_decision ) )
    check( all( ini.get( "x%d" % i ) == v for i, v in zip( range( 1, 7 ), [0.]*4 + [1e-5]*2 ) ),
           tag + "initial point: the levels of the variables in GAMS" )

    # Indexed names, integer variable, maximum, initial levels
    RG, ok, msg, left = read_gams( GMS_INDEXED )
    check( ok is True and left == [], tag + "model with indexed variables read" + ( "" if ok else ": " + msg.strip() ) )
    if ok:
      names = [ str( x ) for x in RG.var_decision ]
      check( sorted( names ) == sorted( [ "x_a_p", "x_a_q", "x_b1_p", "x_b1_q", "n" ] ),
             tag + "indexed variables named x_a_p, ..., as x(a,p) of GAMS: " + " ".join( names ) )
      k = names.index( "n" )
      check( RG.typ_decision[k] == 1 and RG.ub_decision[k] == 7. and RG.ini_decision[k] == 3.
             and all( t == 0 and l == -1. and u == 2. and v == .5 for i, ( t, l, u, v ) in enumerate( zip(
               RG.typ_decision, RG.lb_decision, RG.ub_decision, RG.ini_decision ) ) if i != k ),
             tag + "types, bounds and initial levels of its variables" )
      pt = [ 3. if i == k else 0.25*( i+1 ) for i in range( 5 ) ]
      xv = dict( zip( names, pt ) )
      fv = RG.dag().eval( RG.var_objective[1], RG.var_decision, pt )[0]
      gv = sorted( abs( g ) for g in RG.dag().eval( RG.var_constraint[1], RG.var_decision, pt ) )
      gr = sorted( abs( xv["x_%s_p" % i] + xv["x_%s_q" % i] - 3. - .5 ) for i in ( "a", "b1" ) )
      check( RG.var_objective[0] == [canon.BASEOPT.MAX]
             and near( fv, sum( v*v for n, v in xv.items() if n != "n" ) + 3., 1e-9 )
             and len( gv ) == 2 and all( near( a, b, 1e-9 ) for a, b in zip( gv, gr ) ),
             tag + "its objective, to maximize, and its two constraints at a point" )

    # Functions: errorf is not written in a .nl file by GAMS, arctan2 not correctly; the GAMS libraries read both
    for fct, key, expr, val in (
        ( "errorf", "errf", "errorf(x) + y", .5*( 1. + math.erf( .7/math.sqrt( 2. ) ) ) + 1.1 ),
        ( "arctan2", "arctan2", "arctan2(x,y) + y", math.atan2( .7, 1.1 ) + 1.1 ) ):
      RG, ok, msg, left = read_gams( GMS_FUNCTION % expr )
      if route == NLROUTE:
        check( ok is False and key in msg and "GAMSIO::API" in msg and left == [],
               tag + "model with " + fct + " refused, with a message that names the function and the other route" )
      else:
        names = [ str( x ) for x in RG.var_decision ] if ok else []
        gv = RG.dag().eval( RG.var_constraint[1], RG.var_decision,
                            [ { "x": .7, "y": 1.1 }[n] for n in names ] ) if ok else []
        check( ok is True and len( gv ) == 1 and near( abs( gv[0] ), abs( val - 5. ), 1e-7 ),
               tag + "model with " + fct + " read, and its constraint evaluated" )

    # A polynomial that follows another function; a model without objective; a complementarity model
    RG, ok, msg, left = read_gams( GMS_FUNCTION % "log10(x) + poly(x,1,2,3,4)" )
    names = [ str( x ) for x in RG.var_decision ] if ok else []
    gv = RG.dag().eval( RG.var_constraint[1], RG.var_decision,
                        [ { "x": .7, "y": 1.1 }[n] for n in names ] ) if ok else []
    val = math.log10( .7 ) + 1. + 2.*.7 + 3.*.7**2 + 4.*.7**3
    check( ok is True and len( gv ) == 1 and near( abs( gv[0] ), abs( val - 5. ), 1e-9 ),
           tag + "function poly after another function: constraint evaluated" + ( "" if ok else ": " + msg.strip() ) )
    # Constant factors gathered in the functions that are not quadratic, by either route (AMPLIO.options.FORM)
    pt = { "x": .3, "y": .6, "z": .2, "w": .9, "obj": .9 }
    ref = [ abs( 3.*.3*.6*.2 + 5.*.3*.6*.9 - 1. ), abs( -5.*.3*.6*math.exp( .2 ) - 4. ) ]
    form0, res = canon.AMPLIO.options.FORM, {}
    for form in ( canon.AMPLIO.ASIS, canon.AMPLIO.QUAD ):
      canon.AMPLIO.options.FORM = form
      RG, ok, msg, left = read_gams( GMS_FACTORS )
      GG, XG = ( RG.var_constraint[1], RG.var_decision ) if ok else ( [], [] )
      gv = [ abs( g ) for g in RG.dag().eval( GG, XG, [ pt[str( x )] for x in XG ] ) ] if ok else []
      res[form] = ( ok and all( any( near( a, b, 1e-9 ) for b in gv ) for a in ref ),
                    len( RG.dag().subgraph( GG ).l_op ) if ok else 0 )
    canon.AMPLIO.options.FORM = form0
    check( res[canon.AMPLIO.ASIS][0] and res[canon.AMPLIO.QUAD][0],
           tag + "functions with constant factors in their products: same values as written and with them gathered" )
    check( 0 < res[canon.AMPLIO.QUAD][1] < res[canon.AMPLIO.ASIS][1],
           tag + "3*x*y*z + x*(5*y)*w and 2*x*y*exp(z) - 7*y*x*exp(z): %d operations as written, %d with the constant "
           "factors gathered -- one product x*y" % ( res[canon.AMPLIO.ASIS][1], res[canon.AMPLIO.QUAD][1] ) )
    RG, ok, msg, left = read_gams( GMS_NOOBJ )
    check( ok is True and RG.var_objective[1] == [] and len( RG.var_constraint[1] ) == 2
           and RG.var_constraint[0] == [EQ]*2,
           tag + "model without objective: none read, and its two equations" + ( "" if ok else ": " + msg.strip() ) )
    RG, ok, msg, left = read_gams( GMS_MCP )
    check( ok is False and "complementarity" in msg and left == [],
           tag + "model with complementarity conditions refused, with a message" )

    # A failed GAMS call: the message gives the return code with its meaning, the errors of the GAMS log -- the only
    # record of a licensing error, after which GAMS writes no listing -- and the log and listing to check
    RG, ok, msg, left = read_gams( GMS_ERROR )
    check( ok is False and "code 2 (a compilation error)" in msg and "Unknown symbol" in msg
           and "gams.log and " in msg and left == [],
           tag + "model that GAMS does not compile refused, with the errors of the GAMS log" )
  canon.GAMSIO.options.ROUTE = default
  if not api_usable and not readers["MP"]:
    print( "GAMS: no route by which a .gms file can be read here" )
else:
  print( "GAMS: no reader in this build, or no gams executable found -- .gms file not read" )

# Form of the expressions of a .nl file in the DAG (AMPLIO.options.FORM), on a file written by hand: x, y, z in [0,1],
#   c1: 3*x*y - x*(2*y) >= 0     c2: x*(y + z) - x*y >= 0     c3: (x - y)*(x - y) >= 0
#   c4: (3*x)*exp(y) >= 0        c5: x*(5*exp(y)) >= 0
# The functions take the same values in every form; the ranges that interval arithmetic gives them over the box,
# and the number of operations, tell the forms apart
NLFORM = """g3 0 1 0	# problem forms
 3 5 1 0 0	# vars, constraints, objectives, ranges, eqns
 5 0	# nonlinear constraints, objectives
 0 0	# network constraints: nonlinear, linear
 3 0 0	# nonlinear vars in constraints, objectives, both
 0 0 0 1	# linear network variables; functions; arith, flags
 0 0 0 0 0	# discrete variables: binary, integer, nonlinear (b,c,o)
 11 0	# nonzeros in Jacobian, gradients
 2 1	# max name lengths: constraints, variables
 0 0 0 0 0	# common exprs: b,c,o,c1,o1
b
0 0 1
0 0 1
0 0 1
r
2 0
2 0
2 0
2 0
2 0
C0
o0
o2
o2
n3
v0
v1
o16
o2
v0
o2
n2
v1
C1
o1
o2
v0
o0
v1
v2
o2
v0
v1
C2
o2
o1
v0
v1
o1
v0
v1
C3
o2
o2
n3
v0
o44
v1
C4
o2
v0
o2
n5
o44
v1
O0 0
n0
k2
5
10
J0 2
0 0
1 0
J1 3
0 0
1 0
2 0
J2 2
0 0
1 0
J3 2
0 0
1 0
J4 2
0 0
1 0
"""
with tempfile.TemporaryDirectory() as tmp:
  stub = os.path.join( tmp, "forms" )
  open( stub + ".nl", "w" ).write( NLFORM )
  open( stub + ".col", "w" ).write( "x\ny\nz\n" )
  FORM = canon.AMPLIO.FORM
  check( canon.AMPLIO.options.FORM == FORM.QUAD and [ int( f ) for f in ( FORM.ASIS, FORM.QUAD, FORM.QUADSQ ) ] == [ 0, 1, 2 ],
         "AMPLIO.options.FORM is QUAD by default; the forms are ASIS, QUAD, QUADSQ" )
  pt = [ 0.3, 0.6, 0.2 ]
  ref = [ pt[0]*pt[1], pt[0]*pt[2], (pt[0]-pt[1])**2, 3.*pt[0]*math.exp( pt[1] ), 5.*pt[0]*math.exp( pt[1] ) ]
  res = {}
  for form in ( FORM.ASIS, FORM.QUAD, FORM.QUADSQ ):
    canon.AMPLIO.options.FORM = form
    R = READER()
    ok = R.read( stub + ".nl" )
    DAG, X = R.dag(), R.var_decision
    G = R.var_constraint[1]
    val = DAG.eval( G, X, pt )
    rng = DAG.eval( G, X, [ pymc.Interval( 0., 1. ) ]*3 )
    res[form] = ( ok and len( G ) == 5 and all( near( a, b ) for a, b in zip( val, ref ) ),
                  [ ( round( i.l, 9 ), round( i.u, 9 ) ) for i in rng[:3] ], len( DAG.subgraph( G[3:] ).l_op ) )
  canon.AMPLIO.options.FORM = FORM.QUAD
  check( all( r[0] for r in res.values() ), "the five functions take their values at a point in the three forms" )
  check( res[FORM.ASIS][1][0] == ( -2., 3. ) and res[FORM.QUAD][1][0] == ( 0., 1. ) and res[FORM.QUADSQ][1][0] == ( 0., 1. ),
         "3*x*y - x*(2*y): two products as written, range %s; the one product x*y from its monomials, range %s"
         % ( res[FORM.ASIS][1][0], res[FORM.QUAD][1][0] ) )
  check( res[FORM.ASIS][1][1] == ( -1., 2. ) and res[FORM.QUAD][1][1] == ( 0., 1. ) and res[FORM.QUADSQ][1][1] == ( 0., 1. ),
         "x*(y + z) - x*y: range %s as written; the product is expanded and x*y cancels, range %s"
         % ( res[FORM.ASIS][1][1], res[FORM.QUAD][1][1] ) )
  check( res[FORM.ASIS][1][2] == ( 0., 1. ) and res[FORM.QUAD][1][2] == ( -2., 2. ) and res[FORM.QUADSQ][1][2] == ( 0., 1. ),
         "(x - y)*(x - y): expanded with QUAD, range %s; kept as a square with QUADSQ, range %s"
         % ( res[FORM.QUAD][1][2], res[FORM.QUADSQ][1][2] ) )
  check( res[FORM.QUAD][2] < res[FORM.ASIS][2] and res[FORM.QUADSQ][2] == res[FORM.QUAD][2],
         "(3*x)*exp(y) and x*(5*exp(y)), not quadratic: %d operations as written, %d with the constant factors gathered -- one product x*exp(y)"
         % ( res[FORM.ASIS][2], res[FORM.QUAD][2] ) )

# Options of the AMPL reader
check( canon.AMPLIO.options.PRESOLVE is False, "AMPLIO.options.PRESOLVE is off by default" )

print( "PASSED" if not nfail else "FAILED: " + str( nfail ) )
sys.exit( nfail )
