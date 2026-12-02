# Tests for the Python binding of mc::MINLPSLV, whose local NLP solver (SNOPT, IPOPT,
# SLSQP) and MIP solver (GUROBI, CPLEX, HIGHS) are selected at run time through
# options.NLPSLV.SOLVER and options.MIPSLV.SOLVER.
#
# Usage: python3 check_MINLPSLV.py [IPOPT linear solver, e.g. MUMPS]
# A solver that cannot run on this machine (IPOPT linear solver missing, no licence for a
# MIP solver) is skipped with a message.
# The MC++ module is imported as pymcpp, or pymc if pymcpp is not found.
# Exits with the number of failed checks, or 77 if nothing could be tested.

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

MINLPSLV = canon.MINLPSLV
NLPSLV   = canon.NLPSLV
MIPSLV   = canon.MIPSLV
nfail = 0

def check( ok, what ):
  global nfail
  print( "  ok    " if ok else "  FAIL  ", what )
  nfail += not ok

def near( a, b, tol=1e-5 ):
  return abs( a - b ) <= tol * ( 1. + abs( b ) )

def refused( f, disp=False ):
  # MINLPSLV, NLPSLV and MIPSLV exceptions are raised as RuntimeError
  try:
    f()
  except RuntimeError as e:
    if disp: print( "        ", e )
    return True
  return False

def configure( M, nlp, mip ):
  M.options.reset()
  M.options.DISPLEVEL     = 0
  M.options.CVATOL        = M.options.CVRTOL = 1e-6
  M.options.MSLOC         = 4
  M.options.NLPSLV.SOLVER = nlp
  M.options.MIPSLV.SOLVER = mip
  if len(sys.argv) > 1 and NLPSLV.available( NLPSLV.IPOPT ):
    M.options.NLPSLV.IPOPT.LINMETH = getattr( M.options.NLPSLV.IPOPT, sys.argv[1] )

def model_doc( param=False ):
  # Documented example, with the constant 8 as parameter c if param is set:
  #   min -6x-y  s.t.  0.3(x-c)^2+0.04(y-6)^4+0.1exp(2x)/y^4 <= 56,  1/x+1/y-sqrt(x)sqrt(y)+4 <= 0,
  #   2x-5y+1 <= 0,  1 <= x,y <= 20,  y integer.   Optimum -56.981166 at (7.663529, 11) for c = 8
  DAG = pymc.FFGraph()
  X = pymc.FFVar( DAG, "X" )
  Y = pymc.FFVar( DAG, "Y" )
  C = pymc.FFVar( DAG, "C" )
  M = MINLPSLV()
  M.set_dag( DAG )
  M.add_decision( [X,Y], [1.,1.], [20.,20.], [0,1] )
  if param: M.add_parameter( [C] )
  M.set_objective( M.MIN, -6*X-Y )
  M.add_constraint( M.LE, 0.3*pymc.pow(X-(C if param else 8.),2)+0.04*pymc.pow(Y-6,4)+0.1*pymc.exp(2*X)/pymc.pow(Y,4)-56 )
  M.add_constraint( M.LE, 1/X+1/Y-pymc.sqrt(X)*pymc.sqrt(Y)+4 )
  M.add_constraint( M.LE, 2*X-5*Y+1 )
  return M

def optimum_doc( M ):
  sol = M.solution
  return M.status == MINLPSLV.SUCCESSFUL and len( sol.x ) == 2 and near( sol.f[0], -56.981166 ) \
         and near( sol.x[0], 7.663529 ) and near( sol.x[1], 11. )

def value( M ):
  return str( M.solution.f[0] ) if len( M.solution.f ) else "none"

def model_milp():
  # max 5x+4y s.t. 6x+4y <= 24, x+2y <= 6, x,y integer in [0,10]. Optimum 20 at (4, 0)
  DAG = pymc.FFGraph()
  X = pymc.FFVar( DAG, "X" )
  Y = pymc.FFVar( DAG, "Y" )
  M = MINLPSLV()
  M.set_dag( DAG )
  M.add_decision( [X,Y], 0., 10., 1 )
  M.set_objective( M.MAX, 5*X+4*Y )
  M.add_constraint( M.LE, 6*X+4*Y-24 )
  M.add_constraint( M.LE, X+2*Y-6 )
  return M

def model_tree():
  # Convex MINLP with four integer variables, for a branch-and-bound tree of some size:
  #   min sum_i (y_i-a_i)^2 + (z-0.5)^2  s.t.  y_1+y_2+y_3+y_4 <= 7,  y_i integer in [0,5],  z in [0,2],
  # with a = (0.3, 1.7, 2.4, 3.6).  Optimum 0.70 at y = (0, 2, 2, 3), z = 0.5
  a = [ 0.3, 1.7, 2.4, 3.6 ]
  DAG = pymc.FFGraph()
  Y = [ pymc.FFVar( DAG, "Y" + str(i) ) for i in range(4) ]
  Z = pymc.FFVar( DAG, "Z" )
  M = MINLPSLV()
  M.set_dag( DAG )
  M.add_decision( Y, 0., 5., 1 )
  M.add_decision( [Z], 0., 2., 0 )
  obj = pymc.sqr( Z-0.5 )
  for y, ai in zip( Y, a ): obj = obj + pymc.sqr( y-ai )
  M.set_objective( M.MIN, obj )
  M.add_constraint( M.LE, Y[0]+Y[1]+Y[2]+Y[3]-7 )
  return M

def optimum_tree( M ):
  sol = M.solution
  return M.status == MINLPSLV.SUCCESSFUL and len( sol.x ) == 5 and near( sol.f[0], 0.70, 1e-4 ) \
         and all( near( x, v, 1e-3 ) for x, v in zip( sol.x, [0.,2.,2.,3.,0.5] ) )

def model_nlp():
  # min (x-2)^2+(y-1)^2 s.t. x+y <= 2, x,y in [0,3]. Optimum 0.5 at (1.5, 0.5)
  DAG = pymc.FFGraph()
  X = pymc.FFVar( DAG, "X" )
  Y = pymc.FFVar( DAG, "Y" )
  M = MINLPSLV()
  M.set_dag( DAG )
  M.add_decision( [X,Y], 0., 3., 0 )
  M.set_objective( M.MIN, pymc.sqr(X-2)+pymc.sqr(Y-1) )
  M.add_constraint( M.LE, X+Y-2 )
  return M

nlp_all = [ NLPSLV.SNOPT, NLPSLV.IPOPT, NLPSLV.SLSQP, NLPSLV.TORCH ]
mip_all = [ MIPSLV.GUROBI, MIPSLV.CPLEX, MIPSLV.HIGHS ]
print( "NLP solvers:", "  ".join( s.name + ( " [on]" if NLPSLV.available( s ) else " [off]" ) for s in nlp_all ) )
print( "MIP solvers:", "  ".join( s.name + ( " [on]" if MIPSLV.available( s ) else " [off]" ) for s in mip_all ) )
mip_default = MIPSLV.Options().SOLVER
nlp_default = NLPSLV.Options().SOLVER

# NLP solvers that handle general constraints and run on this machine
nlps = []
for nlp in nlp_all[:3]:
  if not NLPSLV.available( nlp ): continue
  M = model_nlp()
  configure( M, nlp, mip_default )
  try:
    M.setup()
    M.solve()
    usable = ( M.status == MINLPSLV.SUCCESSFUL )
  except RuntimeError as e:
    print( "        ", e )
    usable = False
  if usable: nlps.append( nlp )
  else: print( nlp.name + ": SKIPPED, cannot solve a model on this machine" + ( " (linear solver not in this Ipopt build?)" if nlp == NLPSLV.IPOPT else "" ) )

# MIP solvers that can start a model on this machine
mips = []
for mip in MIPSLV.available_solvers():
  P = MIPSLV()
  P.options.SOLVER = mip
  try:
    P.reset()
    mips.append( mip )
  except RuntimeError as e:
    print( mip.name + ": SKIPPED, cannot start a model\n        ", e )

nlp_off = [ s for s in nlp_all if not NLPSLV.available( s ) ]
mip_off = [ s for s in mip_all if not MIPSLV.available( s ) ]

# Every pair of solvers, on one object
if nlps and mips:
  print( "Documented MINLP with every pair of solvers on one object" )
  M = model_doc()
  for nlp in nlps:
    for mip in mips:
      configure( M, nlp, mip )
      M.options.LINMETH = M.options.CVX
      M.setup()
      M.solve()
      check( optimum_doc( M ) and M.is_feasible( 1e-5 ), nlp.name + " with " + mip.name + ", outer approximation: " + value( M ) + " (-56.981166 at 7.663529, 11)" )
  nlp, mip = nlps[0], mips[0]
  MP = model_doc( True )
  configure( MP, nlp, mip )
  MP.options.LINMETH = MP.options.CVX
  MP.setup()
  MP.solve( par=[8.] )
  check( optimum_doc( MP ), "with the parameter c = 8: " + value( MP ) )
  check( refused( lambda: MP.solve(), True ), "missing parameter value: refused" )

# NLP solver alone: branch-and-bound and a continuous model, whatever the MIP solver selected
for nlp in nlps:
  mip = mip_off[0] if mip_off else mip_default
  print( nlp.name + ", MIP solver " + mip.name + ( "" if MIPSLV.available( mip ) else " (not available)" ) )
  M = model_doc()
  configure( M, nlp, mip )
  M.options.SEARCHALG = int( M.options.BB )
  M.options.MAXITER   = 0
  M.setup()
  M.solve()
  check( optimum_doc( M ), "documented MINLP, branch-and-bound: " + value( M ) )
  # Worker threads, each with its own copy of the solver. Ipopt older than 3.14 cannot run MUMPS
  # in several threads, so that IPOPT is run on one thread only if MUMPS is its linear solver
  for nthreads in ( 1, 2, 4 ):
    if nthreads > 1 and nlp == NLPSLV.IPOPT and sys.argv[1:2] == ["MUMPS"]:
      print( "         branch-and-bound with", nthreads, "threads not run with IPOPT and MUMPS" )
      continue
    M = model_tree()
    configure( M, nlp, mip )
    M.options.SEARCHALG  = int( M.options.BB )
    M.options.MAXITER    = 0
    M.options.SBBTHREADS = nthreads
    M.setup()
    M.solve()
    check( optimum_tree( M ), "convex MINLP with 4 integers, branch-and-bound with " + str( nthreads ) + " thread(s): " + value( M ) + " (0.70 at 0, 2, 2, 3, 0.5)" )
  M = model_nlp()
  configure( M, nlp, mip )
  M.setup()
  M.solve()
  check( M.status == MINLPSLV.SUCCESSFUL and near( M.solution.f[0], 0.5, 1e-4 ) and near( M.solution.x[0], 1.5, 1e-3 ), "continuous model: " + value( M ) + " (0.5 at 1.5, 0.5)" )

# MIP solver alone: a mixed-integer linear model, whatever the NLP solver selected
for mip in mips:
  nlp = nlp_off[0] if nlp_off else nlp_default
  print( mip.name + ", NLP solver " + nlp.name + ( "" if NLPSLV.available( nlp ) else " (not available)" ) )
  M = model_milp()
  configure( M, nlp, mip )
  M.setup()
  M.solve()
  check( M.status == MINLPSLV.SUCCESSFUL and near( M.solution.f[0], 20. ) and near( M.solution.x[0], 4. ) and near( M.solution.x[1], 0. ),
         "mixed-integer linear model: " + value( M ) + " (20 at 4, 0)" )

# Solvers that are not in this build
for nlp in nlp_off:
  print( "NLP solver " + nlp.name + ": not available in this build" )
  M = model_doc()
  configure( M, nlp, mips[0] if mips else mip_default )
  check( refused( lambda: M.setup(), True ) and refused( lambda: M.solve() ) and len( M.solution.x ) == 0, "setup refused, then solve refused, no solution" )
  check( not hasattr( M.options.NLPSLV, nlp.name ), "no options.NLPSLV." + nlp.name )
  if nlps and mips:
    M.options.NLPSLV.SOLVER = nlps[0]
    M.options.LINMETH = M.options.CVX
    M.setup()
    M.solve()
    check( optimum_doc( M ), "then solved with " + nlps[0].name + " on the same object: " + value( M ) )
for mip in mip_off:
  if not nlps: break
  print( "MIP solver " + mip.name + ": not available" )
  M = model_doc()
  configure( M, nlps[0], mip )
  M.options.LINMETH = M.options.CVX
  M.setup()
  check( refused( lambda: M.solve(), True ) and len( M.solution.x ) == 0, "outer approximation refused at solve, no solution" )
  # The options of a solver exist when it is compiled in, usable or not (GUROBI: its library is loaded at run time)
  compiled = canon.build_info()["mip_solvers"][mip.name]
  check( hasattr( M.options.MIPSLV, mip.name ) == compiled,
         ( "options.MIPSLV." + mip.name + ": compiled in, not usable" ) if compiled else ( "no options.MIPSLV." + mip.name ) )
  if mips:
    M.options.MIPSLV.SOLVER = mips[0]
    M.solve()
    check( optimum_doc( M ), "then solved with " + mips[0].name + " on the same object, without a new setup: " + value( M ) )

if not nlps and not mips and not nfail:
  print( "SKIPPED: no solver to test" )
  sys.exit( 77 )
print( "PASSED" if not nfail else "FAILED: " + str( nfail ) )
sys.exit( nfail )
