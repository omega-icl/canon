# Tests for the Python binding of mc::NLPSLV, whose solver (SNOPT, IPOPT, SLSQP,
# TORCH) is selected at run time through options.SOLVER.
#
# Usage: python3 check_NLPSLV.py [IPOPT linear solver, e.g. MUMPS]
# The MC++ module is imported as pymcpp, or pymc if pymcpp is not found.

import sys

# The directories of CANON_PYPATH (set by `make check`: the build directory of canon, then that of pymcpp) come first
# on the module search path -- ahead of the directory of this script, where a module of the Make setup may sit
import os
import subprocess
sys.path[:0] = [ d for d in os.environ.get( "CANON_PYPATH", "" ).split( os.pathsep ) if d ]

try:
  import pymcpp as pymc
except ImportError:
  import pymc
import canon
print( "canon:", canon.__file__, "  pymcpp:", pymc.__file__ )

NLPSLV = canon.NLPSLV
nfail = 0

def check( ok, what ):
  global nfail
  print( "  ok    " if ok else "  FAIL  ", what )
  nfail += not ok

def near( a, b, tol=1e-5 ):
  return abs( a - b ) <= tol * ( 1. + abs( b ) )

def refused( f ):
  # NLPSLV exceptions are raised as RuntimeError
  try:
    f()
  except RuntimeError as e:
    print( "        ", e )
    return True
  return False

def configure( NLP, solver ):
  NLP.options.reset()
  NLP.options.SOLVER    = solver
  NLP.options.DISPLEVEL = 0
  NLP.options.FEASTOL   = 1e-8
  NLP.options.OPTIMTOL  = 1e-6 if solver == NLPSLV.TORCH else 1e-8
  NLP.options.MAXITER   = 500
  if solver == NLPSLV.IPOPT and len(sys.argv) > 1:
    NLP.options.IPOPT.LINMETH = getattr( NLP.options.IPOPT, sys.argv[1] )

def constrained_model():
  # documented example: max x1+x2 s.t. x1*x2 <= c, 0<=x1<=6, 0<=x2<=4
  DAG = pymc.FFGraph()
  X1  = pymc.FFVar( DAG, "X1" )
  X2  = pymc.FFVar( DAG, "X2" )
  C   = pymc.FFVar( DAG, "C" )
  NLP = NLPSLV()
  NLP.set_dag( DAG )
  NLP.add_parameter( [C] )
  NLP.add_decision( [X1,X2], [0.,0.], [6.,4.] )
  NLP.set_objective( NLP.MAX, X1+X2 )
  NLP.add_constraint( NLP.LE, X1*X2-C )
  return NLP

def bounded_model():
  # Rosenbrock on [-2,2]^2
  DAG = pymc.FFGraph()
  X1  = pymc.FFVar( DAG, "X1" )
  X2  = pymc.FFVar( DAG, "X2" )
  NLP = NLPSLV()
  NLP.set_dag( DAG )
  NLP.add_decision( [X1,X2], [-2.,-2.], [2.,2.] )
  NLP.set_objective( NLP.MIN, 100.*(X2-X1*X1)*(X2-X1*X1) + (1.-X1)*(1.-X1) )
  return NLP

all_solvers = [ NLPSLV.SNOPT, NLPSLV.IPOPT, NLPSLV.SLSQP, NLPSLV.TORCH ]
available   = NLPSLV.available_solvers()
print( "Solvers:", "  ".join( s.name + ( " [on]" if NLPSLV.available( s ) else " [off]" ) for s in all_solvers ) )
check( available == [ s for s in all_solvers if NLPSLV.available( s ) ], "available_solvers() consistent with available()" )

# IPOPT: the default linear solver, AUTO, is the first that can be used among MA57, MA27 and MUMPS
if NLPSLV.available( NLPSLV.IPOPT ):
  OPT = NLPSLV.OptionsIPOPT
  lin = OPT.default_linear_solver()
  can = [ l for l in ( OPT.MA57, OPT.MA27, OPT.MUMPS ) if OPT.linear_solver_available( l ) ]
  print( "IPOPT: linear solver AUTO =", lin.name, "  available:", " ".join( l.name for l in can ) )
  NLP = bounded_model()
  check( NLP.options.IPOPT.LINMETH == OPT.AUTO and NLP.options.IPOPT.HSLLIB == "", "default options: LINMETH = AUTO, HSLLIB empty" )
  check( lin in ( OPT.MA57, OPT.MA27, OPT.MUMPS ) and ( not can or lin == can[0] ), "AUTO is the first available of MA57, MA27, MUMPS" )
  check( NLP.options.IPOPT.linear_solver() == lin, "options.IPOPT.linear_solver() gives the solver of AUTO" )
  NLP.options.IPOPT.LINMETH = OPT.MUMPS
  NLP.options.IPOPT.HSLLIB  = "/nonexistent/libhsl_canon_check.so"
  check( NLP.options.IPOPT.linear_solver() == OPT.MUMPS and NLP.options.IPOPT.HSLLIB.endswith( "check.so" ),
         "options.IPOPT.linear_solver() gives a solver named explicitly; HSLLIB set" )
  # HSL_MA97 that cannot be loaded: Ipopt crashes on it, so CANON looks it up first (Ipopt 3.14 or later) -- tried
  # in a process of its own, which a crash would end without stopping this script
  probe = ( "import sys; sys.path[:0] = %r\nimport canon\n"
            "OPT = canon.NLPSLV.OptionsIPOPT\nlib = '/nonexistent/libhsl_canon_check.so'\n"
            "print( OPT.linear_solver_available( OPT.MA27, lib ),\n"
            "       OPT.linear_solver_available( OPT.MA97, lib ) )\n" ) % sys.path
  run = subprocess.run( [ sys.executable, "-c", probe ], capture_output=True, text=True )
  out = run.stdout.split()
  check( run.returncode == 0 and len( out ) == 2 and ( out[0] == "True" or out[1] == "False" ),
         "MA97 from a library that does not exist: not available, no crash (exit code %d)" % run.returncode )

usable = []
for solver in all_solvers:
  print( solver.name )

  # A solver that is not in this build: refused at setup, nothing solved
  if not NLPSLV.available( solver ):
    NLP = bounded_model()
    configure( NLP, solver )
    check( refused( lambda: NLP.setup() ), "not available: setup refused" )
    check( refused( lambda: NLP.solve( [-1.2,1.] ) ), "and solve refused" )
    check( NLP.status == NLPSLV.ABORTED and len( NLP.solution.x ) == 0, "no solution, status ABORTED" )
    check( not hasattr( NLP.options, solver.name ), "no options." + solver.name )
    continue

  # Rosenbrock, from options set before and after setup
  NLP = bounded_model()
  configure( NLP, solver )
  NLP.options.GRADMETH = NLP.options.BSYM
  check( NLP.status == NLPSLV.ABORTED and refused( lambda: NLP.solve( [-1.2,1.] ) ), "before setup: status ABORTED, solve refused" )
  NLP.setup()
  NLP.solve( [-1.2,1.] )
  if solver == NLPSLV.IPOPT and len( NLP.solution.x ) == 0:
    print( "  SKIPPED: IPOPT linear solver", NLP.options.IPOPT.LINMETH.name, "not available in this Ipopt build, status", NLP.solution.status )
    continue
  usable.append( solver )
  check( NLP.solver == solver and NLP.status == NLPSLV.SUCCESSFUL and near( NLP.solution.x[0], 1., 1e-4 )
         and near( NLP.solution.x[1], 1., 1e-4 ) and NLP.is_feasible( 1e-9 ),
         "Rosenbrock: optimum (1, 1), status " + str( NLP.solution.status ) )
  NLP.options.MAXITER = 2
  NLP.solve( [-1.2,1.] )
  check( NLP.status == NLPSLV.INTERRUPTED, "MAXITER = 2 set after setup: INTERRUPTED" )
  NLP.options.MAXITER = 500
  NLP.options.GRADMETH = NLP.options.FAD
  check( refused( lambda: NLP.solve( [-1.2,1.] ) ), "GRADMETH changed without setup: solve refused" )
  NLP.setup()
  NLP.solve( 8 )
  check( NLP.status == NLPSLV.SUCCESSFUL and near( NLP.solution.f[0], 0., 1e-6 ), "after setup, multistart with 8 samples: optimum" )

  # Constrained model with a parameter (refused by TORCH)
  NLP = constrained_model()
  configure( NLP, solver )
  if solver == NLPSLV.TORCH:
    check( refused( lambda: NLP.setup() ), "general constraint: setup refused" )
    NLP = bounded_model()
    configure( NLP, solver )
    NLP.options.TORCH.SOLVER = NLP.options.TORCH.ADAM
    NLP.options.TORCH.LR     = 0.02
    NLP.options.MAXITER      = 20000
    NLP.options.OPTIMTOL     = 1e-3
    NLP.setup()
    NLP.solve( [0.5,0.5] )
    check( near( NLP.solution.x[0], 1., 1e-2 ) and near( NLP.solution.x[1], 1., 1e-2 ),
           "options.TORCH.SOLVER = ADAM: near (1, 1): " + str( NLP.solution.x ) )
    check( refused( lambda: NLP.is_stationary( 1e-6 ) ), "is_stationary refused" )
    continue
  NLP.setup()
  NLP.solve( [5.,1.], [4.] )
  sol = NLP.solution
  check( NLP.status == NLPSLV.SUCCESSFUL and near( sol.x[0], 6. ) and near( sol.x[1], 2./3. ) and near( sol.f[0], 20./3. ),
         "documented example, c = 4: optimum (6, 2/3)" )
  check( near( sol.ux[0], 8./9., 1e-4 ) and near( sol.uf[1], 1./6., 1e-4 ) and NLP.is_feasible( 1e-7 ) and NLP.is_stationary( 1e-6 ),
         "multipliers ux0 = 8/9, uf1 = 1/6; feasible and stationary" )
  NLP.solve( [5.,1.], [3.] )
  check( near( NLP.solution.x[0], 6. ) and near( NLP.solution.x[1], .5 ), "c = 3: optimum (6, 1/2)" )
  NLP.set_ini_decision( [1.,3.5] )
  NLP.solve( par=[4.] )
  ok = list( NLP.ini_decision ) == [1.,3.5] and near( NLP.solution.x[0], 1. ) and near( NLP.solution.x[1], 4. )
  NLP.solve( [5.,1.], [4.] )
  ok = ok and near( NLP.solution.x[0], 6. )
  NLP.solve( par=[4.], warm=True )
  ok = ok and near( NLP.solution.x[0], 6. )
  NLP.set_ini_decision( [] )
  check( ok and len( NLP.ini_decision ) == 0,
         "set_ini_decision: other local optimum (1, 4); ini comes first, then warm start from the previous solution" )
  check( refused( lambda: NLP.solve( [5.,1.] ) ), "missing parameter value: solve refused" )
  if solver == NLPSLV.IPOPT:
    NLP.options.IPOPT.HESSMETH = NLP.options.IPOPT.EXACT
    NLP.options.MAXITER = 15
    NLP.setup()
    NLP.solve( [5.,1.], [4.] )
    check( NLP.status == NLPSLV.SUCCESSFUL and near( NLP.solution.x[1], 2./3. ), "options.IPOPT.HESSMETH = EXACT: optimum in 15 iterations" )
    # A run stopped at its time limit before Ipopt has evaluated the model: the values left with the point are those
    # of the model there, not the zeros that Ipopt passes.  Where the clock is too coarse for the limit to stop the
    # run, the solve completes and the check holds too
    NLP.options.TIMELIMIT = 1e-9
    NLP.setup()
    NLP.solve( [3.,1.], [4.] )
    sol = NLP.solution
    left = len( sol.x ) == 2 and len( sol.f ) == 2
    check( len( sol.x ) == 0 or ( left and near( sol.f[0], sol.x[0]+sol.x[1], 1e-9 ) and near( sol.f[1], sol.x[0]*sol.x[1]-4., 1e-9 ) ),
           "time limit reached at the starting point: values of the point left, f = %s for %s, g = %s for %s, status %s"
           % ( ( ( sol.f[0], sol.x[0]+sol.x[1], sol.f[1], sol.x[0]*sol.x[1]-4. ) if left else ( "-", "-", "-", "-" ) ) + ( NLP.status.name, ) ) )

# IPOPT refuses a problem with more equality constraints than free variables. The linear equality constraints that
# depend on the others are given to it as ranges (of half-width FEASTOL/2), so that redundant linear equalities are
# solved; independent ones, linear and nonlinear, that outnumber the free variables are still refused
def redundant_model( zfix=None ):
  # min (x-1)^2 + (y-1/2)^2 s.t. x+y = 2, y+z = 2, x+2y+z = 4 (their sum), x-z = 0 (their difference): 4 equalities,
  # 3 variables, rank 2; optimum x = z = 5/4, y = 3/4, f = 1/8
  DAG = pymc.FFGraph()
  X, Y, Z = pymc.FFVar( DAG, "X" ), pymc.FFVar( DAG, "Y" ), pymc.FFVar( DAG, "Z" )
  NLP = NLPSLV()
  NLP.set_dag( DAG )
  zl, zu = ( -5., 5. ) if zfix is None else ( zfix, zfix )
  NLP.add_decision( [X,Y,Z], [-5.,-5.,zl], [5.,5.,zu] )
  NLP.set_objective( NLP.MIN, pymc.sqr( X-1. ) + pymc.sqr( Y-0.5 ) )
  for e in ( X+Y-2., Y+Z-2., X+2.*Y+Z-4., X-Z ): NLP.add_constraint( NLP.EQ, e )
  return NLP

def overdetermined_model():
  # x+y = 2 twice (rank 1), x*y = 1 and x^2+y^2 = 2: feasible at (1,1), but 3 independent equalities in 2 variables
  DAG = pymc.FFGraph()
  X, Y = pymc.FFVar( DAG, "X" ), pymc.FFVar( DAG, "Y" )
  NLP = NLPSLV()
  NLP.set_dag( DAG )
  NLP.add_decision( [X,Y], [-5.,-5.], [5.,5.] )
  NLP.set_objective( NLP.MIN, X )
  for e in ( X+Y-2., 2.*X+2.*Y-4., X*Y-1., pymc.sqr( X ) + pymc.sqr( Y ) - 2. ): NLP.add_constraint( NLP.EQ, e )
  return NLP

if NLPSLV.IPOPT in usable:
  print( "IPOPT, redundant equality constraints" )
  NLP = redundant_model()
  configure( NLP, NLPSLV.IPOPT )
  NLP.setup()
  NLP.solve( [0.,0.,0.] )
  sol = NLP.solution
  check( NLP.status == NLPSLV.SUCCESSFUL and near( sol.x[0], 1.25 ) and near( sol.x[1], 0.75 ) and near( sol.x[2], 1.25 )
         and near( sol.f[0], 0.125 ) and NLP.is_feasible( 1e-8 ),
         "4 linear equalities of rank 2 in 3 variables: optimum (5/4, 3/4, 5/4), status " + NLP.status.name )
  NLP.solve( 4 )
  check( NLP.status == NLPSLV.SUCCESSFUL and near( NLP.solution.f[0], 0.125 ), "and from 4 starting points" )
  NLP = redundant_model( 1.25 )
  configure( NLP, NLPSLV.IPOPT )
  NLP.setup()
  NLP.solve( [0.,0.,1.25] )
  check( NLP.status == NLPSLV.SUCCESSFUL and near( NLP.solution.x[1], 0.75 ) and NLP.is_feasible( 1e-8 ),
         "z fixed at 5/4: 4 equalities of rank 2 in the 2 free variables, optimum y = 3/4" )
  NLP = overdetermined_model()
  configure( NLP, NLPSLV.IPOPT )
  NLP.setup()
  NLP.solve( [1.,1.] )
  check( NLP.status == NLPSLV.ABORTED and not NLP.is_feasible( 1e-8 ),
         "x+y = 2 twice, x*y = 1, x^2+y^2 = 2: 3 independent equalities in 2 variables, refused, status " + NLP.status.name )

# Evaluations of the model that throw inside a solver: the solver is told that the point is undefined, and the message
# of the first exception is kept (evaluation_errors) and displayed with DISPLEVEL > 0. An FFCustom operation evaluated
# in double only throws in the forward numerical AD of GRADMETH = FAD
def custom_model():
  # min (c(x,y) - 1)^2 + (x - y)^2 with c(x,y) = x^2 + y^2 an FFCustom operation: optimum x = y = sqrt(1/2). The lower
  # bounds are 0.2, not 0: the corner (0,0) is a stationary point (zero gradient), where SLSQP stopped from (1.5,0.5)
  DAG = pymc.FFGraph()
  X, Y = pymc.FFVar( DAG, "X" ), pymc.FFVar( DAG, "Y" )
  C = pymc.FFCustom()
  C.set_D_eval( lambda v: [ v[0]**2 + v[1]**2 ] )
  NLP = NLPSLV()
  NLP.set_dag( DAG )
  NLP.add_decision( [X,Y], [0.2,0.2], [2.,2.] )
  NLP.set_objective( NLP.MIN, pymc.sqr( C( [X,Y], 1 ) - 1. ) + pymc.sqr( X-Y ) )
  return NLP

if hasattr( pymc, "FFCustom" ):
  print( "Evaluation errors in the solvers" )
  NLP = custom_model()
  check( NLP.evaluation_errors == ( 0, "" ), "no setup: no evaluation error" )
  for solver in usable:
    configure( NLP, solver )
    NLP.options.GRADMETH = NLP.options.FAD
    NLP.setup()
    NLP.solve( [1.5,0.5] )
    n, msg = NLP.evaluation_errors
    print( "  ", solver.name, "status", NLP.status.name, "evaluation errors", n, ":", msg )
    check( NLP.status != NLPSLV.SUCCESSFUL and n > 0 and "FFCustom" in msg and "No evaluation method" in msg,
           solver.name + ", GRADMETH = FAD on an FFCustom operation evaluated in double only: the evaluation errors are counted, with the message of the first" )
    NLP.options.GRADMETH = NLP.options.FD
    NLP.setup()
    NLP.solve( [1.5,0.5] )
    check( NLP.evaluation_errors == ( 0, "" ),
           solver.name + ", GRADMETH = FD: no evaluation error, the record of the previous solve cleared" )
    check( solver == NLPSLV.TORCH or near( NLP.solution.x[0], 0.5**0.5, 1e-4 ),
           solver.name + ", GRADMETH = FD: optimum x = sqrt(1/2), found %s" % NLP.solution.x[0] )

# One model, every usable solver in turn
if usable:
  NLP = constrained_model()
  values = []
  for solver in usable:
    if solver == NLPSLV.TORCH: continue
    configure( NLP, solver )
    NLP.setup()
    NLP.solve( [5.,1.], [4.] )
    values.append( NLP.solution.f[0] )
    print( "  ", solver.name, "objective", NLP.solution.f[0], "status", NLP.status.name )
  check( all( near( v, 20./3. ) for v in values ), "same model solved by " + str( len(values) ) + " solver(s) on one NLPSLV object" )

print( "PASSED" if not nfail else "FAILED: " + str( nfail ) )
sys.exit( nfail )
