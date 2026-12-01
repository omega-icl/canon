# Tests for the Python binding of mc::SElimEnv (SElim), the elimination of variables of a DAG
# through equality constraints that can be inverted. The same cases as
# test/POLYSYMB/check_SELIM.cpp:
#  - single constraints: the expression built for the eliminated variable satisfies the
#    constraint it was inverted from, at random points
#  - a constraint that cannot be inverted for a variable is left alone
#  - systems: the eliminated variables, computed in the order of elimination from the
#    independent ones, satisfy the constraints they were eliminated through
#  - weights, imposed eliminations and options; the options belong to the object
#  - a MIP solver that is not in this build is refused; expressions outlive the environment
#
# Usage: python3 check_SELIM.py [GUROBI|CPLEX|HIGHS]   (default: first MIP solver in this build)
# The MC++ module is imported as pymcpp, or pymc if pymcpp is not found.
# Exits with the number of failed checks, or 77 if no MIP solver is available.

import gc, random, sys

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
from pymcpp import cos, exp, log, sin, sqr, sqrt

SElim  = canon.SElim
MIPSLV = canon.MIPSLV
nfail = 0

def check( ok, what ):
  global nfail
  print( "  ok    " if ok else "  FAIL  ", what )
  nfail += not ok

def refused( f, exc=RuntimeError, disp=False ):
  try:
    f()
  except exc as e:
    if disp: print( "        ", e )
    return True
  return False

slv = None
for a in sys.argv[1:]:
  if a in ( "GUROBI", "CPLEX", "HIGHS" ): slv = getattr( MIPSLV, a )
if slv is None:
  avail = MIPSLV.available_solvers()
  slv = avail[0] if avail else None
if slv is None or not MIPSLV.available( slv ):
  print( "no MIP solver available" )
  sys.exit( 77 )
print( "MIP solver:", slv.name )

def environment( DAG ):
  SE = SElim( DAG )
  SE.options.MIPSLV.SOLVER = slv
  SE.options.MIPSLV.DISPLEVEL = 0
  return SE

def variables( n ):
  DAG = pymc.FFGraph()
  return DAG, [ pymc.FFVar( DAG, "x" + str(i) ) for i in range(n) ]

def index( X, var ):
  return [ str( x ) for x in X ].index( str( var ) )

def residual( DAG, SE, X ):
  # Largest residual of the constraints that variables were eliminated through, at random points
  # of the independent variables in [1,2]: the eliminated variables are computed from their
  # expressions in the order of elimination
  random.seed( 3 )
  worst = 0.
  for t in range( 20 ):
    x = [ random.uniform( 1., 2. ) for v in X ]
    for var, ctr, expr in SE.VarElim: x[index( X, var )] = DAG.eval( [expr], X, x )[0]
    for var, ctr, expr in SE.VarElim: worst = max( worst, abs( DAG.eval( [ctr], X, x )[0] ) )
  return worst

def single( name, n, f, invertible=True ):
  # One constraint f(X) = 0 in n variables, with a positive weight on X[0] and the other variables
  # kept by negative weights: X[0] is eliminated if invertible, and no variable otherwise
  DAG, X = variables( n )
  SE = environment( DAG )
  wei = { x: -1. for x in X }; wei[X[0]] = 1.
  try:
    SE.process( [ f( X ) ], wei )
    elim = SE.VarElim
    if not invertible:
      check( len( elim ) == 0, name + ": no elimination" )
      return
    ok = len( elim ) == 1 and index( X, elim[0][0] ) == 0
    res = residual( DAG, SE, X ) if ok else 1.
    check( ok and res < 1e-9, "%s: x0 eliminated, residual %.1e" % ( name, res ) )
  except RuntimeError as e:
    check( False, name + ": exception " + str( e ) )

print( "\n=== SINGLE CONSTRAINTS" )
single( "3 x0 x2^2 / x1 - 2 x0 x1 - x0 - 1", 3, lambda X: ( 3.*X[0]*sqr(X[2]) )/X[1] - 2.*X[0]*X[1] - X[0] - 1. )
single( "x0 + (1+x0)/x1 - 3", 2, lambda X: X[0] + (1.+X[0])/X[1] - 3. )
single( "x0 + (x2+x0)/x1 - 3", 3, lambda X: X[0] + (X[2]+X[0])/X[1] - 3. )
single( "x0 + 2 (1+x0)/x1 - 3", 2, lambda X: X[0] + 2.*((1.+X[0])/X[1]) - 3. )
single( "x0 + 2 x0/x1 - 3", 2, lambda X: X[0] + 2.*(X[0]/X[1]) - 3. )
single( "x0 + x2 ((1+x0)/x1) - 3", 3, lambda X: X[0] + X[2]*((1.+X[0])/X[1]) - 3. )
single( "x0 - (1+x0)/x1 - 3", 2, lambda X: X[0] - (1.+X[0])/X[1] - 3. )
single( "(1+x0)/x1 + (2-x0)/x2 - 3", 3, lambda X: (1.+X[0])/X[1] + (2.-X[0])/X[2] - 3. )
single( "(1+x0)/x1 - 3", 2, lambda X: (1.+X[0])/X[1] - 3. )
single( "x1 x0 + x2 - 3", 3, lambda X: X[1]*X[0] + X[2] - 3. )
single( "x0 + 2 x2 ((1+x0)/(x1+cos(x1))) - 3 - sin(x2)", 3, lambda X: X[0] + 2.*X[2]*((1.+X[0])/(X[1]+cos(X[1]))) - 3. - sin(X[2]) )
single( "x0 x2 - (x2 - x0 x1)/(x1+cos(x1)) - sin(x2)", 3, lambda X: X[0]*X[2] - (X[2]-X[0]*X[1])/(X[1]+cos(X[1])) - sin(X[2]) )
single( "(1+x0)/(x1+cos(x1)) - 3 (2-x0)/(x2+cos(x2)) - 1", 3, lambda X: (1.+X[0])/(X[1]+cos(X[1])) - 3.*((2.-X[0])/(X[2]+cos(X[2]))) - 1. )
single( "exp(x0) x1 - 2", 2, lambda X: exp(X[0])*X[1] - 2. )
single( "sqrt(x0 + x1) - x2", 3, lambda X: sqrt(X[0]+X[1]) - X[2] )
single( "1/(x0 + x1) - x2", 3, lambda X: 1./(X[0]+X[1]) - X[2] )
single( "log(2 x0 + 1) - x1 - cos(x1)", 2, lambda X: log(2.*X[0]+1.) - X[1] - cos(X[1]) )
single( "x0 (x0/(x1+cos(x1))) - 3", 2, lambda X: X[0]*(X[0]/(X[1]+cos(X[1]))) - 3., False )
single( "x0 + cos(x0) - x1", 2, lambda X: X[0] + cos(X[0]) - X[1], False )

print( "\n=== SYSTEMS" )
DAG, X = variables( 4 )
F = [ X[1] - X[0] - 1., X[2]*X[1] - 2., X[3] - exp( X[2] ) - X[0] ]
SE = environment( DAG )
SE.process( F )
res = residual( DAG, SE, X )
check( len( SE.VarElim ) == 3 and len( SE.VarIndep ) == 1 and res < 1e-9,
       "triangular system of 3 equations in 4 variables: %d eliminated, %d independent, residual %.1e" % ( len( SE.VarElim ), len( SE.VarIndep ), res ) )
check( "->" in str( SE ) and all( isinstance( e, pymc.FFVar ) for t in SE.VarElim for e in t ), "eliminations displayed, and given as expressions" )
SE.reset()
check( len( SE.VarElim ) == 0, "reset" )
SE.process( { 0, 2 }, F )
res = residual( DAG, SE, X )
check( len( SE.VarElim ) == 2 and res < 1e-9, "2 of the 3 equations, given by their positions: %d eliminated, residual %.1e" % ( len( SE.VarElim ), res ) )
check( refused( lambda: SE.process( { 7 }, F ), IndexError ), "position out of range refused" )
SE.reset(); SE.process( F, add2dag=False )
check( len( SE.VarElim ) == 3 and all( t[2] is None for t in SE.VarElim ), "without add2dag: eliminations selected, no expressions" )

DAG, X = variables( 6 )
F = [ X[3]*( X[0] + 0.145*X[1] + 0.9895*X[2] ) - X[0], X[4]*( 0.2937*X[0] + X[1] + 0.6463*X[2] ) - X[1],
      X[5]*( 0.6191*X[0] + 0.2398*X[1] + X[2] ) - X[2], X[0] + X[1] + X[2] - 1. ]
SE = environment( DAG )
SE.process( F )
res = residual( DAG, SE, X )
check( len( SE.VarElim ) == 4 and len( SE.VarIndep ) == 2 and res < 1e-9,
       "4 equations in 6 variables: %d eliminated, %d independent, residual %.1e" % ( len( SE.VarElim ), len( SE.VarIndep ), res ) )

print( "\n=== WEIGHTS AND OPTIONS" )
DAG, X = variables( 3 )
F = [ X[1]*X[0] + X[2] - 3. ]
def eliminated( SE ):
  return index( X, SE.VarElim[0][0] ) if SE.VarElim else -1
SE = environment( DAG ); SE.process( F, { X[0]: -1., X[1]: -1., X[2]: 1. } )
check( eliminated( SE ) == 2 and residual( DAG, SE, X ) < 1e-9, "x1 x0 + x2 = 3, x0 and x1 kept by negative weights: x2 eliminated" )
SE = environment( DAG ); SE.process( F, { x: -1. for x in X } )
check( eliminated( SE ) == -1, "all variables kept by negative weights: no elimination" )
SE = environment( DAG ); SE.options.ELIMMLIN = False; SE.process( F, { X[0]: 10., X[1]: 10., X[2]: 1. } )
check( eliminated( SE ) == 2, "ELIMMLIN off: x0 and x1 in a product not eliminated, x2 eliminated" )
SE2 = environment( DAG ); SE2.process( F, { X[0]: 10., X[1]: 10., X[2]: 1. } )
check( eliminated( SE2 ) in ( 0, 1 ) and SE2.options.ELIMMLIN and not SE.options.ELIMMLIN, "ELIMMLIN on (default): x0 or x1 eliminated; options belong to the object" )
SE = environment( DAG ); SE.process( F, ctrVar={ X[2]: F[0] } )
check( eliminated( SE ) == 2, "elimination of x2 through the constraint imposed" )
# Constraint weights: x0 = 2 - x1 (linear) or x0 x2 = 1 (bilinear) to eliminate x0, x1 or x2 kept; with a
# small penalty on the bilinear one, x0 goes through the linear one, and the other way round
H = [ X[0] + X[1] - 2., X[0]*X[2] - 1. ]
def through( SE ):
  return [ str( c ) for v, c, e in SE.VarElim if index( X, v ) == 0 ]
keep = { X[1]: -1., X[2]: -1. }
SE = environment( DAG ); SE.process( H, keep, weiCtr={ H[1]: -0.1 } )
SE2 = environment( DAG ); SE2.process( H, keep, weiCtr={ H[0]: -0.1 } )
check( len( SE.VarElim ) == 1 and through( SE ) == [ str( H[0] ) ] and len( SE2.VarElim ) == 1 and through( SE2 ) == [ str( H[1] ) ]
       and residual( DAG, SE, X ) < 1e-9,
       "x0 + x1 = 2 and x0 x2 = 1, x1 and x2 kept: x0 eliminated through the constraint without penalty (weiCtr)" )
SE = environment( DAG ); SE.process( { 1 }, H, keep, weiCtr={ H[1]: -0.1 } )
check( len( SE.VarElim ) == 1 and through( SE ) == [ str( H[1] ) ], "weiCtr with constraint positions: the penalty does not prevent an elimination" )
G = [ exp( X[0] )*X[1] - 2. - cos( X[1] ) ]
SE = environment( DAG ); SE.options.ELIMNLIN = set(); SE.process( G )
check( eliminated( SE ) == -1 and SE.options.ELIMNLIN == set(), "ELIMNLIN empty: exp(x0) x1 = 2 + cos(x1) not inverted" )
SE = environment( DAG ); SE.options.ELIMNLIN = { pymc.FFInv.Options.EXP }; SE.process( G )
check( eliminated( SE ) == 0 and residual( DAG, SE, X ) < 1e-9 and SE.options.ELIMNLIN == { pymc.FFInv.Options.EXP },
       "ELIMNLIN = {EXP}: x0 eliminated through exp" )
O = SElim.Options( SE.options ); O.MULTMAX = 2; O.ELIMLIN = False; O.DISPFULL = True; O.SLIFT.LIFTDIV = False
SE2 = environment( DAG ); SE2.options = O
check( SE2.options.MULTMAX == 2 and not SE2.options.ELIMLIN and SE2.options.DISPFULL and not SE2.options.SLIFT.LIFTDIV
       and SE2.options.ELIMNLIN == { pymc.FFInv.Options.EXP } and SE.options.MULTMAX == 0, "options copied and assigned as a whole" )
SE2.options.MIPSLV = MIPSLV.Options(); SE2.options.MIPSLV.TIMELIMIT = 12.
check( SE2.options.MIPSLV.TIMELIMIT == 12., "MIP solver options set in place, and assigned from MIPSLV.Options" )

print( "\n=== MIP SOLVER AND LIFETIMES" )
DAG, X = variables( 2 )
F = [ X[0] + X[1] - 1. ]
missing = [ s for s in ( MIPSLV.GUROBI, MIPSLV.CPLEX, MIPSLV.HIGHS ) if not MIPSLV.available( s ) ]
if missing:
  SE = environment( DAG ); SE.options.MIPSLV.SOLVER = missing[0]
  check( refused( lambda: SE.process( F ), disp=True ) and len( SE.VarElim ) == 0, missing[0].name + " not in this build: refused, no elimination" )
SE = SElim(); SE.set( DAG ); SE.options.MIPSLV.SOLVER = slv; SE.options.MIPSLV.DISPLEVEL = 0
SE.process( F ); SE.release_mip()
var, ctr, expr = SE.VarElim[0]
x = [ 0.25, 0.25 ]
val = DAG.eval( [expr], X, x )[0]
del SE, DAG; gc.collect()
check( str( var ) in ( "x0", "x1" ) and abs( val - 0.75 ) < 1e-12 and len( str( expr ) ) > 0 and expr.dag() is not None,
       "expression still valid after the environment and the DAG are deleted in Python" )

print( "\n=== MINLPREF" )
check( type( canon.MINLPREF().options.SELIM ) is SElim.Options, "the options SELIM of MINLPREF are SElim.Options" )

print( "\n%d check(s) failed" % nfail if nfail else "\nall checks passed" )
sys.exit( nfail )
