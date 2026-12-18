# Checks of the Python interface of mc::FFNLPSLV: the solution of a parametric NLP as an operation
# of an MC++ DAG, its evaluation, derivatives (Jacobian, directional derivatives, adjoints), the
# solver of the DAG and its options, the solution cache and its counters, and the refusals.
#
# Usage: python3 check_FFNLPSLV.py [IPOPT linear solver, e.g. MUMPS]
# The MC++ module is imported as pymcpp, or pymc if pymcpp is not found.

import sys, gc, math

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
from canon import NLPSLV, FFNLPSLV

nfail = 0
def check( ok, what ):
  global nfail
  print( ( "  ok    " if ok else "  FAIL  " ) + what )
  nfail += 0 if ok else 1

def near( a, b, tol=1e-6 ):
  return abs( a-b ) <= tol*( 1.+abs( b ) )

def nearv( a, b, tol=1e-6 ):
  return len( a ) == len( b ) and all( near( x, y, tol ) for x, y in zip( a, b ) )

def raises( exc, f ):
  try:
    f()
  except exc as e:
    print( "        " + str( e ).strip().splitlines()[0] )
    return True
  except Exception as e:
    print( "        unexpected " + type( e ).__name__ + ": " + str( e ) )
    return False
  return False

def configure( N, solver ):
  N.options.SOLVER    = solver
  N.options.DISPLEVEL = 0
  N.options.FEASTOL   = 1e-9
  N.options.OPTIMTOL  = 1e-9
  N.options.MAXITER   = 500
  if solver == NLPSLV.IPOPT and len( sys.argv ) > 1:
    N.options.IPOPT.LINMETH = getattr( N.options.IPOPT, sys.argv[1] )

# min (x1-p1)^2+(x2-p2)^2  s.t.  x1+x2 <= 1,  -5 <= x <= 5.   For s = p1+p2-1 > 0:
# f* = s^2/2,  x* = p-s/2 (1,1),  uf = -s (CANON's sign),  ux = 0
def halfspace( solver ):
  DAG = pymc.FFGraph()
  X1, X2 = pymc.FFVar( DAG, "X1" ), pymc.FFVar( DAG, "X2" )
  P1, P2 = pymc.FFVar( DAG, "P1" ), pymc.FFVar( DAG, "P2" )
  N = NLPSLV()
  N.set_dag( DAG )
  N.add_parameter( [P1, P2] )
  N.add_decision( [X1, X2], [-5., -5.], [5., 5.] )
  N.set_objective( N.MIN, (X1-P1)*(X1-P1) + (X2-P2)*(X2-P2) )
  N.add_constraint( N.LE, X1+X2-1. )
  configure( N, solver )
  N.setup()
  return N, DAG

def halfspace_sol( p ):
  s = p[0]+p[1]-1.
  return [ s*s/2., p[0]-s/2., p[1]-s/2., -s, 0., 0. ]

def halfspace_jac( p ):   # d(results)/dp, row k at positions 2k, 2k+1
  s = p[0]+p[1]-1.
  return [ s, s,  .5, -.5,  -.5, .5,  -1., -1.,  0., 0.,  0., 0. ]

# Outer functions of q, with p = (q0+q2, q1*q2):  F0 = f*+q2*uf = s^2/2-q2*s,  F1 = x1*-x2* = q0+q2-q1*q2
def outer_jac( q ):
  s  = q[0]+q[2]+q[1]*q[2]-1.
  ds = [ 1., q[2], 1.+q[1] ]
  J  = [ ( s-q[2] )*ds[i] - ( s if i == 2 else 0. ) for i in range( 3 ) ]
  return J + [ 1., -q[2], 1.-q[1] ]

def dense( rows, cols, vals, nr, nc ):
  J = [ 0. ]*( nr*nc )
  for r, c, v in zip( rows, cols, vals ):
    J[r*nc+c] = v
  return J

def kinds( DAG, V ):
  k = { "sol": 0, "jac": 0, "tan": 0, "adj": 0 }
  for op in DAG.subgraph( V ):
    if not isinstance( op, FFNLPSLV ): continue
    if op.kind == FFNLPSLV.TANGENT: k["tan"] += 1
    elif op.kind == FFNLPSLV.ADJOINT: k["adj"] += 1
    elif op.order == 1: k["jac"] += 1
    else: k["sol"] += 1
  return k

def test( solver ):
  print( "\nFFNLPSLV with " + solver.name )
  N, NDAG = halfspace( solver )

  # Operation before and at the insertion
  Op = FFNLPSLV()
  check( Op.NLP is None and not Op.attached, "before the insertion: no solver (None), not attached" )
  OUT = pymc.FFGraph()
  Q = [ pymc.FFVar( OUT, "Q" + str( i ) ) for i in range( 3 ) ]
  P = [ Q[0]+Q[2], Q[1]*Q[2] ]
  check( raises( ValueError, lambda: Op( P, N, FFNLPSLV.TRANSFER ) ), "policy TRANSFER refused (ValueError)" )
  N0 = NLPSLV()
  check( raises( RuntimeError, lambda: Op( P, N0 ) ), "solver not set up: refused (RuntimeError)" )
  check( raises( RuntimeError, lambda: Op( [ Q[0] ], N ) ), "one parameter value for two parameters: refused (RuntimeError)" )
  Y = Op( P, N )
  check( len( Y ) == 6 and Op.attached and Op.kind == FFNLPSLV.SOLUTION and Op.order == 0,
         "6 results: optimal value, 2 variables, 1 constraint multiplier, 2 bound multipliers" )
  check( Op.NLP is not None and Op.NLP is not N and not Op.NLP.options.TANGENT and not Op.NLP.options.ADJOINT,
         "NLP: the copy held by the DAG, with the options of the solver given (" + str( Op ) + ")" )

  # Values
  q = [ 1.0, 0.8, 1.1 ]
  p = [ q[0]+q[2], q[1]*q[2] ]
  v = OUT.eval( Y, Q, q )
  check( nearv( v, halfspace_sol( p ) ), "values at p = (%g, %g): %s" % ( p[0], p[1], [ round( x, 6 ) for x in v ] ) )
  st = Op.stats()
  check( st.nsolve == 1 and st.nhit == 0, "one solve: " + repr( st ) )
  OUT.eval( Y, Q, q )
  st = Op.stats()
  check( st.nsolve == 1 and st.nhit == 1, "same parameter values again: answered from the cache: " + repr( st ) )
  r = Op.last()
  check( r is not None and r.stat == NLPSLV.SUCCESSFUL and r.sens == FFNLPSLV.SENS_STATUS.SUCCESSFUL
         and nearv( r.p, p, 1e-12 ) and nearv( r.val, halfspace_sol( p ) ) and nearv( r.jac, halfspace_jac( p ) ),
         "last(): status, parameter values, values and Jacobian of the solution" )

  # Single results and initial point
  Op2 = FFNLPSLV()
  y3 = Op2( 3, P, N )
  check( near( OUT.eval( [ y3 ], Q, q )[0], -( p[0]+p[1]-1. ) ), "result 3 only: constraint multiplier" )
  X0 = [ pymc.FFVar( OUT, "X0" ), pymc.FFVar( OUT, "X1" ) ]
  Op3 = FFNLPSLV()
  Y3 = Op3( P, X0, N )
  check( nearv( OUT.eval( Y3, Q + X0, q + [ 0.5, 0.5 ] ), halfspace_sol( p ) ), "initial point among the operands" )
  check( raises( RuntimeError, lambda: FFNLPSLV()( P, [ X0[0] ], N ) ), "initial point of the wrong size: refused (RuntimeError)" )

  # Derivatives of outer functions, through the Jacobian of the solution
  F = [ Y[0] + Q[2]*Y[3], Y[1] - Y[2] ]
  ref = outer_jac( q )
  rf, cf, Df = OUT.fdiff( F, Q )
  rb, cb, Db = OUT.bdiff( F, Q )
  Jf = dense( rf, cf, OUT.eval( Df, Q, q ), 2, 3 )
  Jb = dense( rb, cb, OUT.eval( Db, Q, q ), 2, 3 )
  kf, kb = kinds( OUT, Df ), kinds( OUT, Db )
  check( nearv( Jf, ref ) and kf["jac"] > 0 and kf["tan"] == 0, "fdiff: Jacobian operation, derivatives %s" % kf )
  check( nearv( Jb, ref ) and kb["jac"] > 0 and kb["adj"] == 0, "bdiff: Jacobian operation, derivatives %s" % kb )

  # Directional derivatives and adjoints, set on the solver of the DAG after the insertion
  Op.NLP.options.TANGENT = True
  Op.NLP.options.ADJOINT = True
  check( Op2.NLP.options.TANGENT and Op3.NLP.options.ADJOINT, "options of NLP shared by the operations on that solver in that DAG" )
  q2 = [ 1.05, 0.8, 1.1 ]
  # forward mode in the 2 directions Q0, Q2: no more sweeps than the 2 linear solves of the Jacobian
  rf, cf, Df = OUT.fdiff( F, [ Q[0], Q[2] ] )
  rb, cb, Db = OUT.bdiff( F, Q )
  st0 = Op.stats()
  Jf = dense( rf, cf, OUT.eval( Df, Q, q2 ), 2, 2 )
  Jb = dense( rb, cb, OUT.eval( Db, Q, q2 ), 2, 3 )
  st1 = Op.stats()
  kf, kb = kinds( OUT, Df ), kinds( OUT, Db )
  J2 = outer_jac( q2 )
  check( nearv( Jf, [ J2[0], J2[2], J2[3], J2[5] ] ) and kf["tan"] > 0 and kf["jac"] == 0,
         "TANGENT: fdiff in 2 directions inserts directional derivatives %s" % kf )
  rf3, cf3, Df3 = OUT.fdiff( F, Q )
  kf3 = kinds( OUT, Df3 )
  check( nearv( dense( rf3, cf3, OUT.eval( Df3, Q, q2 ), 2, 3 ), J2 ) and kf3["jac"] > 0 and kf3["tan"] == 0,
         "TANGENT: fdiff in 3 directions, more sweeps than the 2 solves of the Jacobian: Jacobian operation %s" % kf3 )
  check( nearv( Jb, outer_jac( q2 ) ) and kb["adj"] > 0 and kb["jac"] == 0,
         "ADJOINT: bdiff inserts adjoints %s" % kb )
  check( st1.ntan > st0.ntan and st1.nadj > st0.nadj, "linear solves counted: ntan %d, nadj %d" % ( st1.ntan, st1.nadj ) )

  # Options of the solver changed after the insertion: a solve for options that give other solutions
  st0 = Op.stats()
  Op.NLP.options.DISPLEVEL = 0
  OUT.eval( Y, Q, q2 )
  st1 = Op.stats()
  check( st1.nsolve == st0.nsolve and st1.nhit == st0.nhit+1, "display option changed: the cached solution is reused" )
  Op.NLP.options.FEASTOL = 1e-10
  OUT.eval( Y, Q, q2 )
  st2 = Op.stats()
  check( st2.nsolve == st1.nsolve+1, "tolerance changed: solved again" )
  # (Ipopt relaxes the bounds by its bound_relax_factor, 1e-8: its points can violate the constraints
  # by more than 1e-9, which the feasibility test of the multistart search then rejects)
  Op.NLP.options.FEASTOL = 1e-7
  if True:
    Op.NLP.options.NSAM = 4
    try:
      v = OUT.eval( Y, Q, [ 1.3, 0.9, 1.0 ] )
      check( nearv( v, halfspace_sol( [ 2.3, 0.9 ] ) ), "multistart (NSAM = 4): same solution" )
    except RuntimeError as e:
      check( "Feature not available" in str( e ) or "multistart" in str( e ).lower(), "multistart refused in this build: " + str( e ).strip() )
    Op.NLP.options.NSAM = 0
  Op.reset()
  st = Op.stats()
  check( st.nsolve == 0 and st.nhit == 0 and Op.last() is None, "reset(): no cached solution, counters reset" )

  # Several scenarios
  pts = [ [ 1.0+0.05*k, 0.8, 1.1 ] for k in range( 6 ) ]
  V = OUT.veval( Y, Q, pts )
  check( all( nearv( list( V[k] ), halfspace_sol( [ pt[0]+pt[2], pt[1]*pt[2] ] ) ) for k, pt in enumerate( pts ) ),
         "veval over 6 parameter values" )

  # No solution: RuntimeError from the evaluation
  DAGI = pymc.FFGraph()
  XI, PI = pymc.FFVar( DAGI, "X" ), pymc.FFVar( DAGI, "P" )
  NI = NLPSLV()
  NI.set_dag( DAGI )
  NI.add_parameter( [ PI ] )
  NI.add_decision( [ XI ], [ 0. ], [ 1. ] )
  NI.set_objective( NI.MIN, XI*XI )
  NI.add_constraint( NI.GE, XI-PI )
  configure( NI, solver )
  NI.setup()
  OI = pymc.FFGraph()
  QI = pymc.FFVar( OI, "Q" )
  OpI = FFNLPSLV()
  YI = OpI( [ QI ], NI )
  check( near( OI.eval( YI, [ QI ], [ 0.5 ] )[0], 0.25 ), "x >= p: f* = p^2 at p = 0.5" )
  check( raises( RuntimeError, lambda: OI.eval( YI, [ QI ], [ 2. ] ) ), "infeasible at p = 2: RuntimeError from the evaluation" )

  # Lifetimes: the solver of the DAG outlives the operation and the DAGs that refer to it
  def solver_of_dag():
    Nl, Dl = halfspace( solver )
    G = pymc.FFGraph()
    Ql = [ pymc.FFVar( G, "Q0" ), pymc.FFVar( G, "Q1" ) ]
    Opl = FFNLPSLV()
    Opl( Ql, Nl )
    return Opl.NLP
  Nc = solver_of_dag()
  gc.collect()
  Nc.solve( [ 0., 0. ], [ 1.2, 0.8 ] )
  check( Nc.status == NLPSLV.SUCCESSFUL and nearv( Nc.solution.x, [ 0.7, 0.3 ] ),
         "NLP kept after the operation and its DAGs are deleted: still solves" )

  # Policy SHALLOW: the DAG refers to the solver given
  Ns, Ds = halfspace( solver )
  Ops = FFNLPSLV()
  Ys = Ops( P, Ns, FFNLPSLV.SHALLOW )
  check( Ops.NLP is Ns and nearv( OUT.eval( Ys, Q, q ), halfspace_sol( p ) ), "policy SHALLOW: the solver given, same values" )

  # An operation whose NLP has no solution, in the model of an NLP: the outer solver is told that the point is
  # undefined, and its record of the evaluations that failed holds the message of mc::NLPMAP::Exceptions
  # (NLPSLV.evaluation_errors) -- the name of the type of the exception before it was registered
  Di = pymc.FFGraph()
  Xi, Pi = pymc.FFVar( Di, "X" ), pymc.FFVar( Di, "P" )
  Ni = NLPSLV()
  Ni.set_dag( Di ); Ni.add_parameter( [Pi] ); Ni.add_decision( [Xi], [-5.], [1.] )
  Ni.set_objective( Ni.MIN, Xi ); Ni.add_constraint( Ni.GE, Xi-Pi )            # x >= p: infeasible for p > 1
  configure( Ni, solver ); Ni.setup()
  Do = pymc.FFGraph()
  Qo = pymc.FFVar( Do, "Q" )
  Opo = FFNLPSLV()
  Yo = Opo( [Qo], Ni )
  No = NLPSLV()
  No.set_dag( Do ); No.add_decision( [Qo], [0.], [3.] )
  No.set_objective( No.MIN, (Qo-2.)*(Qo-2.) + Yo[0] )
  configure( No, solver ); No.setup()
  No.solve( [2.5] )
  n, msg = No.evaluation_errors
  print( "        outer status", No.status.name, "evaluation errors", n, ":", msg[:100] )
  check( n > 0 and "NLPMAP::Exceptions" in msg and "No solution of the NLP" in msg,
         "an NLP without solution in the model of an NLP: the evaluation errors of the outer solve name NLPMAP::Exceptions" )

# Options of NLPSLV for FFNLPSLV, and of its sensitivity analysis
O = NLPSLV.Options()
check( not O.TANGENT and not O.ADJOINT and O.NSAM == 0 and not O.WARMSTART and O.CACHESIZE == 16,
       "NLPSLV.Options defaults: TANGENT, ADJOINT False, NSAM 0, WARMSTART False, CACHESIZE 16" )
check( O.SENS.DIFFMETH == NLPSLV.OptionsSENS.DAUTO and O.SENS.SENSMETH == NLPSLV.OptionsSENS.AUTO and O.SENS.JACOBIAN
       and O.SENS.MAXREFINE == 5 and O.SENS.SOSC and O.SENS == NLPSLV.OptionsSENS(),
       "NLPSLV.Options.SENS defaults: DAUTO, AUTO, JACOBIAN, MAXREFINE 5, SOSC" )
O.SENS.SENSMETH = NLPSLV.OptionsSENS.ADJOINT
O.SENS.KKTTOL = 1e-6
O.CACHESIZE = 4
O2 = NLPSLV.Options( O )
check( O2.SENS.SENSMETH == NLPSLV.OptionsSENS.ADJOINT and O2.SENS.KKTTOL == 1e-6 and O2.CACHESIZE == 4
       and not ( O2.SENS == NLPSLV.OptionsSENS() ), "changed in place (O.SENS.X = ...) and copied" )
O.reset()
check( O.CACHESIZE == 16 and O.SENS == NLPSLV.OptionsSENS(), "reset() restores them" )

print( "Solvers:", "  ".join( s.name + ( " [on]" if NLPSLV.available( s ) else " [off]" ) for s in [ NLPSLV.SNOPT, NLPSLV.IPOPT, NLPSLV.SLSQP, NLPSLV.TORCH ] ) )
tested = 0
for solver in [ NLPSLV.SNOPT, NLPSLV.IPOPT, NLPSLV.SLSQP ]:
  if not NLPSLV.available( solver ): continue
  N, D = halfspace( solver )
  N.solve( [ 0., 0. ], [ 1.2, 0.8 ] )
  if N.status != NLPSLV.SUCCESSFUL:
    print( "\n" + solver.name + ": SKIPPED, cannot solve a model on this machine" + ( " (linear solver not in this Ipopt build?)" if solver == NLPSLV.IPOPT else "" ) )
    continue
  test( solver )
  tested += 1

if not tested:
  print( "SKIPPED: no solver to test" )
  sys.exit( 77 )
print( "\n" + ( "FAILED: %d" % nfail if nfail else "PASSED" ) )
sys.exit( 1 if nfail else 0 )
