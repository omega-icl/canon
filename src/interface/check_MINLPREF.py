# Tests for the Python binding of mc::MINLPREF: reformulation of a factorable MINLP by constraint
# propagation, lifting, flattening, quadratization, reduction constraints and variable
# elimination. For each model and reformulation, the known optimum x* must stay feasible in the
# reformulated model, with the same objective value.
# With parameters in the coefficients of the model, flattening, quadratization and the search for
# reduction constraints treat them like numbers: the reformulated model has the size of the one
# obtained with numbers in place of the parameters, and is checked for several parameter values.
#
# Usage: python3 check_MINLPREF.py [GUROBI|CPLEX|HIGHS]
# The argument selects the MIP solver of the variable elimination and of the search for reduction
# constraints (default: first one in this build).
# The MC++ module is imported as pymcpp, or pymc if pymcpp is not found.
# Exits with the number of failed checks, or 77 if no MIP solver is available.
# The models and helpers below are also used by check_MINLPBND.py.

import gc, math, os, sys, tempfile

# The directories of CANON_PYPATH (set by `make check`: the build directory of canon, then that of pymcpp) come first
# on the module search path -- ahead of the directory of this script, where a module of the Make setup may sit
import os
sys.path[:0] = [ d for d in os.environ.get( "CANON_PYPATH", "" ).split( os.pathsep ) if d ]

try:
  import pymcpp as pymc
except ImportError:
  import pymc
import canon
if __name__ == "__main__": print( "canon:", canon.__file__, "  pymcpp:", pymc.__file__ )

MINLPREF = canon.MINLPREF
MIPSLV   = canon.MIPSLV
INF      = canon.BASEOPT.INF
nfail = 0

def check( ok, what ):
  global nfail
  print( "  ok    " if ok else "  FAIL  ", what )
  nfail += not ok

def failures():
  return nfail

def near( a, b, tol=1e-6 ):
  return abs( a - b ) <= tol * max( 1., abs( b ) )

def refused( f, exc=RuntimeError, disp=False ):
  try:
    f()
  except exc as e:
    if disp: print( "        ", e )
    return True
  return False

def mip_solver( argv ):
  # MIP solver named on the command line, or the first one in this build; None if there is none
  for a in argv[1:]:
    if a in ( "GUROBI", "CPLEX", "HIGHS" ): return getattr( MIPSLV, a )
  for s in ( MIPSLV.GUROBI, MIPSLV.CPLEX, MIPSLV.HIGHS ):
    if MIPSLV.available( s ): return s
  return None

# Models: name -> ( build( M ), f*, x*, whether x* is checked in the relaxations )
# The optima were computed by multistart local search (see check_MINLPBND.cpp)

def build_hs071( M ):
  DAG = pymc.FFGraph()
  P = [ pymc.FFVar( DAG, "P" + str(i) ) for i in range(4) ]
  M.set_dag( DAG )
  M.set_decision( P, 1., 5., 0 )
  M.set_objective( M.MIN, (P[0]*P[3])*(P[0]+P[1]+P[2])+P[2] )
  M.add_constraint( M.GE, (P[0]*P[3])*P[1]*P[2]-25 )
  M.add_constraint( M.EQ, pymc.sqr(P[0])+pymc.sqr(P[1])+pymc.sqr(P[2])+pymc.sqr(P[3])-40 )

def build_ex6_1_4( M ):
  DAG = pymc.FFGraph()
  X = [ pymc.FFVar( DAG, "X" + str(i+1) ) for i in range(7) ]
  M.set_dag( DAG )
  M.add_decision( [X[0]], -INF, INF, 0 )
  M.add_decision( X[1:4], 1e-6, 1., 0 )
  M.add_decision( X[4:7], 0., INF, 0 )
  x1, x2, x3, x4, x5, x6, x7 = X
  M.set_objective( M.MIN, x1 )
  M.add_constraint( M.EQ, -((0.28809+pymc.log(x2))*x2+(-0.29158+pymc.log(x3))*x3+(0.59336+pymc.log(x4))*x4
    +x2*(1.44805026165593*x6+0.989428667054834*x7)+x3*(1.12676386427658*x5+1.00363012835441*x7)
    +x4*(0.0347225450624344*x5+0.82681418300153*x6)) + x1 )
  M.add_constraint( M.EQ, x5*(x2+0.145002897355373*x3+0.989528214945409*x4)-x2 )
  M.add_constraint( M.EQ, x6*(0.293701311601799*x2+x3+0.646291923054068*x4)-x3 )
  M.add_constraint( M.EQ, x7*(0.619143628558899*x2+0.239837817616513*x3+x4)-x4 )
  M.add_constraint( M.EQ, x2+x3+x4-1 )

def build_qlin( M, pobj=4 ):
  DAG = pymc.FFGraph()
  x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" )
  M.set_dag( DAG )
  M.add_decision( [x,y], -1., 2., 0 )
  M.set_objective( M.MIN, pymc.pow(x,pobj) - y )
  M.add_constraint( M.LE, pymc.pow(x,4)*y - 1 )

def build_gsuniq( M ):
  DAG = pymc.FFGraph()
  x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" ); z = pymc.FFVar( DAG, "z" )
  M.set_dag( DAG )
  M.add_decision( [x], 0., 1., 0 ); M.add_decision( [y], -1., 1., 0 ); M.add_decision( [z], 0., 3., 0 )
  M.set_objective( M.MIN, y + z )
  M.add_constraint( M.EQ, pymc.sqr(y) - x )
  M.add_constraint( M.EQ, z - x - 1 )

def build_tunc29( M ):
  DAG = pymc.FFGraph()
  X = [ pymc.FFVar( DAG, "x" + str(i+1) ) for i in range(12) ]
  lb = [1e-5,1e-5,1e-5,1e-5,1e-5,85,90,3,1.2,145,7.14285e-6,5e-4]
  ub = [2000,16000,120,5000,2000,93,95,12,4,162,9.99880014398,1e5]
  M.set_dag( DAG )
  M.set_decision( X, lb, ub )
  x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12 = X
  M.set_objective( M.MIN, 5.04*x1+0.035*x2+10*x3+3.36*x5-0.063*x4*x7 )
  M.add_constraint( M.GE, 35.82-0.222*x10-0.9*x9 )
  M.add_constraint( M.GE, -133+3*x7-0.99*x10 )
  M.add_constraint( M.GE, -(35.82-0.222*x10-0.9*x9)+0.211111*x9 )
  M.add_constraint( M.GE, -(-133+3*x7-0.99*x10)+0.020101*x10 )
  M.add_constraint( M.GE, 1.12*x1+0.13167*x1*x8-0.00667*x1*x8*x8-0.99*x4 )
  M.add_constraint( M.GE, 57.425+1.098*x8-0.038*x8*x8+0.325*x6-0.99*x7 )
  M.add_constraint( M.GE, -(1.12*x1+0.13167*x1*x8-0.00667*x1*x8*x8-0.99*x4)+0.020101*x4 )
  M.add_constraint( M.GE, -(57.425+1.098*x8-0.038*x8*x8+0.325*x6-0.99*x7)+0.020101*x7 )
  M.add_constraint( M.EQ, 1.22*x4-x1-x5 )
  M.add_constraint( M.EQ, 98000*x3*x11-x6 )
  M.add_constraint( M.EQ, (x2+x5)*x12-x8 )
  M.add_constraint( M.EQ, (x4*x9+1000*x3)*x11-1 )
  M.add_constraint( M.EQ, x1*x12-1 )

MODELS = {
  "HS071":   ( build_hs071, 17.014017289, [ 1.0, 4.7429996, 3.8211499, 1.3794083 ], True ),
  "EX6_1_4": ( build_ex6_1_4, -0.29454128777830074,
               [ -0.29454128777830074, 6.693252965161414e-05, 0.9968653261175472, 0.0030677413528012593,
                 0.00045331606680097523, 0.9979954154600669, 0.01266640100260789 ], True ),
  "QLIN":    ( build_qlin, -2., [ 0., 2. ], True ),
  "QLIN2":   ( lambda M: build_qlin( M, 2 ), -2., [ 0., 2. ], True ),
  "GSUNIQ":  ( build_gsuniq, 0.75, [ 0.25, -0.5, 1.25 ], True ),
  "TUNC29":  ( build_tunc29, -1768.8069085614516,
               [ 1698.0917269081533, 15818.233571922248, 54.104063374293226, 3031.222726973889,
                 1999.9999999999916, 90.11561249754351, 95.0, 10.493092504705425, 1.5616365197982658,
                 153.53535353535355, 1.6995896591722055e-05, 0.0005888963382565777 ], False ),
}

def full_point( M, x, par=() ):
  # Values of all the variables of the reformulated model at the point x of the original
  # variables: each lifted variable is evaluated from its expression in the variables before it,
  # and in the parameters, whose values are par
  V, P = M.variables, M.parameters
  X = list( x ) + [ 0. ] * ( len( V ) - len( x ) )
  for i, Fi in sorted( M.lifted_variables.items() ):
    X[i] = M.dag().eval( [Fi], V[:i] + P, X[:i] + list( par ) )[0]
  return X

def reformulation_at( M, x ):
  # Largest violation of the bounds of the functions and variables of the reformulated model at
  # the point x of the original variables, and objective value there. An eliminated variable is
  # not in the functions any more, and its bounds are not checked
  V, F = M.variables, M.functions
  X = full_point( M, x )
  val = M.dag().eval( F, V, X )
  M.update_bounds()
  viol = 0.
  for j, ( v, B ) in enumerate( zip( val, M.function_bounds ) ):
    if j: viol = max( viol, max( 0., B.l - v, v - B.u ) / max( 1., abs( v ) ) )
  elim = M.eliminated_variables
  for i, ( v, B ) in enumerate( zip( X, M.variable_bounds ) ):
    if i not in elim: viol = max( viol, max( 0., B.l - v, v - B.u ) / max( 1., abs( v ) ) )
  return viol, val[0]

def least_violation( M, x, par=() ):
  # Smallest violation of the equality constraints of the reformulated model at the point x of
  # the original variables, over the values of the other variables taken as free (least squares;
  # the functions are taken as affine in these variables), for the parameter values par
  V, F = M.variables, M.functions
  n, k = len( x ), len( V ) - len( x )
  M.update_bounds()
  eq = [ j for j, B in enumerate( M.function_bounds ) if j and B.l == B.u ]
  def res( w ):
    val = M.dag().eval( [ F[j] for j in eq ], V + M.parameters, list( x ) + list( w ) + list( par ) )
    return [ v - M.function_bounds[j].l for v, j in zip( val, eq ) ]
  r0 = res( [ 0. ]*k )
  if not k: return max( abs( r ) for r in r0 )
  A = [ [ a - b for a, b in zip( res( [ float( i == j ) for j in range( k ) ] ), r0 ) ] for i in range( k ) ] # columns
  # normal equations ( A^T A + eps I ) w = - A^T r0, by Gaussian elimination with pivoting
  N = [ [ sum( a*b for a, b in zip( A[i], A[j] ) ) + 1e-12*( i == j ) for j in range( k ) ]
        + [ -sum( a*r for a, r in zip( A[i], r0 ) ) ] for i in range( k ) ]
  for c in range( k ):
    piv = max( range( c, k ), key=lambda i: abs( N[i][c] ) ); N[c], N[piv] = N[piv], N[c]
    for i in range( k ):
      if i != c and N[c][c]:
        f = N[i][c] / N[c][c]; N[i] = [ a - f*b for a, b in zip( N[i], N[c] ) ]
  w = [ N[i][k] / N[i][i] if N[i][i] else 0. for i in range( k ) ]
  return max( abs( r ) for r in res( w ) )

def in_box( M, x, tol=1e-6 ):
  # Whether the point x of the original variables, completed with the lifted variables, is in the
  # current variable bounds
  X = full_point( M, x )
  elim, lift = M.eliminated_variables, M.lifted_variables
  ok = True
  for i, ( v, B ) in enumerate( zip( X, M.variable_bounds ) ):
    if i in elim or ( i >= len( x ) and i not in lift ): continue
    t = tol * max( 1., abs( v ) )
    if v < B.l - t or v > B.u + t:
      print( "        X[%d] = %g outside [%g,%g]" % ( i, v, B.l, B.u ) )
      ok = False
  return ok

def reformulations( slv ):
  # Reformulations: name -> function applied after setup and propagate_bounds
  def opt( M ):
    M.options.DISPLEVEL = 0
    M.options.SELIM.MIPSLV.SOLVER = slv
    M.options.SRED.MIPSLV.SOLVER  = slv
  def lift( M ):
    opt( M ); M.setup(); M.propagate_bounds(); M.lift_polynomial_subexpressions( True )
  def lift_quad( M ):
    lift( M ); M.flatten_linear_functions( True ); M.quadratize_polynomial_functions( True )
  def quad_false( M ):
    opt( M ); M.setup(); M.propagate_bounds(); M.quadratize_polynomial_functions( False )
  def elim( M ):
    opt( M ); M.options.SELIM.ELIMMLIN = True
    M.setup(); M.propagate_bounds(); M.eliminate_invertible_constraints( True )
  def elim_gs( M ):
    opt( M ); M.options.SELIM.ELIMMLIN = True; M.options.ELIMGSBND = True
    M.setup(); M.propagate_bounds(); M.eliminate_invertible_constraints( True )
  def elim_gs_ipow( M ):
    opt( M ); M.options.SELIM.ELIMMLIN = True; M.options.ELIMGSBND = True; M.options.ELIMLINPREF = False
    M.options.SELIM.ELIMNLIN = { pymc.FFInv.Options.IPOW, pymc.FFInv.Options.SQRT }
    M.setup(); M.propagate_bounds(); M.eliminate_invertible_constraints( True )
  def red( M ):
    opt( M ); M.setup(); M.propagate_bounds(); M.append_reduction_constraints( True )
  def red_elim( M ):
    opt( M ); M.options.REDELIM = True
    M.setup(); M.propagate_bounds(); M.append_reduction_constraints( True )
  return { "LIFT": lift, "LIFT+QUAD": lift_quad, "QUAD(false)": quad_false, "ELIM": elim, "ELIM+GS": elim_gs,
           "ELIM+GS+IPOW": elim_gs_ipow, "RED": red, "RED+ELIM": red_elim }

def main():
  slv = mip_solver( sys.argv )
  if slv is None or not MIPSLV.available( slv ):
    print( "no MIP solver available" )
    return 77
  print( "MIP solver:", slv.name )

  print( "\n=== OPTIONS" )
  M = MINLPREF()
  o = M.options
  check( o.CPMAX == 20 and near( o.CPTHRES, 1e-10 ) and not o.NCOCUTS and o.NCOADIFF == o.FSA and o.ELIMLINPREF
         and not o.ELIMGSBND and o.POLY.SQUAD.BASIS == o.POLY.SQUAD.MONOM and o.POLY.SQUAD.ORDER == o.POLY.SQUAD.INC
         and not o.POLY.SQUADOPTIM and o.POLY.DCCUTS == 0 and o.POLY.DCTOL == 1e-12 and o.POLY.DCMAXRATIO == 10. and o.POLY.PSDCUTS == 0
         and o.SRED.ORDER == 1 and o.SRED.LINPRIO == o.SRED.COUNT and o.SRED.SELECT == o.SRED.MATCH and o.SRED.PRUNE
         and o.SRED.ALLMAX == 500000 and o.SRED.FILLMAX == 3. and o.AEBND.BOUNDER == o.AEBND.ALGORITHM.GS
         and not o.SLIFT.LIFTDIV, "default options" )
  o.CPMAX = 7; o.NCOADIFF = o.ASA; o.ELIMVARKEEP = { "x", "y" }; o.POLY.SQUAD.ORDER = o.POLY.SQUAD.DEC
  o.POLY.SQUAD.REDUC = True; o.POLY.PSDCUTS = 2; o.POLY.SQUADOPTIM = True; o.SRED.NODIV = True; o.AEBND.MAXIT = 3; o.AEBND.PRECOND = o.AEBND.PRECONDITIONING.QRMD
  o.SLIFT.LIFTDIV = True; o.SELIM.MULTMAX = 2; o.SRED.LINPRIO = o.SRED.DEGREE
  o.SELIM.ELIMNLIN = { pymc.FFInv.Options.IPOW }
  o = M.options
  check( o.CPMAX == 7 and o.NCOADIFF == o.ASA and o.ELIMVARKEEP == { "x", "y" } and o.POLY.SQUAD.ORDER == o.POLY.SQUAD.DEC
         and o.POLY.SQUAD.REDUC and o.POLY.PSDCUTS == 2 and o.POLY.SQUADOPTIM and o.SRED.NODIV and o.AEBND.MAXIT == 3 and o.AEBND.PRECOND == o.AEBND.PRECONDITIONING.QRMD
         and o.SLIFT.LIFTDIV and o.SELIM.MULTMAX == 2 and o.SELIM.ELIMNLIN == { pymc.FFInv.Options.IPOW }
         and o.SRED.LINPRIO == o.SRED.DEGREE,
         "options set and read back, nested options and sets included" )
  # options of the MIP solvers of the reformulations: set in place, and assigned from MIPSLV.Options
  subopt = { "SELIM": lambda: M.options.SELIM, "POLY.SQUAD": lambda: M.options.POLY.SQUAD, "SRED": lambda: M.options.SRED }
  for name, get in subopt.items():
    sub = get()
    sub.MIPSLV.SOLVER = slv; sub.MIPSLV.TIMELIMIT = 12.5; sub.MIPSLV.SAFEBND = MIPSLV.SAFELP
    sub.MIPSLV.OUTPUTFILE = name + ".lp"
    got = get().MIPSLV
    check( got.SOLVER == slv and got.TIMELIMIT == 12.5 and got.SAFEBND == MIPSLV.SAFELP and got.OUTPUTFILE == name + ".lp",
           name + ".MIPSLV options set in place (" + type( got ).__name__ + ")" )
    new = MIPSLV.Options(); new.SOLVER = slv; new.FEASTOL = 3e-8; new.MIPRELGAP = 0.25
    getattr( new, slv.name ).PRESOLVE = type( getattr( new, slv.name ).PRESOLVE )( 0 )
    sub.MIPSLV = new
    got = get().MIPSLV
    check( got.SOLVER == slv and got.FEASTOL == 3e-8 and got.MIPRELGAP == 0.25 and got.TIMELIMIT == new.TIMELIMIT
           and getattr( got, slv.name ).PRESOLVE == 0,
           name + ".MIPSLV assigned from MIPSLV.Options, solver options included" )
    back = MIPSLV.Options( got )
    check( back.SOLVER == slv and back.FEASTOL == 3e-8 and back.MIPRELGAP == 0.25, name + ".MIPSLV converted to MIPSLV.Options" )
  o2 = MINLPREF.Options( M.options ); M.options.reset()
  check( o2.CPMAX == 7 and M.options.CPMAX == 20 and M.options.ELIMVARKEEP == set(), "options copied, and reset" )
  check( "CPMAX" in str( M.options ) or len( str( M.options ) ) > 0, "options displayed" )

  print( "\n=== REFUSALS" )
  M = MINLPREF()
  check( M.dag() is None, "no DAG before setup" )
  check( refused( lambda: M.propagate_bounds(), disp=True ), "propagate_bounds before setup refused" )
  check( refused( lambda: M.update_bounds() ), "update_bounds before setup refused" )
  MODELS["HS071"][0]( M ); M.options.DISPLEVEL = 0; M.setup()
  I = pymc.Interval
  check( refused( lambda: M.propagate_bounds( [ I(1,2) ] ), ValueError, True ), "box of the wrong size refused" )
  check( refused( lambda: M.update_parameters( [ 1. ] ), ValueError ), "parameter values of the wrong size refused" )
  check( M.propagate_bounds( [ I(1,5), I(1,5), I(1,5), I(1,5) ] ) and len( M.variable_bounds ) == 4, "box of the right size accepted" )
  check( not M.propagate_bounds( [ I(1,1.1), I(1,1.1), I(1,1.1), I(1,1.1) ] ), "infeasible box detected" )
  check( M.propagate_bounds( inc=17.1 ) and M.function_bounds[0].u <= 17.1 + 1e-9, "incumbent value bounds the objective" )

  print( "\n=== REFORMULATIONS" )
  refs = reformulations( slv )
  counts = {}
  for name, ( build, fstar, xstar, _ ) in MODELS.items():
    print( "---", name )
    for tag, ref in refs.items():
      M = MINLPREF(); build( M )
      try:
        ref( M )
        viol, f = reformulation_at( M, xstar )
        counts[name,tag] = ( len( M.variables ), len( M.functions ), len( M.lifted_variables ), len( M.eliminated_variables ) )
        print( "        %s: %d variables (%d lifted, %d eliminated), %d functions, violation %.1e, objective %.9g"
               % ( ( tag, ) + counts[name,tag][:1] + counts[name,tag][2:] + ( counts[name,tag][1], viol, f ) ) )
        check( viol < 2e-6 and near( f, fstar ), tag + ": x* feasible in the reformulation, with the objective f*" )
      except RuntimeError as e:
        check( False, tag + ": exception " + str( e ) )
  check( counts["HS071","LIFT+QUAD"][0] > 4 and counts["HS071","LIFT+QUAD"][2] > 0, "HS071: quadratization lifts variables" )
  check( counts["QLIN","QUAD(false)"][0] == 2, "QLIN: quadratization without add2dag leaves the model as it is" )
  check( counts["EX6_1_4","ELIM"][3] > 0 and counts["GSUNIQ","ELIM"][3] == 2, "EX6_1_4, GSUNIQ: variables eliminated" )
  check( counts["EX6_1_4","RED"][1] > 6 and counts["EX6_1_4","RED+ELIM"][2] > 0, "EX6_1_4: reduction constraints appended, and used to lift monomials" )

  # Monomials replaced by variables must be implied by the reduction constraints. In the balance
  # model FT x1 = F1, FT x2 = F2, x1 + x2 = 1, a point that violates FT x1 = F1 must violate the
  # reformulated model whatever the values of the lifted variables, for reduction orders 1 and 2
  for order in ( 1, 2 ):
    M = MINLPREF(); DAG = pymc.FFGraph()
    FT, F1, F2, x1, x2 = X = [ pymc.FFVar( DAG, n ) for n in ( "FT", "F1", "F2", "x1", "x2" ) ]
    M.set_dag( DAG ); M.set_decision( X, 0., 10., 0 ); M.set_objective( M.MIN, F1 + F2 - 2.*FT )
    M.add_constraint( M.EQ, x1*FT - F1 ); M.add_constraint( M.EQ, x2*FT - F2 ); M.add_constraint( M.EQ, x1 + x2 - 1. )
    M.options.DISPLEVEL = 0; M.options.SRED.MIPSLV.SOLVER = slv; M.options.SRED.ORDER = order; M.options.REDELIM = True
    M.setup(); M.propagate_bounds(); M.append_reduction_constraints( True )
    viol = least_violation( M, [ 10., 0., 0., 0.5, 0.5 ] )
    feas = least_violation( M, [ 10., 5., 5., 0.5, 0.5 ] )
    check( viol > 1e-3 and feas < 1e-9, "BALANCE, reduction order %d: %d monomial(s) lifted, a point that violates FT x1 = F1 by 5 violates "
           "the reformulated model by %.3g at least, a feasible point by %.1e" % ( order, len( M.lifted_variables ), viol, feas ) )

  # With FT x1 + FT x2 = FT in place of x1 + x2 = 1, division by FT gives the reduction constraint
  # x1 + x2 = 1, which linearizes no monomial: it must be appended with or without REDELIM
  nfct = {}
  for elim in ( False, True ):
    M = MINLPREF(); DAG = pymc.FFGraph()
    FT, F1, F2, x1, x2 = X = [ pymc.FFVar( DAG, n ) for n in ( "FT", "F1", "F2", "x1", "x2" ) ]
    M.set_dag( DAG ); M.set_decision( X, 0.1, 10., 0 ); M.set_objective( M.MIN, F1 + F2 - 2.*FT )
    M.add_constraint( M.EQ, x1*FT - F1 ); M.add_constraint( M.EQ, x2*FT - F2 ); M.add_constraint( M.EQ, x1*FT + x2*FT - FT )
    M.options.DISPLEVEL = 0; M.options.SRED.MIPSLV.SOLVER = slv; M.options.SRED.NODIV = False; M.options.REDELIM = elim
    M.setup(); M.propagate_bounds(); M.append_reduction_constraints( True )
    nfct[elim] = ( len( M.functions ), len( M.lifted_variables ) )
  check( nfct[False] == nfct[True] == ( 5, 0 ), "BALANCE with division: reduction constraint appended without and with REDELIM (%d and %d functions)"
         % ( nfct[False][0], nfct[True][0] ) )

  # The reduction constraint x1 + x2 = 1 is only implied where FT is not zero: with zero in the range
  # of FT, the division by FT is not made (REDDIVCHK), unless the check is turned off. The range is the
  # one after bound propagation: FT >= 1 as a constraint allows the division once bounds are propagated
  def balance_div( lo, chk=True, propagate=True, ctr=False, order=1 ):
    M = MINLPREF(); DAG = pymc.FFGraph()
    FT, F1, F2, x1, x2 = X = [ pymc.FFVar( DAG, n ) for n in ( "FT", "F1", "F2", "x1", "x2" ) ]
    M.set_dag( DAG ); M.set_decision( X, lo, 10., 0 ); M.set_objective( M.MIN, F1 + F2 - 2.*FT )
    M.add_constraint( M.EQ, x1*FT - F1 ); M.add_constraint( M.EQ, x2*FT - F2 ); M.add_constraint( M.EQ, x1*FT + x2*FT - FT )
    if ctr: M.add_constraint( M.GE, FT - 1. )
    M.options.DISPLEVEL = 0; M.options.SRED.MIPSLV.SOLVER = slv; M.options.SRED.NODIV = False; M.options.SRED.ORDER = order
    M.options.REDDIVCHK = chk
    M.setup()
    if propagate: M.propagate_bounds()
    M.append_reduction_constraints( True )
    return len( M.functions ) - ( 5 if ctr else 4 ) # number of reduction constraints appended
  check( MINLPREF().options.REDDIVCHK, "REDDIVCHK is on by default" )
  n = { lo: ( balance_div( lo ), balance_div( lo, propagate=False ), balance_div( lo, chk=False ) ) for lo in ( 0.1, 0., -1. ) }
  check( n[0.1] == ( 1, 1, 1 ) and n[0.] == n[-1.] == ( 0, 0, 1 ),
         "BALANCE with division: reduction constraint for FT in [0.1,10]; none for FT in [0,10] or [-1,10], unless REDDIVCHK is off" )
  check( balance_div( 0., ctr=True ) == 1 and balance_div( 0., ctr=True, propagate=False ) == 0,
         "BALANCE with division, FT in [0,10] and FT >= 1: reduction constraint after bound propagation, none without" )
  check( balance_div( 0., order=2 ) == 0 and balance_div( 0.1, order=2 ) == 1,
         "BALANCE with division, order 2: no divider holding FT for FT in [0,10]" )
  M = MINLPREF(); M.options.SRED.NODIVVAR = []; M.options.REDDIVCHK = False; O = MINLPREF.Options( M.options ); M.options.reset()
  check( not O.REDDIVCHK and M.options.REDDIVCHK, "REDDIVCHK copied with the options and reset" )

  print( "\n=== PARAMETERS" )
  # A model whose coefficients hold the parameters p and q: each reformulation is made once, and
  # must reproduce the functions of the original model at random points for random values of the
  # parameters; the new functions (definitions of lifted variables) vanish there. It has the size
  # of the reformulation made with numbers in place of the parameters
  def build_par( M, num=None ):
    DAG = pymc.FFGraph()
    x, y, z = V = [ pymc.FFVar( DAG, n ) for n in ( "x", "y", "z" ) ]
    M.set_dag( DAG ); M.set_decision( V, 0.5, 4., 0 )
    if num is None:
      p, q = P = [ pymc.FFVar( DAG, n ) for n in ( "p", "q" ) ]; M.add_parameter( P )
    else:
      p, q = num
    M.set_objective( M.MIN, x + q*y*y + p*z )
    M.add_constraint( M.EQ, p*x*y*z - q + 2.*x*x*y )
    M.add_constraint( M.EQ, x*x*y - z )
    M.add_constraint( M.EQ, x + p*y - 3. )
    M.add_constraint( M.LE, pymc.exp( p*x ) - 10.*y*y*z*q*q )
    M.add_constraint( M.LE, pymc.sqr( p )*q*x*y*y + q*x*x*x - 3.*p*x + p*q )
    M.options.DISPLEVEL = 0; M.options.SRED.MIPSLV.SOLVER = slv
    M.setup()
    return M
  def values( M, x, par ):
    return M.dag().eval( M.functions, M.variables + M.parameters, full_point( M, x, par ) + list( par ) )
  steps = { "flattening":              lambda M: ( M.flatten_linear_functions( True ), M.flatten_polynomial_functions( True ) ),
            "quadratization":          lambda M: ( M.quadratize_polynomial_functions( True ), ),
            "lifting":                 lambda M: ( M.lift_polynomial_subexpressions( True ), ),
            "lifting, quadratization": lambda M: ( M.lift_polynomial_subexpressions( True ), M.flatten_linear_functions( True ),
                                                   M.quadratize_polynomial_functions( True ) ) }
  import random
  for tag, step in steps.items():
    M0 = build_par( MINLPREF() ); M = build_par( MINLPREF() ); N = build_par( MINLPREF(), ( 1.3, 0.7 ) )
    done = step( M ); step( N )
    random.seed( 1 ); worst = aux = 0.
    for t in range( 20 ):
      x = [ random.uniform( 0.5, 4. ) for i in range(3) ]; par = [ random.uniform( -2., 2. ), random.uniform( 0.5, 3. ) ]
      v0, v = values( M0, x, par ), values( M, x, par )
      worst = max( [ worst ] + [ abs( a - b ) / max( 1., abs( a ) ) for a, b in zip( v0, v ) ] )
      aux = max( [ aux ] + [ abs( b ) for b in v[len( v0 ):] ] )
    sizes = lambda R: ( len( R.variables ), len( R.functions ), len( R.lifted_variables ) )
    check( all( done ) and worst < 1e-9 and aux < 1e-9 and sizes( M ) == sizes( N ),
           "%s with parameters: %d variables (%d lifted), %d functions, as with numbers; the functions are reproduced at random "
           "points for random parameter values (%.1e)" % ( tag, sizes( M )[0], sizes( M )[2], sizes( M )[1], max( worst, aux ) ) )
  M = build_par( MINLPREF() ); M.quadratize_polynomial_functions( True )
  check( len( M.lifted_variables ) == 2 and len( M.variables ) == 5, "quadratization with parameters: no auxiliary variable for a parameter (2 lifted monomials)" )

  # A coefficient that is not polynomial in the parameter, exp(p) x y z: this function is left as
  # it is, and no longer prevents the reformulation of the others
  M = MINLPREF(); DAG = pymc.FFGraph()
  x, y, z = V = [ pymc.FFVar( DAG, n ) for n in ( "x", "y", "z" ) ]; p = pymc.FFVar( DAG, "p" )
  M.set_dag( DAG ); M.set_decision( V, 0.5, 4., 0 ); M.add_parameter( [ p ] ); M.set_objective( M.MIN, x + y + z )
  M.add_constraint( M.EQ, pymc.exp( p )*x*y*z - 1. ); M.add_constraint( M.EQ, x*x*y - z )
  M.options.DISPLEVEL = 0; M.setup()
  ok = M.quadratize_polynomial_functions( True )
  at = [ 1.3, 0.7, 2.1 ]; v = values( M, at, [ 0.4 ] )
  check( ok and len( M.lifted_variables ) > 0 and near( v[1], math.exp( 0.4 )*1.3*0.7*2.1 - 1. ) and near( v[2], 1.3*1.3*0.7 - 2.1 ),
         "a coefficient exp(p): that function is left as it is, the others are quadratized (%d lifted monomials)" % len( M.lifted_variables ) )

  # Reduction constraints with a parametric coefficient: FT x1 = F1, FT x2 = F2, x1 + a x2 = 1
  def build_stream( M, num=None, elim=False ):
    DAG = pymc.FFGraph()
    FT, F1, F2, x1, x2 = V = [ pymc.FFVar( DAG, n ) for n in ( "FT", "F1", "F2", "x1", "x2" ) ]
    M.set_dag( DAG ); M.set_decision( V, -10., 10., 0 )
    if num is None:
      a = pymc.FFVar( DAG, "a" ); M.add_parameter( [ a ] )
    else:
      a = num
    M.set_objective( M.MIN, F1 + F2 - 2.*FT )
    M.add_constraint( M.EQ, x1*FT - F1 ); M.add_constraint( M.EQ, x2*FT - F2 ); M.add_constraint( M.EQ, x1 + a*x2 - 1. )
    M.options.DISPLEVEL = 0; M.options.SRED.MIPSLV.SOLVER = slv; M.options.REDELIM = elim
    M.setup(); M.append_reduction_constraints( True )
    return M
  for elim in ( False, True ):
    M = build_stream( MINLPREF(), elim=elim ); N = build_stream( MINLPREF(), 0.7, elim )
    feas = viol = 0.; low = 1e30
    for av in ( 0.5, 2., -1., 0. ):
      ft, x2v = 3., 0.4; x1v = 1. - av*x2v
      xf = [ ft, x1v*ft, x2v*ft, x1v, x2v ]
      val = values( M, xf, [ av ] )
      feas = max( [ feas ] + [ abs( v ) for v in val[1:] ] )
      xv = list( xf ); xv[1] += 5. # violates FT x1 = F1 by 5
      low = min( low, least_violation( M, xv, [ av ] ) )
    check( len( M.functions ) == len( N.functions ) == 5 and len( M.lifted_variables ) == len( N.lifted_variables ) == ( 1 if elim else 0 )
           and feas < 1e-9 and low > 1e-3,
           "STREAM with a parametric coefficient, REDELIM %s: reduction constraint appended%s, as with a number; feasible points stay "
           "feasible for 4 parameter values (%.1e), a point that violates FT x1 = F1 by 5 violates the model by %.3g at least"
           % ( elim, " and 1 monomial lifted" if elim else "", feas, low ) )

  # Uniqueness of the inverse with Gauss-Seidel bounds: y^2 = x with y in [-1,1] is not inverted
  M = MINLPREF(); MODELS["GSUNIQ"][0]( M ); refs["ELIM+GS+IPOW"]( M )
  elim = M.eliminated_variables
  check( 1 not in elim and 2 in elim, "GSUNIQ: y not eliminated (non-unique inverse of y^2 = x), z eliminated" )
  check( all( str( V ) for V in M.variables ) and all( isinstance( e, pymc.FFVar ) for e in elim.values() ),
         "eliminated variables given as expressions" )

  # Names of variables excluded from elimination
  M = MINLPREF(); MODELS["GSUNIQ"][0]( M ); M.options.ELIMVARKEEP = { "z" }; refs["ELIM"]( M )
  check( 2 not in M.eliminated_variables, "GSUNIQ: variable named in ELIMVARKEEP not eliminated" )

  # The classes of the functions and of the model are those of the flattened functions:
  # (x+y)*(x-y) - sqr(x) + sqr(y) + x is x once flattened, also after an update of the bounds
  def flattened( update ):
    M = MINLPREF(); M.options.DISPLEVEL = 0; DAG = pymc.FFGraph()
    x, y = X = [ pymc.FFVar( DAG, n ) for n in ( "x", "y" ) ]
    M.set_dag( DAG ); M.set_decision( X, 0., 1., 0 )
    M.set_objective( M.MIN, (x + y)*(x - y) - pymc.sqr( x ) + pymc.sqr( y ) + x ); M.setup()
    if update: M.update_bounds()
    c0 = M.problem_class
    return c0, M.flatten_quadratic_functions( True ), M.problem_class, M.propagate_bounds()
  Q, L = pymc.FFDep.TYPE.Q, pymc.FFDep.TYPE.L
  check( flattened( False ) == ( Q, True, L, True ) and flattened( True ) == ( Q, True, L, True ),
         "terms that cancel: a quadratic model, linear once flattened, before and after an update of the bounds" )

  # Integer auxiliary variables (AUXINT): the auxiliary variables that stand for a polynomial with integer
  # coefficients in integer variables are integer -- here the lifted x + 2*y and the monomials of the
  # quadratisation in x, y, z, w -- and the others continuous: the lifted 0.5*x + y, those in u, and the
  # power 0.3 of x + 2*y + 1, whose sparse polynomial MC++ would give as 1. Integer values at integer
  # points of the model, and all continuous without the option
  def auxint( on ):
    M = MINLPREF(); M.options.DISPLEVEL = 0; DAG = pymc.FFGraph()
    x, y, z, w, u = X = [ pymc.FFVar( DAG, n ) for n in "xyzwu" ]
    M.set_dag( DAG ); M.set_decision( X, [ 0., 0., 0., -2., 0. ], [ 1., 1., 1., 3., 2. ], [ 1, 1, 1, 1, 0 ] )
    M.set_objective( M.MIN, x*y*z*w - 2.*x*y*u )
    M.add_constraint( M.LE, pymc.sqr( x + 2.*y )*z - 3. )
    M.add_constraint( M.LE, pymc.sqr( 0.5*x + y )*u - 3. )
    M.add_constraint( M.LE, pymc.pow( x + 2.*y + 1., 0.3 )*w - 5. )
    M.options.AUXINT = on; M.setup()
    M.lift_polynomial_subexpressions( True ); M.flatten_linear_functions( True ); M.quadratize_polynomial_functions( True )
    V, L, typ = M.variables, M.lifted_variables, M.variable_types
    integral = True
    for pt in [ ( a, b, c, d, e ) for a in ( 0, 1 ) for b in ( 0, 1 ) for c in ( 0, 1 ) for d in ( -2, 3 ) for e in ( .3, 1.7 ) ]:
      vals = list( pt )
      for i in range( 5, len( V ) ):
        vals.append( M.dag().eval( [ L[i] ], V[:i], vals )[0] )
        integral = integral and ( not typ[i] or vals[-1] == round( vals[-1] ) )
    return typ[5:], integral
  t0, _ = auxint( False )
  t1, integral = auxint( True )
  check( MINLPREF().options.AUXINT is False and len( t0 ) == len( t1 ) and not any( t0 ) and 0 < sum( t1 ) < len( t1 ) and integral,
         "AUXINT: %d of %d auxiliary variables integer (none by default), integer at the integer points" % ( sum( t1 ), len( t1 ) ) )

  # AUXINT with a parameter p: an auxiliary variable in p is continuous, whatever p, and the test tells it apart
  # without evaluating it -- the evaluation without p failed, and MC++ printed "Subgraph evaluation failed --
  # missing variable p" to the error stream (seen with NCVX, where AUXINT is on by default)
  def auxint_param():
    M = MINLPREF(); M.options.DISPLEVEL = 0; DAG = pymc.FFGraph()
    x, y = X = [ pymc.FFVar( DAG, n ) for n in "xy" ]; p = pymc.FFVar( DAG, "p" )
    M.set_dag( DAG ); M.set_decision( X, 0., 3., 1 ); M.add_parameter( [ p ] )
    M.set_objective( M.MIN, pymc.sqr( x + 2.*y )*x + pymc.sqr( x - p )*y )
    M.options.AUXINT = True; M.setup()
    M.lift_polynomial_subexpressions( True ); M.flatten_linear_functions( True ); M.quadratize_polynomial_functions( True )
    V, L, typ = M.variables, M.lifted_variables, M.variable_types
    # an auxiliary variable is in p where its value at x = 1, y = 2 changes with p
    va, vb = [ 1., 2. ], [ 1., 2. ]
    for i in range( 2, len( V ) ):
      va.append( M.dag().eval( [ L[i] ], V[:i] + [ p ], va + [ .5 ] )[0] )
      vb.append( M.dag().eval( [ L[i] ], V[:i] + [ p ], vb + [ 1.5 ] )[0] )
    inp = [ va[i] != vb[i] for i in range( 2, len( V ) ) ]
    return typ[2:], inp
  err = tempfile.TemporaryFile( mode="w+b" ); sys.stderr.flush(); saved = os.dup( 2 ); os.dup2( err.fileno(), 2 )
  try:
    typp, inp = auxint_param()
  finally:
    os.dup2( saved, 2 ); os.close( saved )
  err.seek( 0 ); printed = err.read().decode( errors="replace" ).strip()
  check( not printed and 0 < sum( typp ) and any( inp ) and not any( t and q for t, q in zip( typp, inp ) ),
         "AUXINT with a parameter: %d of %d auxiliary variables integer, those in p continuous, nothing printed%s"
         % ( sum( typp ), len( typp ), "" if not printed else " (printed: " + printed.splitlines()[0] + ")" ) )

  # Flattening with a parameter p: a function that is not a polynomial in p is left as it is. Its class takes p
  # for a constant, and MC++ 5.2.1 expanded the real power of p by the integer part of its exponent, so that
  # pow(p,0.3)*x was flattened to x and pow(p,2.5)*x to p^2*x; p^2*x + y*x is expanded
  M = MINLPREF(); M.options.DISPLEVEL = 0; DAG = pymc.FFGraph()
  x, y = X = [ pymc.FFVar( DAG, n ) for n in "xy" ]; p = pymc.FFVar( DAG, "p" )
  M.set_dag( DAG ); M.set_decision( X, 0., 4., 0 ); M.add_parameter( [ p ] ); M.set_objective( M.MIN, x + y )
  for f in ( pymc.pow( p, 0.3 )*x + y, pymc.pow( p, 2.5 )*x + y, pymc.pow( p, -3 )*x + y, pymc.sqr( p )*x + y*x ):
    M.add_constraint( M.LE, f - 3. )
  M.setup()
  pts = [ [ 1., 2., 2. ], [ .5, 3., 1.7 ], [ 2.5, .5, 3.1 ] ]
  before = [ M.dag().eval( M.functions, M.variables + M.parameters, pt ) for pt in pts ]
  done = M.flatten_linear_functions( True ), M.flatten_quadratic_functions( True ), M.flatten_polynomial_functions( True )
  after = [ M.dag().eval( M.functions, M.variables + M.parameters, pt ) for pt in pts ]
  check( any( done ) and all( near( a, b, 1e-12 ) for va, vb in zip( before, after ) for a, b in zip( va, vb ) ),
         "flattening with a parameter: the functions take the same values at three points, real powers of p included" )

  # Cuts from the necessary conditions of optimality: multipliers are added at setup
  M = MINLPREF(); MODELS["HS071"][0]( M ); M.options.DISPLEVEL = 0; M.options.NCOCUTS = True; M.setup()
  check( len( M.variables ) > 4 and len( M.functions ) > 3 and M.propagate_bounds(),
         "HS071: %d variables and %d functions with the optimality cuts" % ( len( M.variables ), len( M.functions ) ) )

  print( "\n=== MODEL ACCESS AND LIFETIMES" )
  M = MINLPREF(); MODELS["HS071"][0]( M ); refs["LIFT+QUAD"]( M )
  check( M.problem_class == pymc.FFDep.TYPE.Q, "HS071 quadratized: problem class " + str( M.problem_class ) )
  check( M.reduced_variables == set() and len( M.variable_initials ) >= 0, "reduced variables and initial values read" )
  V, F, L, D = M.variables, M.functions, M.lifted_variables, M.dag()
  n = len( V )
  xs = full_point( M, MODELS["HS071"][2] )
  f0 = D.eval( F, V, xs )[0]
  M.setup()                      # starts a new DAG: the expressions above describe the model as it was
  check( len( M.variables ) == 4 and len( V ) == n and near( D.eval( F, V, xs )[0], f0 ),
         "expressions obtained before a second setup still valid" )
  M2 = MINLPREF(); M2.options.DISPLEVEL = 0; M2.copy_from( M ); M.copy_from( M2 ); M.copy_from( M )
  check( near( D.eval( F, V, xs )[0], f0 ) and len( M.variables ) == 4, "and after copy_from" )
  del M, M2; gc.collect()
  check( near( D.eval( F, V, xs )[0], f0 ) and all( len( str( Fi ) ) for Fi in L.values() ),
         "and after the object is deleted" )
  del V, F, L, D; gc.collect()

  print( "\n=== ELIMINATION THROUGH A DIVISION" )
  # p*q = 3A + B solved for p = (3A+B)/q: with the invertibility check ELIMGSBND, refused if the
  # range of q contains zero (the points with q = 0 would be lost and the relaxation would fail
  # where q can vanish)
  def pool( qlo, gsbnd ):
    DAG = pymc.FFGraph()
    A, B, q, p = [ pymc.FFVar( DAG, n ) for n in "A B q p".split() ]
    M = MINLPREF(); M.set_dag( DAG )
    M.add_decision( [A], 0., 100., 0 ); M.add_decision( [B], 0., 100., 0 )
    M.add_decision( [q], qlo, 100., 0 ); M.add_decision( [p], 1., 3., 0 )
    M.set_objective( M.MIN, 6.*A + 16.*B - 10.*q*p )
    M.add_constraint( M.EQ, p*q - 3.*A - B )
    M.options.DISPLEVEL = 0; M.options.SELIM.MIPSLV.SOLVER = slv
    M.options.SELIM.ELIMMLIN = True; M.options.ELIMVARKEEP = { "A", "B", "q" }; M.options.ELIMGSBND = gsbnd
    M.setup(); M.propagate_bounds(); M.eliminate_invertible_constraints( True )
    return sorted( M.eliminated_variables )
  e0, e1, e2 = pool( 0., True ), pool( 1., True ), pool( 0., False )
  check( e0 == [] and e1 == [ 3 ] and e2 == [ 3 ],
         "p = (3A+B)/q with ELIMGSBND: elimination refused with q in [0,100] (%s), made with q in [1,100] (%s); made with q in [0,100] without ELIMGSBND (%s)"
         % ( e0, e1, e2 ) )

  print( "\n=== ELIMINATION WITH A VARIABLE WITHOUT BOUND" )
  # c >= x^2*y - 20 after the elimination of z = x*y: c, without upper bound, is in a function that the
  # reduced-space operation would hold, whose McCormick cuts at the mid-point of the ranges lose their
  # constants to rounding -- no elimination unless c is bounded, the test is moved (ELIMMAXDIAM) or
  # the operation is relaxed through its expression tree (AUX)
  def wide( cup, maxdiam=None, aux=False ):
    DAG = pymc.FFGraph()
    x, y, z, c = [ pymc.FFVar( DAG, n ) for n in "x y z c".split() ]
    M = MINLPREF(); M.set_dag( DAG )
    M.add_decision( [x], 1., 2., 0 ); M.add_decision( [y], 1., 2., 0 )
    M.add_decision( [z], 1., 4., 0 ); M.add_decision( [c], 0., cup, 0 )
    M.set_objective( M.MIN, c )
    M.add_constraint( M.EQ, z - x*y ); M.add_constraint( M.GE, c - z*x + 20. )
    M.options.DISPLEVEL = 0; M.options.SELIM.MIPSLV.SOLVER = slv
    M.options.ELIMVARKEEP = { "x", "y", "c" }
    if maxdiam is not None: M.options.ELIMMAXDIAM = maxdiam
    if aux: M.options.OPELIM.RELAX = { M.options.OPELIM.AUX }
    M.setup(); M.propagate_bounds()
    ok = M.eliminate_invertible_constraints( True )
    return ok, sorted( M.eliminated_variables ), M.contains_dagext
  w0, w1, w2, w3 = wide( INF ), wide( 100. ), wide( 100., 10. ), wide( INF, None, True )
  check( MINLPREF().options.ELIMMAXDIAM == 1e10 and w0 == ( False, [], False ) and w1 == ( True, [ 2 ], True )
         and w2 == ( False, [], False ) and w3 == ( True, [ 2 ], True ),
         "ELIMMAXDIAM 1e10 by default: no elimination with c unbounded %s, z eliminated with c <= 100 %s, "
         "none with ELIMMAXDIAM = 10 %s, z eliminated with c unbounded and AUX %s"
         % ( w0, w1, w2, w3 ) )

  print( "\n=== ELIMINATION: EACH VARIABLE PAIRED WITH ITS OWN CONSTRAINT" )
  # x = 0 and z = u + x*y. The constraint x = 0 is a variable of the DAG, z - x*y - u an expression: the two are
  # numbered apart, and hold the same index when four variables come before x. The constraint through which a
  # variable is eliminated was found by that index alone, so that both variables were paired with the first of the
  # two constraints -- which the model then lost. Tried with 0 to 7 variables before x, for the two orders
  def paired( k, xfirst ):
    DAG = pymc.FFGraph()
    D = [ pymc.FFVar( DAG, "d%d" % i ) for i in range( k ) ]
    x, y, z, u = [ pymc.FFVar( DAG, n ) for n in "x y z u".split() ]
    M = MINLPREF(); M.set_dag( DAG )
    for d in D: M.add_decision( [d], 0., 1., 0 )
    M.add_decision( [x], -1., 1., 0 ); M.add_decision( [y], 1., 2., 0 )
    M.add_decision( [z], -4., 4., 0 ); M.add_decision( [u], 0., 2., 0 )
    M.set_objective( M.MIN, u + z*y )
    if xfirst: M.add_constraint( M.EQ, x ); M.add_constraint( M.EQ, z - x*y - u )
    else:      M.add_constraint( M.EQ, z - x*y - u ); M.add_constraint( M.EQ, x )
    if D:
      S = D[0]
      for d in D[1:]: S = S + d
      M.add_constraint( M.GE, S - u )
    M.options.DISPLEVEL = 0; M.options.SELIM.MIPSLV.SOLVER = slv
    M.options.ELIMVARKEEP = { "u", "y" } | { "d%d" % i for i in range( k ) }
    M.setup(); M.propagate_bounds()
    ok = M.eliminate_invertible_constraints( True )
    # variables x and z, at k and k+2; functions: 0 the objective, then the constraints in their order
    fx, fz = ( 1, 2 ) if xfirst else ( 2, 1 )
    return ok and sorted( M.eliminated_variables ) == [ k, k+2 ] \
           and sorted( M.invertible_constraints ) == [ ( k, fx ), ( k+2, fz ) ]
  wrong = [ ( k, xfirst ) for k in range( 8 ) for xfirst in ( False, True ) if not paired( k, xfirst ) ]
  check( wrong == [], "x = 0 and z = u + x*y, with 0 to 7 variables before x: x and z eliminated, each through its own "
         "constraint" + ( "" if not wrong else " -- not with (variables before x, x = 0 first) = %s" % wrong ) )

  print( "\n=== OUTCOME OF THE ELIMINATION" )
  # The same model: the elimination returns whether a variable was eliminated, and leaves the model as it is
  # otherwise -- its functions are then not held in a reduced-space operation (DAGEXT) over all the variables
  def pool_model( qlo, gsbnd ):
    DAG = pymc.FFGraph()
    A, B, q, p = [ pymc.FFVar( DAG, n ) for n in "A B q p".split() ]
    M = MINLPREF(); M.set_dag( DAG )
    M.add_decision( [A], 0., 100., 0 ); M.add_decision( [B], 0., 100., 0 )
    M.add_decision( [q], qlo, 100., 0 ); M.add_decision( [p], 1., 3., 0 )
    M.set_objective( M.MIN, 6.*A + 16.*B - 10.*q*p )
    M.add_constraint( M.EQ, p*q - 3.*A - B )
    M.options.DISPLEVEL = 0; M.options.SELIM.MIPSLV.SOLVER = slv
    M.options.SELIM.ELIMMLIN = True; M.options.ELIMVARKEEP = { "A", "B", "q" }; M.options.ELIMGSBND = gsbnd
    M.setup(); M.propagate_bounds()
    return M
  def reduced_space( M ):
    # the functions of the model hold an FFDAGEXT operation, as seen in its DAG and as contains_dagext tells
    ext = any( "DAGEXT" in str( op ) for op in M.dag().subgraph( M.functions ).l_op )
    return ext if ext == M.contains_dagext else None
  M = pool_model( 0., True ); ok = M.eliminate_invertible_constraints( True )
  check( not ok and M.eliminated_variables == {} and M.reduced_variables == set() and M.invertible_constraints == [ ( 3, 1 ) ]
         and reduced_space( M ) is False and M.problem_class == pymc.FFDep.TYPE.Q,
         "every elimination refused by ELIMGSBND: returns False, and the model is unchanged" )
  M = pool_model( 1., True ); ok = M.eliminate_invertible_constraints( True )
  check( ok and sorted( M.eliminated_variables ) == [ 3 ] and M.reduced_variables == { 0, 1, 2 } and M.invertible_constraints == [ ( 3, 1 ) ]
         and reduced_space( M ),
         "p eliminated through the constraint: returns True, reduced_variables are the remaining variables, invertible_constraints the pair (p, constraint)" )
  # Search only: the selection is read from invertible_constraints, and the model is unchanged
  M = pool_model( 1., True ); ok = M.eliminate_invertible_constraints( False )
  check( ok and M.invertible_constraints == [ ( 3, 1 ) ] and M.eliminated_variables == {} and M.reduced_variables == set()
         and reduced_space( M ) is False and len( M.functions ) == 2,
         "search without add2dag: returns True, selection in invertible_constraints, model unchanged" )
  ok = M.eliminate_invertible_constraints( True )
  check( ok and sorted( M.eliminated_variables ) == [ 3 ], "then with add2dag: p eliminated" )
  M.setup()
  check( M.invertible_constraints == [] and M.eliminated_variables == {} and reduced_space( M ) is False, "selection cleared by setup" )
  # A model given with an FFDAGEXT operation
  DAG = pymc.FFGraph(); x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" )
  F = pymc.FFDAGEXT()( [x,y], pymc.DAGEXT( DAG, [x,y], [ pymc.sqr(x-2.) + pymc.sqr(y-1.), x*y - 2. ] ) )
  M = MINLPREF(); M.set_dag( DAG ); M.add_decision( [x,y], 0.5, 4., 0 ); M.set_objective( M.MIN, F[0] ); M.add_constraint( M.LE, F[1] )
  M.options.DISPLEVEL = 0
  check( refused( lambda: M.contains_dagext ), "contains_dagext before setup refused" )
  M.setup()
  check( M.contains_dagext and reduced_space( M ) is True, "model given with an FFDAGEXT operation: contains_dagext" )
  # No invertible constraint: an inequality only, then an equality that cannot be inverted
  for name, ctr in ( ( "no equality constraint", lambda M, x, y: M.add_constraint( M.LE, x*y - 1. ) ),
                     ( "an equality that cannot be inverted", lambda M, x, y: M.add_constraint( M.EQ, pymc.sin( x )*pymc.cos( y ) + pymc.sin( y )*pymc.cos( x ) - 0.5 ) ) ):
    DAG = pymc.FFGraph(); x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" )
    M = MINLPREF(); M.set_dag( DAG ); M.add_decision( [x,y], -2., 2., 0 ); M.set_objective( M.MIN, x + y ); ctr( M, x, y )
    M.options.DISPLEVEL = 0; M.options.SELIM.MIPSLV.SOLVER = slv; M.setup()
    r1, r2 = M.eliminate_invertible_constraints( False ), M.eliminate_invertible_constraints( True )
    check( not r1 and not r2 and M.invertible_constraints == [] and M.eliminated_variables == {},
           name + ": returns False without and with add2dag" )

  print( "\n=== COPIES" )
  M = MINLPREF(); MODELS["EX6_1_4"][0]( M ); refs["LIFT+QUAD"]( M )
  C = MINLPREF(); C.options.DISPLEVEL = 0; C.copy_from( M )
  viol, f = reformulation_at( C, MODELS["EX6_1_4"][2] )
  check( len( C.variables ) == len( M.variables ) and len( C.functions ) == len( M.functions )
         and viol < 1e-6 and near( f, MODELS["EX6_1_4"][1] ), "copy: same reformulation, x* feasible" )
  n = len( M.variables ); C.setup()
  check( len( M.variables ) == n and len( C.variables ) == 7, "copy independent of the source" )

  print( "\n=== EXPORT" )
  M = MINLPREF(); MODELS["HS071"][0]( M ); refs["LIFT"]( M )
  with tempfile.TemporaryDirectory() as d:
    gms = os.path.join( d, "hs071.gms" )
    ok = M.export_model( gms, MODELS["HS071"][2] )
    check( ok and os.path.getsize( gms ) > 0, "reformulated model exported to a GAMS file" )
    check( refused( lambda: M.export_model( gms, [ 1. ] ), ValueError ), "initial point of the wrong size refused" )

  print( "\n%d check(s) failed" % nfail if nfail else "\nall checks passed" )
  return nfail

if __name__ == "__main__":
  sys.exit( main() )
