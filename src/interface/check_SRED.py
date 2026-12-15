# Tests for the Python binding of mc::SRed, the search for reduction constraints: SRed on
# polynomials in indexed variables (SPoly of the MC++ module) and FFRed on polynomials in DAG
# variables (FFPoly). The same models as test/POLYSYMB/check_SRED.cpp: for each one, the first
# NC polynomials are equality constraints and the others only supply their monomials.
#  - the reduction constraints vanish at random points that satisfy the equality constraints
#  - the number of linearized monomials is the one returned
#  - division by a variable (NODIV off), no reduction constraint, the search without the
#    linearization step, a subset of the constraints
#  - variables excluded from the dividers (NODIVVAR): no constraint is divided by a monomial
#    that holds one of them, whatever the selection of the products, so that the reduction
#    constraints also hold at the feasible points where such a variable is zero; an excluded
#    variable is still used as a multiplier
#  - parameters (set_parameter): variables treated like coefficients. The reduction constraints
#    hold at feasible points for all the values of the parameters and may have parametric
#    coefficients; terms with different parameters do not cancel; parameters are not multipliers
#    nor dividers; the monomials linearized have no parameter in their coefficients; pruning gives
#    the same reduction constraints; a parameter that is in no polynomial changes nothing
#  - the options belong to the object; a MIP solver that is not in this build is refused
#  - limits of a search: with more products than PRODMAX at the order asked, the search is made at
#    the highest order that has no more, or not at all; a search past TIMELIMIT is stopped
#  - orders in turn: a search at order 2 returns the reduction constraints of order 1 first; the
#    elimination of all the products is given up for a selection if it fills in beyond FILLMAX
#  - a large model: many copies of a model in separate variables give the reduction constraints
#    of each copy
#  - selection of the products (orders 1 and 2): by default all the products that can take part
#    in a reduction constraint are used (exhaustive search); a selection by matching, by MIP and
#    by the linear relaxation of the MIP give as many reduction constraints, in the span of those
#    of the exhaustive search; so does the selection after pruning in these models
#  - an example where the selection after pruning misses a reduction constraint that the
#    exhaustive search, and the selection without pruning, find
# And for reduction orders 1 to 3, with SRed:
#  - the reduction constraints are linearly independent of each other and of the equality
#    constraints, hold no monomial outside the monomial set, and are as many as with order 1
#  - the linearized monomials are implied: taken as free variables, they add no degree of freedom
#    to the equality constraints at feasible points, and none belongs to a constraint in UsedCtr
#  - with the option LINPRIO at DEGREE, as many monomials are linearized, of degrees at least as
#    high in total, and they are implied too; in the model PRIORITY the two priorities differ
#  - a model without nonlinear monomial has no reduction constraint, nor have constraints without a
#    variable; a search can be repeated
#
# Usage: python3 check_SRED.py [GUROBI|CPLEX|HIGHS]
# The search needs no solver by default. The argument selects the MIP solver for the checks of
# the selection by MIP and by its linear relaxation (default: first MIP solver in this build),
# which are skipped if there is none.
# The MC++ module is imported as pymcpp, or pymc if pymcpp is not found.
# Exits with the number of failed checks.

import random, sys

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
havemip = slv is not None and MIPSLV.available( slv )
print( "MIP solver:", slv.name if havemip else "none (selection by MIP not checked)" )

# Models: name -> ( number of variables, number of equality constraints, NODIV, polynomials( X ),
#                   point( u ) satisfying the equality constraints, from random numbers u in [1,2] )
def balance( div ):
  def F( X ):
    FT, F1, F2, x1, x2 = X
    return [ x1*FT - F1, x2*FT - F2, ( x1*FT + x2*FT - FT ) if div else ( x1 + x2 - 1. ) ]
  def point( u ):
    FT, x1 = u[0], u[1]/3.
    return [ FT, x1*FT, (1.-x1)*FT, x1, 1.-x1 ]
  return ( 5, 3, not div, F, point )

def quad1():
  def F( X ): return [ X[0] + X[1] - 1., X[0]*X[0] - X[1]*X[1] - X[2] ]
  def point( u ): return [ u[0], 1.-u[0], u[0]**2 - (1.-u[0])**2 ]
  return ( 3, 1, True, F, point )

def quad2():
  def F( X ):
    return [ X[0] + 2*X[2] + X[4] + X[5] - 1, 2*X[0] - X[1] + X[3] + 3*X[5] - 2,
             X[1] + 6*X[3] + 2*X[4] - 3*X[5] + 1, 2*X[0] + X[3] + 3*X[4] - 1,
             X[6] - X[0]*X[0] - X[1]*X[1] - 3*(X[3]*X[3]) - X[4]*X[4] - 2*(X[5]*X[5])
             - 2*(X[0]*X[3]) - X[0]*X[4] - 2*(X[0]*X[5]) - X[1]*X[3] + X[1]*X[4]
             - 2*(X[1]*X[5]) + X[2]*X[3] - 4*(X[2]*X[4]) - 3*(X[2]*X[5]) - 6*(X[3]*X[4])
             - 9*(X[3]*X[5]) - X[4]*X[5] ]
  def point( u ):
    # the 2nd and 3rd constraints sum to 2 X0 + 7 X3 + 2 X4 = 1, which with the 4th gives X4 = 6 X3
    x3 = u[0]/10.; x4 = 6.*x3; x0 = ( 1. - x3 - 3.*x4 )/2.; x5 = u[1]
    return [ x0, -1. - 6.*x3 - 2.*x4 + 3.*x5, ( 1. - x0 - x4 - x5 )/2., x3, x4, x5, 0. ]
  return ( 7, 4, True, F, point )

def tunc29():
  def F( X ):
    return [ 1.22*X[3] - X[0] - X[4], 98e3*X[2]*X[10] - X[5], (X[1]+X[4])*X[11] - X[7],
             (X[3]*X[8] + 1e3*X[2])*X[10] - 1, X[0]*X[11] - 1,
             5.04*X[0] + 0.035*X[1] + 10*X[2] + 3.36*X[4] - 0.063*X[3]*X[6],
             35.82 - 0.222*X[9] - 0.9*X[8], -133 + 3*X[6] - 0.99*X[9],
             1.12*X[0] + 0.13167*X[0]*X[7] - 0.00667*X[0]*X[7]*X[7] - 0.99*X[3],
             57.425 + 1.098*X[7] - 0.038*X[7]*X[7] + 0.325*X[5] - 0.99*X[6] ]
  def point( u ):
    x = [ 0. ]*12
    x[0], x[3], x[1], x[2], x[8], x[6], x[9] = u[0], u[1], u[2], u[3]/10., u[4], u[5], u[6]
    x[4] = 1.22*x[3] - x[0]; x[11] = 1./x[0]; x[7] = ( x[1] + x[4] )*x[11]
    x[10] = 1./( x[3]*x[8] + 1e3*x[2] ); x[5] = 98e3*x[2]*x[10]
    return x
  return ( 12, 5, True, F, point )

def monom():
  # X0 (X1+1) = X2 and X0 + X3 = 1, with the monomials X0 X1^2, X1 X2 and X1 X3 present: the product
  # of the first constraint by X1 holds one of its own monomials, X0 X1. With X0 X1 and X1 X3
  # replaced by free variables, the first constraint would no longer hold where X1 = 1
  def F( X ): return [ X[0]*X[1] + X[0] - X[2], X[0] + X[3] - 1., X[0]*X[1]*X[1] + X[1]*X[2] + X[1]*X[3] ]
  def point( u ): return [ u[0], u[1], u[0]*(u[1]+1.), 1.-u[0] ]
  return ( 4, 2, True, F, point )

def priority():
  # X0 + X1 X3 = 1 and X0 + X4 = 2, with the monomials X0 X2, X1 X2 X3 and X2 X4 present: their
  # products by X2 give two reduction constraints, X0 X2 + X1 X2 X3 = X2 and X0 X2 + X2 X4 = 2 X2.
  # Two monomials can be linearized: X0 X2 is in both, X1 X2 X3 has the highest degree
  def F( X ): return [ X[0] + X[1]*X[3] - 1., X[0] + X[4] - 2., X[0]*X[2] + X[1]*X[2]*X[3] + X[2]*X[4] ]
  def point( u ): return [ u[0], u[1], u[2], (1.-u[0])/u[1], 2.-u[0] ]
  return ( 5, 2, True, F, point )

MODELS = { "BALANCE (with division)": balance( True ), "BALANCE (with multiplication)": balance( False ),
           "QUAD1": quad1(), "QUAD2": quad2(), "TUNC29": tunc29(), "MONOM": monom(), "PRIORITY": priority() }
# feasible points of a special kind: MONOM with X1 = 1
SPECIAL = { "MONOM": lambda u: [ u[0], 1., 2.*u[0], 1.-u[0] ] }

def variables( POLY, n ):
  # polynomial variables and their keys: indices, or DAG variables (the DAG is returned to keep it)
  if POLY is pymc.FFPoly:
    DAG = pymc.FFGraph()
    V = [ pymc.FFVar( DAG, "x" + str(i) ) for i in range(n) ]
    return [ POLY( v ) for v in V ], V, DAG
  return [ POLY( i ) for i in range(n) ], list( range(n) ), None

def environment( RED, nodiv=True ):
  SR = RED()
  if havemip: SR.options.MIPSLV.SOLVER = slv
  SR.options.MIPSLV.DISPLEVEL = 0
  SR.options.NODIV = nodiv
  return SR

def magnitude( pol, at ):
  # sum of the magnitudes of the terms of a polynomial at a point
  total = 0.
  for mon, coef in pol.coefmon.items():
    val = abs( coef )
    for k, e in mon.expr: val *= abs( at[k] )**e
    total += val
  return total

def rank( A, tol=1e-8 ):
  # numerical rank of a matrix given by rows, after scaling the rows to unit norm
  A = [ list( r ) for r in A if any( r ) ]
  for r in A:
    nrm = sum( v*v for v in r )**0.5
    for j in range( len( r ) ): r[j] /= nrm
  rk = 0; ncol = len( A[0] ) if A else 0
  for j in range( ncol ):
    if rk == len( A ): break
    piv = max( range( rk, len( A ) ), key=lambda i: abs( A[i][j] ) )
    if abs( A[piv][j] ) <= tol: continue
    A[rk], A[piv] = A[piv], A[rk]
    for i in range( rk+1, len( A ) ):
      f = A[i][j] / A[rk][j]
      if f: A[i] = [ a - f*b for a, b in zip( A[i], A[rk] ) ]
    rk += 1
  return rk

def coefficients( P ):
  # coefficients of the polynomials P over their monomials
  col = {}
  for p in P:
    for mon, coef in p.coefmon.items():
      if coef: col.setdefault( mon, len( col ) )
  A = [ [ 0. ]*len( col ) for p in P ]
  for i, p in enumerate( P ):
    for mon, coef in p.coefmon.items():
      if coef: A[i][col[mon]] = coef
  return A

def jacobian( P, x, elim ):
  # derivatives of the polynomials P at x with respect to the variables and to the monomials in
  # elim, each taken as an independent variable in place of the monomial
  col = { mon: len( x ) + j for j, mon in enumerate( elim ) }
  J = [ [ 0. ]*( len( x ) + len( elim ) ) for p in P ]
  for i, p in enumerate( P ):
    for mon, coef in p.coefmon.items():
      if mon in col: J[i][col[mon]] += coef; continue
      for k, e in mon.expr:
        d = coef * e * x[k]**(e-1)
        for k2, e2 in mon.expr:
          if k2 != k: d *= x[k2]**e2
        J[i][k] += d
  return J

def freedom( P, NC, red, elim, x ):
  # degrees of freedom added at x by taking the monomials in elim as free variables in the
  # equality constraints P[:NC] and the reduction constraints
  return ( len( x ) + len( elim ) - rank( jacobian( P[:NC] + red, x, elim ) ) ) - ( len( x ) - rank( jacobian( P[:NC], x, [] ) ) )

counts = {}
for RED, POLY in ( ( canon.SRed, pymc.SPoly ), ( canon.FFRed, pymc.FFPoly ) ):
  print( "\n===", RED.__name__, "on", POLY.__name__ )
  for name, ( NX, NC, nodiv, F, point ) in MODELS.items():
    X, key, DAG = variables( POLY, NX )
    P = F( X )
    SR = environment( RED, nodiv )
    SR.set_monomials( P )
    nlin = SR.search_reductions( P[:NC] )
    red, lin = SR.RedCtr, SR.ElimMon
    counts[RED.__name__,name] = ( len( red ), nlin )
    check( not SR.mip_failed and len( red ) > 0 and nlin == len( lin ) <= len( red ) and len( str( SR ) ) > 0,
           "%s: %d reduction constraint(s), %d linearized monomial(s)" % ( name, len( red ), nlin ) )
    random.seed( 7 )
    feas = worst = 0.
    for t in range( 20 ):
      at = dict( zip( key, point( [ random.uniform( 1., 2. ) for i in range(8) ] ) ) )
      feas = max( [ feas ] + [ abs( p.eval( at ) ) for p in P[:NC] ] )
      worst = max( [ worst ] + [ abs( r.eval( at ) ) / max( 1., magnitude( r, at ) ) for r in red ] )
    check( feas < 1e-9 and worst < 1e-9, "%s: reduction constraints vanish where the equality constraints hold (%.1e)" % ( name, worst ) )
    check( all( ( r - p ).nmon > 0 and ( r + p ).nmon > 0 for r in red for p in P[:NC] ),
           "%s: reduction constraints differ from the equality constraints" % name )

  # Reduction orders 1 to 3
  if POLY is pymc.SPoly:
    print( "\n=== REDUCTION ORDERS 1 TO 3" )
    for name, ( NX, NC, nodiv, F, point ) in MODELS.items():
      X, key, DAG = variables( POLY, NX )
      P = F( X )
      setmon = { mon for p in P for mon in p.coefmon }
      for order in ( 1, 2, 3 ):
        SR = environment( RED, nodiv ); SR.options.ORDER = order
        SR.set_monomials( P )
        nlin = SR.search_reductions( P[:NC] )
        red, lin, tag = SR.RedCtr, SR.ElimMon, "%s, order %d" % ( name, order )
        if SR.mip_failed:
          print( "        %s: MIP model not solved, skipped" % tag ); continue
        if order == 1: nred1 = len( red )
        rkeq, rkall = rank( coefficients( P[:NC] ) ), rank( coefficients( P[:NC] + red ) )
        check( rkall == rkeq + len( red ), "%s: %d reduction constraint(s), %d linearly independent of each other and of the equality constraints"
               % ( tag, len( red ), rkall - rkeq ) )
        if nodiv:
          check( all( mon.tord <= 1 or mon in setmon for r in red for mon in r.coefmon ) and len( red ) == nred1,
                 "%s: no monomial outside the monomial set, as many reduction constraints as with order 1" % tag )
        random.seed( 11 ); extra = 0
        for t in range( 5 ):
          u = [ random.uniform( 1., 2. ) for i in range(8) ]
          extra = max( extra, freedom( P, NC, red, lin, point( u ) ) )
          if name in SPECIAL: extra = max( extra, freedom( P, NC, red, lin, SPECIAL[name]( u ) ) )
        inuse = { mon for c in SR.UsedCtr for mon in P[c].coefmon if mon.tord > 1 }
        check( nlin == len( lin ) and not extra and not inuse & set( lin ),
               "%s: %d linearized monomial(s), implied by the constraints and in none of the constraints used %s" % ( tag, nlin, sorted( SR.UsedCtr ) ) )
        # priority to the monomials of highest degree: second search on the same object
        SR.options.LINPRIO = RED.Options.DEGREE
        nlin2 = SR.search_reductions( P[:NC] ); red2, lin2 = SR.RedCtr, SR.ElimMon
        random.seed( 11 ); extra = 0
        for t in range( 5 ):
          u = [ random.uniform( 1., 2. ) for i in range(8) ]
          extra = max( extra, freedom( P, NC, red2, lin2, point( u ) ) )
          if name in SPECIAL: extra = max( extra, freedom( P, NC, red2, lin2, SPECIAL[name]( u ) ) )
        deg, deg2 = sum( mon.tord for mon in lin ), sum( mon.tord for mon in lin2 )
        check( nlin2 == nlin == len( lin2 ) and deg2 >= deg and not extra and not inuse & set( lin2 ),
               "%s, highest degree first: %d linearized monomial(s) of total degree %d (%d by default), implied by the constraints" % ( tag, nlin2, deg2, deg ) )

    print( "\n=== SELECTION OF THE PRODUCTS" )
    # settings: name, SELECT, PRUNE, ALLMAX, CONTRELAX, whether a MIP solver is needed
    OPT = RED.Options
    SETTINGS = [ ( "exhaustive search", OPT.MATCH, True, 2000, False, False ), ( "matching", OPT.MATCH, False, 0, False, False ),
                 ( "MIP", OPT.MIP, False, 0, False, True ), ( "linear relaxation of the MIP", OPT.MIP, False, 0, True, True ),
                 ( "pruning and matching", OPT.MATCH, True, 0, False, False ), ( "pruning and MIP", OPT.MIP, True, 0, False, True ) ]
    for name, ( NX, NC, nodiv, F, point ) in MODELS.items():
      X, key, DAG = variables( POLY, NX )
      P = F( X )
      rkeq = rank( coefficients( P[:NC] ) )
      for order in ( 1, 2 ):
        ref, res, ok = None, [], True
        for sname, select, prune, allmax, lp, mip in SETTINGS:
          if mip and not havemip: continue
          SR = environment( RED, nodiv ); SR.options.ORDER = order
          SR.options.SELECT = select; SR.options.PRUNE = prune; SR.options.ALLMAX = allmax; SR.options.MIPSLV.CONTRELAX = lp
          SR.set_monomials( P ); SR.search_reductions( P[:NC], LINEARIZE=False )
          if SR.mip_failed: res.append( sname + " not solved" ); continue
          red = SR.RedCtr
          if ref is None: ref = red
          rkref = rank( coefficients( P[:NC] + ref ) )
          same = ( len( red ) == len( ref ) and rank( coefficients( P[:NC] + ref + red ) ) == rkref == rkeq + len( ref )
                   and SR.exhaustive == ( allmax > 0 ) )
          ok = ok and same
          res.append( str( len( red ) ) + ( "" if same else " (!)" ) )
        check( ok, "%s, order %d: same reduction constraints with every selection (%s)" % ( name, order, ", ".join( res ) ) )

    # X0 + X1 + X2 = 1 and X2 + X3 = 1, with the monomials X2^2 and X2 X3 present. The product of
    # the second constraint by X2 is a reduction constraint by itself, X2^2 + X2 X3 = X2. The
    # pruning removes it, X2 being the leading variable of the first constraint: it is the
    # combination X2 f1 + X3 f1 - X0 f2 - X1 f2 + f2 - f1, in which the four new monomials X0 X2,
    # X1 X2, X0 X3, X1 X3 cancel. Four products for four new monomials: a selection, which counts
    # them, takes none, whereas the elimination of all four finds the reduction constraint
    X, key, DAG = variables( POLY, 4 )
    P = [ X[0] + X[1] + X[2] - 1., X[2] + X[3] - 1., X[2]*X[2] + X[2]*X[3] ]
    found = []
    for prune, allmax in ( ( True, 2000 ), ( True, 0 ), ( False, 0 ) ):
      SR = RED(); SR.options.PRUNE = prune; SR.options.ALLMAX = allmax
      SR.set_monomials( P ); SR.search_reductions( P[:2], LINEARIZE=False )
      found.append( ( len( SR.RedCtr ), SR.exhaustive ) )
    check( found == [ ( 1, True ), ( 0, False ), ( 1, False ) ],
           "reduction constraints: %d by exhaustive search, %d by matching after pruning, %d by matching without pruning" % tuple( f[0] for f in found ) )

    print( "\n=== PRIORITY OF THE MONOMIALS TO LINEARIZE" )
    NX, NC, nodiv, F, point = MODELS["PRIORITY"]
    X, key, DAG = variables( POLY, NX ); P = F( X )
    m02, m24, m123 = [ next( iter( q.coefmon ) ) for q in ( X[0]*X[2], X[2]*X[4], X[1]*X[2]*X[3] ) ]
    SR = environment( RED ); SR.set_monomials( P )
    check( SR.options.LINPRIO == RED.Options.COUNT == RED.Options.PRIORITY_TYPE.COUNT, "LINPRIO is COUNT by default" )
    SR.search_reductions( P[:NC] ); lin = set( SR.ElimMon )
    check( len( SR.RedCtr ) == 2 and lin == { m02, m24 }, "PRIORITY, most reduction constraints first: X0 X2 (in both) and X2 X4 linearized, X1 X2 X3 kept" )
    SR.options.LINPRIO = RED.Options.DEGREE
    SR.search_reductions( P[:NC] ); lin = set( SR.ElimMon )
    check( len( SR.RedCtr ) == 2 and lin == { m123, m02 }, "PRIORITY, highest degree first: X1 X2 X3 and X0 X2 linearized, X2 X4 kept" )

    print( "\n=== SPECIAL CASES" )
    X, key, DAG = variables( POLY, 4 )
    P = [ X[0] + X[1] - 1., X[1] - X[2] + 2. ]
    SR = environment( RED ); SR.set_monomials( P )
    check( SR.search_reductions( P ) == 0 and len( SR.RedCtr ) == 0, "linear model without nonlinear monomial: no reduction constraint (%d)" % len( SR.RedCtr ) )
    P = [ X[0] - X[0], X[1] - X[1] + 1. ]
    SR = environment( RED ); SR.set_monomials( P )
    check( SR.search_reductions( P ) == 0 and len( SR.RedCtr ) == 0 and not SR.interrupted,
           "constraints without a variable: no reduction constraint, nothing to multiply them by" )
    P = [ X[0]*X[1] - X[2], X[0] + X[3] - 1., X[0]*X[3] + X[1]*X[3] ]
    SR = environment( RED ); SR.set_monomials( { 1, 2 }, P ); SR.search_reductions( { 0, 1 }, P )
    check( all( mon.tord <= 1 or mon in P[2].coefmon for r in SR.RedCtr for mon in r.coefmon ),
           "constraint monomial outside the monomial set: no reduction constraint with a monomial outside the set" )
    NX, NC, nodiv, F, point = MODELS["QUAD2"]
    X, key, DAG = variables( POLY, NX ); P = F( X )
    SR = environment( RED ); SR.set_monomials( P )
    n1 = SR.search_reductions( P[:NC] ); c1 = len( SR.RedCtr )
    print( "        second search on the same object ..." ); sys.stdout.flush()
    n2 = SR.search_reductions( P[:NC] ); c2 = len( SR.RedCtr )
    check( n1 == n2 and c1 == c2 > 0, "search repeated on the same object: same result (%d reduction constraints, %d linearized monomials)" % ( c2, n2 ) )
    print( "\n=== OPTIONS" )

  # Options and variants
  A = RED(); B = RED()
  A.options.ORDER = 2; A.options.NODIV = False; A.options.MIPSLV.TIMELIMIT = 5.; A.options.REDTOL = 1e-2; A.options.DISPLEN = 3
  A.options.LINPRIO = RED.Options.DEGREE; A.options.SELECT = RED.Options.MIP; A.options.PRUNE = False; A.options.ALLMAX = 10
  check( B.options.ORDER == 1 and B.options.NODIV and B.options.MIPSLV.TIMELIMIT == 600. and B.options.LINPRIO == RED.Options.COUNT
         and B.options.SELECT == RED.Options.MATCH == RED.Options.SELECT_TYPE.MATCH and B.options.PRUNE and B.options.ALLMAX == 500000 and B.options.FILLMAX == 3.,
         "options of an environment unchanged by those of another" )
  O = RED.Options( A.options ); B.options = O; A.options.reset()
  check( B.options.ORDER == 2 and not B.options.NODIV and B.options.REDTOL == 1e-2 and B.options.DISPLEN == 3
         and B.options.LINPRIO == RED.Options.DEGREE and B.options.SELECT == RED.Options.MIP and not B.options.PRUNE
         and B.options.ALLMAX == 10 and A.options.ORDER == 1 and A.options.NODIV and A.options.LINPRIO == RED.Options.COUNT
         and A.options.SELECT == RED.Options.MATCH and A.options.PRUNE and A.options.ALLMAX == 500000, "options copied, assigned and reset" )
  B.options.MIPSLV = MIPSLV.Options(); B.options.MIPSLV.TIMELIMIT = 7.
  check( B.options.MIPSLV.TIMELIMIT == 7., "MIP solver options assigned from MIPSLV.Options" )

  # Limits of a search. BALANCE has 5 variables and 3 constraints: 15 products at order 1, 60 at order 2
  print( "\n=== LIMITS OF A SEARCH" )
  NX, NC, nodiv, F, point = MODELS["BALANCE (with multiplication)"]
  X, key, DAG = variables( POLY, NX ); P = F( X )
  SR = environment( RED )
  check( SR.options.PRODMAX == 5000000 and SR.options.TIMELIMIT == 600., "PRODMAX is 5000000 and TIMELIMIT 600 s by default" )
  SR.set_monomials( P ); SR.search_reductions( P[:NC], LINEARIZE=False ); n1 = len( SR.RedCtr )
  check( n1 > 0 and SR.order == 1 and not SR.interrupted, "search at order 1: made at order 1, not interrupted (%d reduction constraints)" % n1 )
  res = []
  for prodmax, order in ( ( 0, 2 ), ( 60, 2 ), ( 59, 1 ), ( 15, 1 ), ( 14, 0 ) ):
    SR = environment( RED ); SR.options.ORDER = 2; SR.options.PRODMAX = prodmax
    SR.set_monomials( P ); SR.search_reductions( P[:NC], LINEARIZE=False )
    res.append( SR.order == order and not SR.interrupted and len( SR.RedCtr ) == ( n1 if order else 0 ) )
  check( all( res ), "order 2 with PRODMAX at 0 (no limit), 60, 59, 15 and 14: search at order 2, 2, 1, 1, and none -- "
         "with the reduction constraints of that order" )
  SR = environment( RED ); SR.options.TIMELIMIT = -1.
  SR.set_monomials( P ); nred = SR.search_reductions( P[:NC] )
  check( nred == 0 and SR.interrupted and SR.order == 0 and len( SR.RedCtr ) == 0 and len( SR.ElimMon ) == 0,
         "time limit passed: search stopped, no order completed, no reduction constraint" )
  SR.options.TIMELIMIT = 600.; SR.search_reductions( P[:NC], LINEARIZE=False )
  check( not SR.interrupted and len( SR.RedCtr ) == n1, "the same object with the time limit restored: search made" )

  # A large model: 60 copies of BALANCE in separate variables, 300 variables, 180 constraints and 54000 products.
  # Each copy gives the reduction constraints of one, by the exhaustive search and by the selection by matching
  NCOPY = 60
  X, key, DAG = variables( POLY, NX*NCOPY )
  P = [ p for c in range( NCOPY ) for p in F( X[NX*c:NX*(c+1)] )[:NC] ]
  for allmax in ( 2000, 0 ):
    SR = environment( RED ); SR.options.ALLMAX = allmax; SR.set_monomials( P )
    SR.search_reductions( P, LINEARIZE=False )
    worst = 0.
    for trial in range( 3 ):
      at = dict( zip( key, [ v for c in range( NCOPY ) for v in point( [ random.uniform( 1., 2. ) for i in range( NX ) ] ) ] ) )
      worst = max( [ worst ] + [ abs( r.eval( at ) ) / max( 1., magnitude( r, at ) ) for r in SR.RedCtr ] )
    check( len( SR.RedCtr ) == NCOPY*n1 and SR.exhaustive == ( allmax > 0 ) and not SR.interrupted and worst < 1e-9,
           "%d copies of BALANCE, %d products, %s: %d reduction constraints, %d for each copy, which vanish at feasible "
           "points (worst %.1e)" % ( NCOPY, len( P )*len( X ), "exhaustive search" if allmax else "selection by matching",
                                    len( SR.RedCtr ), n1, worst ) )
  # The elimination of all the products is given up for the selection if it fills in beyond FILLMAX: with FILLMAX
  # below 1, as soon as there is a new monomial to eliminate. The search then returns what the selection does
  res, given = [], []
  for name, ( NXm, NCm, nodivm, Fm, pointm ) in MODELS.items():
    Xm, keym, DAGm = variables( POLY, NXm ); Pm = Fm( Xm )
    found = []
    for allmax, fillmax in ( ( 500000, 3. ), ( 500000, 0.5 ), ( 0, 3. ) ):
      SR = environment( RED, nodivm ); SR.options.ORDER = 2; SR.options.ALLMAX = allmax; SR.options.FILLMAX = fillmax
      SR.set_monomials( Pm ); SR.search_reductions( Pm[:NCm], LINEARIZE=False )
      found.append( ( [ str( r ) for r in SR.RedCtr ], SR.exhaustive, SR.interrupted ) )
    res.append( found[0][1] and found[1][0] == found[2][0] and not found[2][1] and not any( f[2] for f in found ) )
    if not found[1][1]: given.append( name )
  check( all( res ) and len( given ) > 0, "order 2 with FILLMAX at 0.5: the elimination of all the products is given up for the "
         "selection, with its reduction constraints, in %d of %d models" % ( len( given ), len( MODELS ) ) )
  # Orders in turn: the search at order 2 returns the reduction constraints of order 1 first, whatever the selection
  X, key, DAG = variables( POLY, NX ); P = F( X )
  S1 = environment( RED ); S1.set_monomials( P ); S1.search_reductions( P[:NC], LINEARIZE=False )
  res = []
  for allmax in ( 500000, 0 ):
    S2 = environment( RED ); S2.options.ORDER = 2; S2.options.ALLMAX = allmax
    S2.set_monomials( P ); S2.search_reductions( P[:NC], LINEARIZE=False )
    res.append( S2.order == 2 and len( S2.RedCtr ) >= len( S1.RedCtr ) > 0
                and all( str( a ) == str( b ) for a, b in zip( S1.RedCtr, S2.RedCtr ) ) )
  check( all( res ), "BALANCE: the %d reduction constraint(s) of order 1 come first at order 2, with all the products "
         "and with the selection" % len( S1.RedCtr ) )

  NX, NC, nodiv, F, point = MODELS["BALANCE (with division)"]
  X, key, DAG = variables( POLY, NX ); P = F( X )
  SR = environment( RED ); SR.set_monomials( P )
  check( SR.search_reductions( P ) == 0 and len( SR.RedCtr ) == 0 and len( SR.ElimMon ) == 0 and not SR.mip_failed,
         "BALANCE without division: no reduction constraint" )
  # Variables excluded from the dividers. Two streams, FA x1 + FA x2 = FA and FB y1 + FB y2 = FB:
  # division by FA gives x1 + x2 = 1, which does not hold at the feasible points with FA = 0. With
  # FA in NODIVVAR only y1 + y2 = 1 is returned, whatever the selection of the products
  X, key, DAG3 = variables( POLY, 6 ); FA, FB, x1, x2, y1, y2 = X
  P = [ x1*FA + x2*FA - FA, y1*FB + y2*FB - FB ]
  at0 = dict( zip( key, [ 0., 2., 0.3, 0.3, 0.4, 0.6 ] ) ) # feasible, with FA = 0 and x1 + x2 different from 1
  check( max( abs( p.eval( at0 ) ) for p in P ) < 1e-12, "STREAMS: the point with FA = 0 and x1 + x2 = 0.6 is feasible" )
  for sel in [ "exhaustive search", "matching" ] + ( [ "MIP" ] if havemip else [] ):
    res = {}
    for name, excl in ( ( "none", [] ), ( "FA", [ key[0] ] ), ( "FA, FB", ( key[0], key[1] ) ), ( "x1", { key[2] } ) ):
      SR = environment( RED, False ); SR.options.NODIVVAR = excl
      if sel != "exhaustive search": SR.options.ALLMAX = 0
      if sel == "MIP": SR.options.SELECT = RED.Options.MIP
      SR.set_monomials( P ); SR.search_reductions( P, LINEARIZE=False )
      res[name] = ( len( SR.RedCtr ), max( [ 0. ] + [ abs( r.eval( at0 ) ) for r in SR.RedCtr ] ), len( SR.options.NODIVVAR ), SR.mip_failed )
    check( not any( r[3] for r in res.values() ) and [ res[n][2] for n in ( "none", "FA", "FA, FB", "x1" ) ] == [ 0, 1, 2, 1 ]
           and res["none"][0] == res["x1"][0] == 2 and res["none"][1] > 0.1 and res["FA"][0] == 1 and res["FA"][1] < 1e-12
           and res["FA, FB"][0] == 0,
           "STREAMS, %s: 2 reduction constraints with divisions, one violated by %.2g where FA = 0; with FA in NODIVVAR, "
           "%d that holds there (%.1e); none with FA and FB" % ( sel, res["none"][1], res["FA"][0], res["FA"][1] ) )
  SR = environment( RED, False ); SR.options.ORDER = 2; SR.options.NODIVVAR = [ key[0] ]
  SR.set_monomials( P ); SR.search_reductions( P, LINEARIZE=False )
  check( len( SR.RedCtr ) >= 1 and max( abs( r.eval( at0 ) ) for r in SR.RedCtr ) < 1e-12 and "Excluded from Dividers" in str( SR ),
         "STREAMS, order 2 with FA in NODIVVAR: %d reduction constraint(s), which hold where FA = 0" % len( SR.RedCtr ) )
  A = RED(); A.options.NODIVVAR = key[:2]; O = RED.Options( A.options ); B = RED(); B.options = O; A.options.reset()
  check( len( RED().options.NODIVVAR ) == 0 and len( O.NODIVVAR ) == len( B.options.NODIVVAR ) == 2 and len( A.options.NODIVVAR ) == 0,
         "NODIVVAR: empty by default, copied and assigned with the options, emptied by reset" )
  # an excluded variable is still used as a multiplier
  NX, NC, nodiv, F, point = MODELS["BALANCE (with multiplication)"]
  X, key, DAG4 = variables( POLY, NX ); P = F( X )
  SR = environment( RED, False ); SR.options.NODIVVAR = key; SR.set_monomials( P ); n1 = SR.search_reductions( P, LINEARIZE=False )
  SR = environment( RED, True ); SR.set_monomials( P ); n2 = SR.search_reductions( P, LINEARIZE=False )
  check( n1 == n2 > 0, "BALANCE with every variable in NODIVVAR: same %d reduction constraint(s) as without division" % n1 )

  # Parameters. A stream FT x1 = F1, FT x2 = F2 with x1 + a x2 = 1: with a as a variable, the
  # product by FT holds the new monomial FT a x2 and there is no reduction constraint; with a as a
  # parameter, FT x1 + a FT x2 = FT is one, for all the values of a
  X, key, DAG5 = variables( POLY, 6 ); FT, F1, F2, x1, x2, a = X
  P = [ x1*FT - F1, x2*FT - F2, x1 + a*x2 - 1. ]
  def stream_point( u, av ):
    ft, x2v = u[0], u[1]/3.; x1v = 1. - av*x2v
    return [ ft, x1v*ft, x2v*ft, x1v, x2v, av ]
  SR = environment( RED ); SR.set_monomials( P ); n0 = SR.search_reductions( P )
  SR = environment( RED ); SR.set_parameter( [ key[5] ] ); SR.set_monomials( P ); nlin = SR.search_reductions( P )
  red, lin = SR.RedCtr, SR.ElimMon
  random.seed( 11 ); feas = worst = 0.
  for av in ( 0.5, 2., -1., 0. ):
    for t in range( 10 ):
      at = dict( zip( key, stream_point( [ random.uniform( 1., 2. ) for i in range(2) ], av ) ) )
      feas = max( [ feas ] + [ abs( q.eval( at ) ) for q in P ] )
      worst = max( [ worst ] + [ abs( r.eval( at ) ) for r in red ] )
  check( n0 == 0 and len( red ) == 1 and feas < 1e-12 and worst < 1e-12 and len( SR.SetPar ) == 1 and "1 Parameter" in str( SR )
         and any( len( mon.expr ) == 3 for mon in red[0].coefmon ),
         "STREAM with the coefficient a: no reduction constraint with a as a variable; with a as a parameter, 1 with a parametric "
         "coefficient, which vanishes at feasible points for 4 values of a (%.1e)" % worst )
  check( nlin == 1 and [ str( m ) for m in lin ] == [ str( m ) for m in ( x1*FT ).coefmon ] and SR.UsedCtr == { 2 },
         "STREAM: the monomial linearized is FT x1; FT x2, whose coefficient holds the parameter, is not" )
  SR.set_parameter(); SR.set_monomials( P )
  check( len( SR.SetPar ) == 0 and SR.search_reductions( P ) == 0 and len( SR.RedCtr ) == 0, "STREAM: set_parameter without argument removes the parameters" )
  # terms cancel only if they hold the same parameters
  x, y, z, w, pp = X[:5]
  nB = {}
  for name, Q in ( ( "same", [ pp*x + y - 1., y + w - 2., x*z + w*z ] ), ( "different", [ pp*x + y - 1., pp*y + w - 2., x*z + w*z ] ) ):
    SR = environment( RED ); SR.set_parameter( { key[4] } ); SR.set_monomials( Q ); nB[name] = SR.search_reductions( Q[:2], LINEARIZE=False )
  check( nB == { "same": 1, "different": 0 }, "the new monomial y z cancels between two products; y z and p y z do not cancel" )
  # division: a parameter is not a divider, and stays in the coefficients of the quotient
  Q = [ a*x1*FT + x2*FT - FT ]
  SR = environment( RED, False ); SR.set_parameter( [ key[5] ] ); SR.set_monomials( Q ); nd = SR.search_reductions( Q, LINEARIZE=False )
  at = dict( zip( key, [ 1.7, 0., 0., 0.4, 0.2, 2. ] ) ) # a x1 + x2 = 1
  check( nd == 1 and abs( Q[0].eval( at ) ) < 1e-12 and abs( SR.RedCtr[0].eval( at ) ) < 1e-12 and max( mon.tord for mon in SR.RedCtr[0].coefmon ) == 2,
         "division by FT with a parametric coefficient: reduction constraint a x1 + x2 = 1" )
  # pruning: a constraint with parameters is not pruned and does not prune the others
  X4 = X[:4]; pq = X[4]
  Q = [ X4[0] + pq*X4[1] + X4[2] - 1., X4[1] + X4[3] - 2., sum( ( X4[i]*X4[j] for i in range(4) for j in range(i,4) ), POLY( 0. ) ) ]
  def lin_point( u, pv ): return [ 1. - pv*u[0] - u[1], u[0], u[1], 2. - u[0], pv, 0. ]
  nP = {}
  for order in ( 1, 2 ):
    for name, prune, allmax in ( ( "exhaustive", True, 2000 ), ( "no pruning", False, 2000 ), ( "selection", True, 0 ), ( "selection, no pruning", False, 0 ) ):
      SR = environment( RED ); SR.options.ORDER = order; SR.options.PRUNE = prune; SR.options.ALLMAX = allmax
      SR.set_parameter( [ key[4] ] ); SR.set_monomials( Q ); n = SR.search_reductions( Q[:2], LINEARIZE=False )
      random.seed( 5 ); worst = 0.
      for pv in ( 0.5, -2., 3. ):
        for t in range( 5 ):
          at = dict( zip( key, lin_point( [ random.uniform( 1., 2. ) for i in range(2) ], pv ) ) )
          worst = max( [ worst ] + [ abs( r.eval( at ) ) / max( 1., magnitude( r, at ) ) for r in SR.RedCtr ] )
      nP[order,name] = ( n, worst < 1e-9 )
  check( all( ok for n, ok in nP.values() ) and len( { n for n, ok in nP.values() } ) == 1 and nP[1,"exhaustive"][0] > 0,
         "two linear constraints, one with a parametric coefficient, orders 1 and 2: %d reduction constraints with and without "
         "pruning, exhaustive search or selection, which vanish at feasible points for 3 values of the parameter" % nP[1,"exhaustive"][0] )

  NX, NC, nodiv, F, point = MODELS["QUAD2"]
  X, key, DAG2 = variables( POLY, NX + 1 ); P = F( X )
  SR = environment( RED ); SR.set_monomials( P )
  nctr = SR.search_reductions( P[:NC], LINEARIZE=False )
  SRP = environment( RED ); SRP.set_parameter( [ key[NX] ] ); SRP.set_monomials( P )
  check( SRP.search_reductions( P[:NC], LINEARIZE=False ) == nctr and [ str( r ) for r in SRP.RedCtr ] == [ str( r ) for r in SR.RedCtr ],
         "QUAD2 with a parameter that is in no polynomial: same %d reduction constraints" % nctr )
  check( nctr == len( SR.RedCtr ) == counts[RED.__name__,"QUAD2"][0] and len( SR.ElimMon ) == 0,
         "QUAD2 without linearization: %d reduction constraints returned" % nctr )
  SR = environment( RED ); SR.set_monomials( { 0, 1, 2, 3, 4 }, P )
  SR.search_reductions( { 0, 3 }, P, LINEARIZE=False )
  check( 0 < len( SR.RedCtr ) < nctr, "QUAD2 with 2 of the 4 constraints, given by their positions: %d reduction constraints" % len( SR.RedCtr ) )
  check( refused( lambda: SR.search_reductions( { 9 }, P ), IndexError ), "position out of range refused" )
  SR.release_mip()
  missing = [ s for s in ( MIPSLV.GUROBI, MIPSLV.CPLEX, MIPSLV.HIGHS ) if not MIPSLV.available( s ) ]
  if missing:
    SR = environment( RED ); SR.options.MIPSLV.SOLVER = missing[0]; SR.set_monomials( P )
    SR.options.SELECT = RED.Options.MIP; SR.options.ALLMAX = 0
    check( refused( lambda: SR.search_reductions( P[:NC] ), disp=True ) and len( SR.RedCtr ) == 0,
           missing[0].name + " not in this build: refused with the selection by MIP, no reduction constraint" )
    SR.options.SELECT = RED.Options.MATCH
    check( SR.search_reductions( P[:NC] ) > 0 and not SR.mip_failed, "the same solver setting is ignored with the selection by matching" )

check( all( counts["SRed",n] == counts["FFRed",n] for n in MODELS ), "same numbers with indexed and DAG variables" )

print( "\n=== MINLPREF" )
check( type( canon.MINLPREF().options.SRED ) is canon.FFRed.Options, "the options SRED of MINLPREF are FFRed.Options" )

print( "\n%d check(s) failed" % nfail if nfail else "\nall checks passed" )
sys.exit( nfail )
