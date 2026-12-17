# Tests for the Python binding of mc::MINLGO: global search on small models with known optima,
# for each strategy (NCVX, PWREF, FSBB, RSBB), with the NLP and MIP solvers selected at run time.
#  - status SUCCESSFUL, incumbent feasible, incumbent value and best bound on either side of the
#    global optimum f*, gap within the convergence tolerances
#  - NCVX (which needs GUROBI) refused with another MIP solver; calls out of order refused
#  - a model that holds an FFDAGEXT operation, as it was given or after the elimination of
#    variables (REDUCE): solved by FSBB; a valid bound from PWREF, whose gap may stay open
#  - statistics and time limit of one solve, not of the earlier solves of the same object
#  - infeasible model, model with a parameter, maximization, mixed-integer model, linear and mixed-integer linear
#    models, also given through an FFDAGEXT operation
#  - PWREF on a pooling problem whose local solutions violate the bounds slightly (relative
#    feasibility test), and with the refinement options
#  - options: defaults by strategy, copies, option file, solver selection
#
# Usage: python3 check_MINLGO.py [GUROBI|CPLEX|HIGHS] [NCVX|PWREF|FSBB|RSBB]
#                                [IPOPT linear solver, e.g. MUMPS]
# (default: first MIP solver in this build, all the strategies it can run)
# The MC++ module is imported as pymcpp, or pymc if pymcpp is not found.
# Exits with the number of failed checks, or 77 if the MIP solver is not in this build.

import math, os, sys, tempfile, time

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

MINLGO = canon.MINLGO
NLPSLV = canon.NLPSLV
MIPSLV = canon.MIPSLV
OPT    = MINLGO.Options
nfail  = 0

def check( ok, what ):
  global nfail
  print( "  ok    " if ok else "  FAIL  ", what )
  nfail += not ok

def refused( f, disp=False ):
  # MINLGO exceptions, and those of the solvers it calls, are raised as RuntimeError
  try:
    f()
  except RuntimeError as e:
    if disp: print( "        ", e )
    return True
  return False

STRATEGIES = { "NCVX": OPT.NCVX, "PWREF": OPT.PWREF, "FSBB": OPT.FSBB, "RSBB": OPT.RSBB }
LINSOLVERS = ( "MA27", "MA57", "MA77", "MA86", "MA97", "PARDISO", "WSMP", "MUMPS", "PARDISOMKL", "SPRAL" )
solver, only, linmeth = None, None, None
for a in sys.argv[1:]:
  if a in ( "GUROBI", "CPLEX", "HIGHS" ): solver = getattr( MIPSLV, a )
  elif a in STRATEGIES: only = a
  elif a in LINSOLVERS: linmeth = a
  else: sys.exit( "Unknown argument " + a )
if solver is None:
  for s in ( MIPSLV.GUROBI, MIPSLV.CPLEX, MIPSLV.HIGHS ):
    if MIPSLV.available( s ): solver = s; break
if solver is None or not MIPSLV.available( solver ):
  print( "MIP solver not in this build" )
  sys.exit( 77 )

def setopt( M, strategy ):
  O = M.options
  O.reset( strategy )
  O.set_mip_solver( solver )
  O.DISPLEVEL = 0
  O.CVATOL = O.CVRTOL = 1e-4
  O.TIMELIMIT = 120.; O.PRETIMELIMIT = 60.
  O.MINLPSLV.DISPLEVEL = O.MINLPSLV.NLPSLV.DISPLEVEL = O.MINLPSLV.MIPSLV.DISPLEVEL = 0
  O.MINLPBND.DISPLEVEL = O.MINLPPRE.DISPLEVEL = 0
  O.MINLPBND.MIPSLV.DISPLEVEL = O.MINLPPRE.MIPSLV.DISPLEVEL = 0
  if linmeth is not None and NLPSLV.available( NLPSLV.IPOPT ):
    O.MINLPSLV.NLPSLV.IPOPT.LINMETH = getattr( O.MINLPSLV.NLPSLV.IPOPT, linmeth )

# Models: name -> ( build( M ), sense (1: min; -1: max), f*, objective at x, violation at x, parameter values )

def build_hs071( M ):
  DAG = pymc.FFGraph()
  P = [ pymc.FFVar( DAG, "P" + str(i) ) for i in range(4) ]
  M.set_dag( DAG )
  M.set_decision( P, 1., 5., 0 )
  M.set_objective( M.MIN, (P[0]*P[3])*(P[0]+P[1]+P[2])+P[2] )
  M.add_constraint( M.GE, (P[0]*P[3])*P[1]*P[2]-25 )
  M.add_constraint( M.EQ, pymc.sqr(P[0])+pymc.sqr(P[1])+pymc.sqr(P[2])+pymc.sqr(P[3])-40 )

def build_qlin( M ):
  DAG = pymc.FFGraph()
  x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" )
  M.set_dag( DAG )
  M.add_decision( [x,y], -1., 2., 0 )
  M.set_objective( M.MIN, pymc.pow(x,4) - y )
  M.add_constraint( M.LE, pymc.pow(x,4)*y - 1 )

def build_maxbil( M ):
  # x* = (6, 2/3); (1, 4) is another local solution
  DAG = pymc.FFGraph()
  x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" )
  M.set_dag( DAG )
  M.add_decision( [x], 0., 6., 0 ); M.add_decision( [y], 0., 4., 0 )
  M.set_objective( M.MAX, x + y )
  M.add_constraint( M.LE, x*y - 4 )

def fint( x, n ):
  return (x-1.5)**2 + (n-1.6)**2 - 0.5*x*n + math.exp(0.3*x)

def build_mixint( M ):
  # n integer in [0,3]; the optimum is computed by enumeration
  DAG = pymc.FFGraph()
  x = pymc.FFVar( DAG, "x" ); n = pymc.FFVar( DAG, "n" )
  M.set_dag( DAG )
  M.add_decision( [x], 0., 4., 0 ); M.add_decision( [n], 0., 3., 1 )
  M.set_objective( M.MIN, pymc.sqr(x-1.5) + pymc.sqr(n-1.6) - 0.5*x*n + pymc.exp(0.3*x) )
  M.add_constraint( M.LE, x + n - 4.5 )

def build_lp( M, wrap=False ):
  # max x + 2y s.t. x + y <= 5, y - x <= 2 on [0,4]^2, at (1.5, 3.5); with wrap, the three functions in one
  # FFDAGEXT operation
  DAG = pymc.FFGraph()
  x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" )
  M.set_dag( DAG )
  M.add_decision( [x,y], 0., 4., 0 )
  F = [ x + 2.*y, x + y - 5., y - x - 2. ]
  if wrap: F = pymc.FFDAGEXT()( [x,y], pymc.DAGEXT( DAG, [x,y], F ) )
  M.set_objective( M.MAX, F[0] )
  M.add_constraint( M.LE, F[1] ); M.add_constraint( M.LE, F[2] )

def build_milp( M ):
  # min x - 2n s.t. x + n <= 4.5, x in [0.5,4], n integer in [0,3], at (0.5, 3)
  DAG = pymc.FFGraph()
  x = pymc.FFVar( DAG, "x" ); n = pymc.FFVar( DAG, "n" )
  M.set_dag( DAG )
  M.add_decision( [x], 0.5, 4., 0 ); M.add_decision( [n], 0., 3., 1 )
  M.set_objective( M.MIN, x - 2.*n )
  M.add_constraint( M.LE, x + n - 4.5 )

def build_param( M ):
  # p = 1: min (x-p)^2 + y s.t. x*y >= 1, i.e. min (x-1)^2 + 1/x
  DAG = pymc.FFGraph()
  x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" ); p = pymc.FFVar( DAG, "p" )
  M.set_dag( DAG )
  M.add_decision( [x], 0.5, 2., 0 ); M.add_decision( [y], 0.5, 4., 0 ); M.add_parameter( [p] )
  M.set_objective( M.MIN, pymc.sqr(x-p) + y )
  M.add_constraint( M.GE, x*y - 1 )

def build_haverly( M, costA, xmax ):
  # Pooling problems. Haverly 2: the local solver returns the optimum -600 with bounds violated
  # by about 1.5e-5, beyond FEASTOL = 1e-5 but within the relative tolerance FEASREL. Haverly 3:
  # with the multilinear elimination of RSBB, p = (3A+B)/(Px+Py) where Px+Py can vanish
  DAG = pymc.FFGraph()
  A, B, Cx, Cy, Px, Py, x, y, p = [ pymc.FFVar( DAG, n ) for n in "A B Cx Cy Px Py x y p".split() ]
  M.set_dag( DAG )
  M.add_decision( [A,B,Cx,Cy,Px,Py], 0., 800., 0 )
  M.add_decision( [x], 0., xmax, 0 ); M.add_decision( [y], 0., 200., 0 ); M.add_decision( [p], 1., 3., 0 )
  M.set_objective( M.MIN, costA*A + 16.*B + 10.*(Cx+Cy) - 9.*x - 15.*y )
  M.add_constraint( M.EQ, Px + Py - A - B )
  M.add_constraint( M.EQ, x - Px - Cx )
  M.add_constraint( M.EQ, y - Py - Cy )
  M.add_constraint( M.EQ, p*(Px+Py) - 3.*A - B )
  M.add_constraint( M.LE, p*Px + 2.*Cx - 2.5*x )
  M.add_constraint( M.LE, p*Py + 2.*Cy - 1.5*y )

def build_haverly2( M ): build_haverly( M, 6., 600. )
def build_haverly3( M ): build_haverly( M, 13., 100. )

def viol_haverly( v, xmax ):
  A, B, Cx, Cy, Px, Py, x, y, p = v
  lb = [ 0. ]*8 + [ 1. ]; ub = [ 800. ]*6 + [ xmax, 200., 3. ]
  return max( [ max( l-w, w-u ) for w, l, u in zip( v, lb, ub ) ]
              + [ abs( Px+Py-A-B ), abs( x-Px-Cx ), abs( y-Py-Cy ), abs( p*(Px+Py)-3.*A-B ), p*Px+2.*Cx-2.5*x, p*Py+2.*Cy-1.5*y ] )

fintstar = min( fint( 1e-4*k, n ) for n in range(4) for k in range(40001) if 1e-4*k + n <= 4.5 )
fparstar = min( (0.5+1e-5*k-1.)**2 + 1./(0.5+1e-5*k) for k in range(150001) )

MODELS = {
  "HS071":  ( build_hs071, 1., 17.014017289,
              lambda p: p[0]*p[3]*(p[0]+p[1]+p[2])+p[2],
              lambda p: max( 25.-p[0]*p[1]*p[2]*p[3], abs( sum( v*v for v in p ) - 40. ) ), [] ),
  "QLIN":   ( build_qlin, 1., -2., lambda p: p[0]**4 - p[1], lambda p: p[0]**4*p[1] - 1., [] ),
  "MAXBIL": ( build_maxbil, -1., 6.+4./6., lambda p: p[0]+p[1], lambda p: p[0]*p[1] - 4., [] ),
  "MIXINT": ( build_mixint, 1., fintstar, lambda p: fint( p[0], p[1] ),
              lambda p: max( p[0]+p[1]-4.5, abs( p[1]-round(p[1]) ) ), [] ),
  "PARAM":  ( build_param, 1., fparstar, lambda p: (p[0]-1.)**2 + p[1], lambda p: 1.-p[0]*p[1], [ 1. ] ),
  # linear models: the local solver solves them with the MIP solver alone, and the NLP solver tests the points and
  # runs the local searches of the global search all the same
  "LP":     ( build_lp, -1., 8.5, lambda p: p[0]+2.*p[1], lambda p: max( p[0]+p[1]-5., p[1]-p[0]-2. ), [] ),
  "MILP":   ( build_milp, 1., -5.5, lambda p: p[0]-2.*p[1], lambda p: max( p[0]+p[1]-4.5, abs( p[1]-round(p[1]) ) ), [] ),
  "LPEXT":  ( lambda M: build_lp( M, True ), -1., 8.5, lambda p: p[0]+2.*p[1], lambda p: max( p[0]+p[1]-5., p[1]-p[0]-2. ), [] ),
}
# Models for some strategies only
EXTRA = {
  "HAVERLY2": ( build_haverly2, 1., -600., lambda v: 6.*v[0] + 16.*v[1] + 10.*(v[2]+v[3]) - 9.*v[6] - 15.*v[7],
                lambda v: viol_haverly( v, 600. ), [] ),
  "HAVERLY3": ( build_haverly3, 1., -400., lambda v: 13.*v[0] + 16.*v[1] + 10.*(v[2]+v[3]) - 9.*v[6] - 15.*v[7],
                lambda v: viol_haverly( v, 100. ), [] ),
}

def solve( name, strategy, tune=None, tag="" ):
  build, sense, fstar, fobj, viol, par = MODELS[name] if name in MODELS else EXTRA[name]
  what = "%s, %s%s" % ( name, strategy, tag )
  try:
    M = MINLGO(); build( M ); setopt( M, STRATEGIES[strategy] )
    if tune: tune( M )
    M.setup()
    pre = M.presolve( par=par )
    if pre != MINLGO.SUCCESSFUL:
      check( False, "%s: presolve status %s" % ( what, pre ) ); return None
    stat = M.optimize()
    finc, fbnd, x = M.incumbent_value, M.best_bound, list( M.incumbent.x )
    tol = 1e-5 * ( 1. + abs( fstar ) )
    gap = 1.5 * max( M.options.CVATOL, M.options.CVRTOL * abs( fstar ) )
    feas = len( x ) > 0 and viol( x ) <= 1e-4 and abs( fobj( x ) - finc ) <= 10.*tol
    check( stat == MINLGO.SUCCESSFUL and M.status == MINLGO.SUCCESSFUL and feas
           and sense * ( finc - fstar ) >= -10.*tol and sense * ( fbnd - fstar ) <= tol and sense * ( finc - fbnd ) <= gap,
           "%s: status %s, incumbent %.8g, bound %.8g, f* = %.8g, incumbent %s"
           % ( what, stat, finc, fbnd, fstar, "feasible" if feas else "NOT feasible or absent" ) )
    return M
  except RuntimeError as e:
    check( False, "%s: exception %s" % ( what, e ) )
  return None

def optfile( text ):
  f = tempfile.NamedTemporaryFile( "w", suffix=".opt", delete=False )
  f.write( text ); f.close()
  return f.name

def main():
  print( "MIP solver:", solver, " NLP solver:", NLPSLV.Options().SOLVER )

  print( "\n=== GLOBAL SEARCH" )
  for strategy in STRATEGIES:
    if only is not None and only != strategy: continue
    if strategy == "NCVX" and solver != MIPSLV.GUROBI: continue  # refusal checked below
    for name in MODELS: solve( name, strategy )

  print( "\n=== VARIANTS AND RESULTS" )
  if only in ( None, "PWREF" ):
    def presolve2( M ): M.options.PRESOLVE = 2
    M = solve( "HS071", "PWREF", presolve2, " with PRESOLVE = 2" )
    if M is not None:
      X = M.variable_bounds; x = list( M.incumbent.x )
      check( len( X ) == 4 and len( x ) == 4 and M.stats.walltime_all > 0. and M.stats.walltime_all >= M.stats.walltime_preproc
             and "TOTAL" in str( M.stats ) and "PWREF" in str( M ),
             "variable bounds after presolve, incumbent point, statistics and display" )
    # NLP solver of the local search, selected with set_nlp_solver: every one in this build that takes constraints
    for s in NLPSLV.available_solvers():
      if s == NLPSLV.TORCH: continue
      def nlp( M ): M.options.set_nlp_solver( s )
      solve( "HS071", "PWREF", nlp, " with set_nlp_solver( %s )" % s.name )
    def box( M ): M.options.MINLPBND.OBBTMAX = 0
    solve( "HS071", "FSBB", box, " without bound tightening in the nodes" )
    # Presolve in a smaller box, from an initial point
    M = MINLGO(); build_hs071( M ); setopt( M, OPT.PWREF ); M.setup()
    I = pymc.Interval
    pre = M.presolve( X=[ I(1.,2.), I(4.,5.), I(3.,5.), I(1.,2.) ], ini=[ 1., 4.7, 3.8, 1.4 ] )
    stat = M.optimize() if pre == MINLGO.SUCCESSFUL else pre
    check( stat == MINLGO.SUCCESSFUL and abs( M.incumbent_value - 17.014017289 ) <= 1e-4,
           "HS071, PWREF in a box around x* from an initial point: incumbent %.8g" % M.incumbent_value )
    wrong = False
    try: M.presolve( X=[ I(1.,2.) ] )
    except ValueError: wrong = True
    check( wrong, "box of the wrong size refused (ValueError)" )
    # Limit on the relaxations (MAXITER): 1 stops the search after the first one, not converged; 0 is no limit
    M = MINLGO(); build_hs071( M ); setopt( M, OPT.PWREF ); M.options.MAXITER = 1; M.setup()
    pre = M.presolve()
    stat = M.optimize() if pre == MINLGO.SUCCESSFUL else pre
    check( stat == MINLGO.INTERRUPTED and M.status == MINLGO.INTERRUPTED and len( M.incumbent.x ) == 4
           and M.best_bound < M.incumbent_value - 1e-3,
           "HS071, PWREF with MAXITER = 1: status INTERRUPTED with an incumbent, bound %.6g" % M.best_bound )
    check( M.iterations == 1 and M.nodes == 0, "and its counters: %d iteration, %d node" % ( M.iterations, M.nodes ) )
    M = MINLGO(); build_hs071( M ); setopt( M, OPT.PWREF ); M.options.MAXITER = 0; M.setup()
    pre = M.presolve()
    stat = M.optimize() if pre == MINLGO.SUCCESSFUL else pre
    check( stat == MINLGO.SUCCESSFUL and M.iterations >= 2 and M.nodes == 0 and abs( M.best_bound - 17.014017289 ) <= 5e-3,
           "HS071, PWREF with MAXITER = 0, no limit: status %s after %d relaxations, bound %.6g" % ( stat, M.iterations, M.best_bound ) )
    # Refinement options, and the pooling problem
    def obbtmip( M ): M.options.BKPTINC = False; M.options.MINLPBND.OBBTCONT = False
    solve( "HS071", "PWREF", obbtmip, " without BKPTINC, bound tightening on the relaxation with partitions" )
    def delta( M ): M.options.MINLPBND.BKPTDELTA = 10.; M.options.MINLPBND.BKPTVARS = M.options.MINLPBND.MODELVARS
    solve( "HS071", "PWREF", delta, " with BKPTDELTA = 10, BKPTVARS = MODELVARS" )
    def it20( M ): M.options.MAXITER = 20
    M = solve( "HAVERLY2", "PWREF", it20 )
    check( M is not None and 1 <= M.iterations <= 20 and M.nodes == 0,
           "and its counters: relaxations solved %s, nodes %s" % ( ( M.iterations, M.nodes ) if M is not None else ( "-", "-" ) ) )
  if only in ( None, "NCVX" ) and solver == MIPSLV.GUROBI:
    # With NCVX, MAXITER = 0 is taken as 1: its single relaxation
    def it0( M ): M.options.MAXITER = 0
    M = solve( "HS071", "NCVX", it0, " with MAXITER = 0" )
    check( M is not None and M.iterations == 1 and M.nodes == 0,
           "and its counters: relaxations solved %s, nodes %s" % ( ( M.iterations, M.nodes ) if M is not None else ( "-", "-" ) ) )
  if only in ( None, "FSBB" ):
    # Strong branching in the first levels of the tree: on every variable; at every depth on two variables at most,
    # with no bound tightening in the children bounded; on 2 threads. The children bounded are counted apart. Among
    # all the variables (BCHVAR = RGREL): with the violation scores, a node may keep a single candidate, which strong
    # branching does not bound -- with GUROBI, HS071 then has no child bounded
    def strong( M ): M.options.STGBCHDEPTH = 3; M.options.BCHVAR = OPT.RGREL
    def strong2( M ): M.options.STGBCHDEPTH = 100; M.options.STGBCHVMAX = 2; M.options.STGBCHDRMAX = 0; M.options.BCHVAR = OPT.RGREL
    def strongthr( M ): M.options.STGBCHDEPTH = 3; M.options.SBBTHREADS = 2; M.options.BCHVAR = OPT.RGREL
    M0 = solve( "HS071", "FSBB" )
    def asread( M ): M.options.REFORM = -1
    solve( "HS071", "FSBB", asread, " with REFORM = -1, the model as it is read" )
    solve( "HAVERLY2", "FSBB", asread, " with REFORM = -1, the model as it is read" )
    M = solve( "HS071", "FSBB", strong, " with strong branching" )
    check( M is not None and M0 is not None and M0.probes == 0 and M.probes > 0 and M.probes % 2 == 0 and M.nodes > 1,
           "and its counters: nodes explored %s, children bounded %s (none without strong branching)"
           % ( ( M.nodes, M.probes ) if M is not None else ( "-", "-" ) ) )
    solve( "HS071", "FSBB", strong2, " with strong branching at every depth on 2 variables, no bound tightening" )
    solve( "HAVERLY2", "FSBB", strong, " with strong branching" )
    solve( "HS071", "FSBB", strongthr, " with strong branching on 2 threads" )
    # Branching variables from the violation scores: shares by width, in equal parts, on 2 threads, with strong
    # branching on the best two
    def viol( M ): M.options.BCHVAR = OPT.VIOL
    def violuni( M ): M.options.BCHVAR = OPT.VIOL; M.options.BCHVIOLSPLIT = OPT.UNIFORM
    def violthr( M ): M.options.BCHVAR = OPT.VIOL; M.options.SBBTHREADS = 2
    def violstg( M ): M.options.BCHVAR = OPT.VIOL; M.options.STGBCHDEPTH = 3; M.options.STGBCHVMAX = 2
    def rgrel( M ): M.options.BCHVAR = OPT.RGREL
    solve( "HS071", "FSBB", viol, " with BCHVAR = VIOL" )
    solve( "HS071", "FSBB", rgrel, " with BCHVAR = RGREL" )
    solve( "HS071", "FSBB", violuni, " with BCHVAR = VIOL, BCHVIOLSPLIT = UNIFORM" )
    solve( "HAVERLY2", "FSBB", violthr, " with BCHVAR = VIOL on 2 threads" )
    solve( "HS071", "FSBB", violstg, " with BCHVAR = VIOL, strong branching on 2 variables" )
    # Reliability branching: reliability 4 on 8 candidates; reliability 1, product scores; with the violation
    # scores; on 2 threads
    def reliab( M ): M.options.BCHRELIAB = 4; M.options.STGBCHVMAX = 8
    def reliabprod( M ): M.options.BCHRELIAB = 1; M.options.BCHSCORE = OPT.PRODUCT
    def reliabviol( M ): M.options.BCHRELIAB = 4; M.options.BCHVAR = OPT.VIOL
    def reliabthr( M ): M.options.BCHRELIAB = 4; M.options.SBBTHREADS = 2
    solve( "HS071", "FSBB", reliab, " with reliability branching" )
    solve( "HAVERLY2", "FSBB", reliabprod, " with reliability branching, product scores" )
    solve( "HS071", "FSBB", reliabviol, " with reliability branching, BCHVAR = VIOL" )
    solve( "HAVERLY2", "FSBB", reliabthr, " with reliability branching on 2 threads" )
    # min -x6*x7 s.t. x0+...+x7 = 10 on [0,10]^8, without presolve nor bound tightening: x0 to x5 are in no
    # nonlinear operation, and BCHVAR = VIOL needs fewer nodes than the widest variable
    nodes = []
    for bv in ( OPT.RGREL, OPT.VIOL ):
      M = MINLGO(); DAG = pymc.FFGraph(); X = [ pymc.FFVar( DAG, "x%d" % i ) for i in range( 8 ) ]
      M.set_dag( DAG ); M.add_decision( X, 0., 10., 0 )
      M.set_objective( M.MIN, -X[6]*X[7] ); S8 = X[0]
      for x in X[1:]: S8 = S8 + x
      M.add_constraint( M.EQ, S8 - 10. )
      setopt( M, OPT.FSBB ); M.options.PRESOLVE = 0; M.options.MINLPBND.OBBTMAX = 0; M.options.BCHVAR = bv
      M.setup(); pre = M.presolve(); stat = M.optimize() if pre == MINLGO.SUCCESSFUL else pre
      nodes.append( ( stat, M.nodes, M.incumbent_value, M.best_bound ) )
    check( all( n[0] == MINLGO.SUCCESSFUL and abs( n[2] + 25. ) < 1e-6 and n[3] <= -25. + 1e-6 for n in nodes ) and nodes[1][1] < nodes[0][1],
           "-x6*x7 with 6 linear variables, FSBB: %d nodes with BCHVAR = RGREL, %d with BCHVAR = VIOL; optimum -25 and bound valid with both"
           % ( nodes[0][1], nodes[1][1] ) )
    # Integer variables in no nonlinear operation: min -x7*x8 + 0.5*b + 0.3*c s.t. x1+...+x8 = 10 + 2*b, x1 + x2 >= 1 - c,
    # b and c binary first; optimum -35.2 with b = c = 1 whichever integer variables are branched on (BCHINT)
    res = []
    for bi in ( OPT.ALL, OPT.TIED, OPT.NLIN ):
      M = MINLGO(); DAG = pymc.FFGraph(); X = [ pymc.FFVar( DAG, "x%d" % i ) for i in range( 10 ) ]
      M.set_dag( DAG ); M.add_decision( X[:2], 0., 1., 1 ); M.add_decision( X[2:], 0., 10., 0 )
      M.set_objective( M.MIN, -X[8]*X[9] + 0.5*X[0] + 0.3*X[1] ); S8 = X[2]
      for x in X[3:]: S8 = S8 + x
      M.add_constraint( M.EQ, S8 - 10. - 2.*X[0] )
      M.add_constraint( M.GE, X[2] + X[3] + X[1] - 1. )
      setopt( M, OPT.FSBB ); M.options.PRESOLVE = 0; M.options.MINLPBND.OBBTMAX = 0; M.options.BCHINT = bi; M.options.BCHVAR = OPT.RGREL
      M.setup(); pre = M.presolve(); stat = M.optimize() if pre == MINLGO.SUCCESSFUL else pre
      res.append( ( stat, M.nodes, M.incumbent_value, M.best_bound ) )
    check( all( r[0] == MINLGO.SUCCESSFUL and abs( r[2] + 35.2 ) < 1e-4 and r[3] <= -35.2 + 1e-5 for r in res ),
           "-x7*x8 + 0.5*b + 0.3*c, b tied to x7 and x8, c to linear variables only, FSBB: %d, %d and %d nodes with BCHINT = ALL, TIED and NLIN; optimum -35.2"
           % ( res[0][1], res[1][1], res[2][1] ) )
    # Integer variables in the selection by violation: min -x*y + 10*b s.t. x <= 10*b, x + y <= 8, x in [0,10], y in [0,4],
    # b binary first, without presolve nor bound tightening; optimum -6 with b = 1, x = y = 4. b is in no nonlinear
    # operation: scored 0 (BCHVIOLINT = ZERO), left without score (FIRST), or scored by probing (PROBE, PROBEALL)
    res = []
    for vi in ( OPT.ZERO, OPT.FIRST, OPT.PROBE, OPT.PROBEALL ):
      M = MINLGO(); DAG = pymc.FFGraph(); X = [ pymc.FFVar( DAG, "x%d" % i ) for i in range( 3 ) ]
      M.set_dag( DAG ); M.add_decision( X[:1], 0., 1., 1 ); M.add_decision( X[1:2], 0., 10., 0 ); M.add_decision( X[2:], 0., 4., 0 )
      M.set_objective( M.MIN, -X[1]*X[2] + 10.*X[0] )
      M.add_constraint( M.LE, X[1] - 10.*X[0] )
      M.add_constraint( M.LE, X[1] + X[2] - 8. )
      setopt( M, OPT.FSBB ); M.options.PRESOLVE = 0; M.options.MINLPBND.OBBTMAX = 0
      M.options.BCHVAR = OPT.VIOL; M.options.BCHVIOLINT = vi
      M.setup(); pre = M.presolve(); stat = M.optimize() if pre == MINLGO.SUCCESSFUL else pre
      res.append( ( stat, M.nodes, M.incumbent_value, M.best_bound ) )
    check( all( r[0] == MINLGO.SUCCESSFUL and abs( r[2] + 6. ) < 1e-4 and r[3] <= -6. + 1e-5 for r in res ),
           "-x*y + 10*b with x <= 10*b, FSBB, BCHVAR = VIOL: %d, %d, %d and %d nodes with BCHVIOLINT = ZERO, FIRST, PROBE and PROBEALL; optimum -6"
           % tuple( r[1] for r in res ) )
  if only in ( None, "FSBB" ):
    # Elimination of variables before a search in the space of the remaining ones: with FSBB, through the linear constraints only
    def reduce2( M ): M.options.REDUCE = 2
    M = solve( "HAVERLY2", "FSBB", reduce2, " with REDUCE = 2" )
    check( M is not None and M.nodes >= 1 and M.iterations == 0,
           "and its counters: nodes explored %s, relaxations of a refinement %s" % ( ( M.nodes, M.iterations ) if M is not None else ( "-", "-" ) ) )
    # One object for several solves: the statistics are those of one solve, from which the time limit is counted.
    # setup starts them anew, and presolve starts from the time of the setup.  The elapsed time is read on
    # time.perf_counter, a monotonic clock of fine resolution on every system, as the clock of the statistics is:
    # time.time on MS-Windows advances by steps of 15.6 ms before Python 3.13, more than the 1 ms tolerance
    M = MINLGO(); build_hs071( M ); setopt( M, OPT.FSBB )
    M.setup(); M.presolve(); M.optimize()
    tprev = M.stats.walltime_all
    t0 = time.perf_counter(); M.setup(); S = M.stats
    anew = abs( S.walltime_all - S.walltime_setup ) <= 1e-4 and S.walltime_preproc == 0. and S.walltime_slvloc == 0. and S.walltime_slvrel == 0.
    tsetup = S.walltime_setup
    M.presolve(); stat = M.optimize(); tall, tel = M.stats.walltime_all, time.perf_counter() - t0
    check( stat == MINLGO.SUCCESSFUL and tprev > 0. and anew and 0. < tall <= tel + 1e-3,
           "HS071, second solve on one object: statistics started anew by setup, total %.3f s for %.3f s elapsed (%.3f s for the first solve)"
           % ( tall, tel, tprev ) )
    stat = M.presolve(); S = M.stats
    check( stat == MINLGO.SUCCESSFUL and S.walltime_setup == tsetup and abs( S.walltime_all - tsetup - S.walltime_preproc ) <= 1e-3,
           "HS071, presolve again without setup: a new solve, with the time of the setup kept (%.3f s in total)" % S.walltime_all )
  for strategy in ( "FSBB", "RSBB" ):
    if only is not None and only != strategy: continue
    solve( "HAVERLY3", strategy )
  if only in ( None, "RSBB" ):
    def nogsbnd( M ): M.options.MINLPBND.ELIMGSBND = False; M.options.PRESOLVE = 0
    solve( "HAVERLY3", "RSBB", nogsbnd, " without the invertibility check in the elimination, nor presolve" )
    # Branching variables from the violation scores of the results of the reduced-space operation
    def rsviol( M ): M.options.BCHVAR = OPT.VIOL
    def rsviolthr( M ): M.options.BCHVAR = OPT.VIOL; M.options.SBBTHREADS = 2
    solve( "HAVERLY2", "RSBB", rsviol, " with BCHVAR = VIOL" )
    solve( "HAVERLY3", "RSBB", rsviolthr, " with BCHVAR = VIOL on 2 threads" )
  if only in ( None, "FSBB" ):
    # No variable wide enough to branch on at the root: left unresolved, its bound kept
    M = MINLGO(); build_hs071( M ); setopt( M, OPT.FSBB ); M.options.SBBMINDIAM = 1.; M.setup()
    pre = M.presolve(); stat = M.optimize() if pre == MINLGO.SUCCESSFUL else pre
    check( stat == MINLGO.INTERRUPTED and M.unresolved_nodes == 1 and M.best_bound <= 17.014017289 + 1e-5
           and M.best_bound < M.incumbent_value - 1e-3,
           "HS071, FSBB with SBBMINDIAM = 1 (no branching): status %s, %d unresolved node, incumbent %.8g, bound %.6g"
           % ( stat, M.unresolved_nodes, M.incumbent_value, M.best_bound ) )
    check( M.nodes == 1 and M.iterations == 0, "and one node explored: %d" % M.nodes )

  print( "\n=== REFUSALS AND INFEASIBLE MODEL" )
  for s in ( MIPSLV.CPLEX, MIPSLV.HIGHS ):
    if not MIPSLV.available( s ): continue
    M = MINLGO(); build_qlin( M ); setopt( M, OPT.NCVX ); M.options.set_mip_solver( s ); M.setup()
    pre = M.presolve()
    check( pre == MINLGO.SUCCESSFUL and refused( lambda: M.optimize(), disp=True ), "NCVX refused with %s after a successful presolve" % s )
  # A model that holds an FFDAGEXT operation, with a strategy that does not branch: the relaxation of the operation is
  # valid, but depends on the ranges of its operands only, which neither breakpoints nor the MIP solver refine. PWREF
  # then returns the incumbent and a valid bound, with the gap closed (SUCCESSFUL) or not (INTERRUPTED) -- whether the
  # operation comes from the elimination of variables in presolve (REDUCE) or from the model
  def valid( M, stat, fstar ):
    # for a minimization: incumbent and bound on either side of the optimum, and status SUCCESSFUL only with the gap closed
    finc, fbnd = M.incumbent_value, M.best_bound
    tol = 1e-5 * ( 1. + abs( fstar ) ); gap = 1.5 * max( M.options.CVATOL, M.options.CVRTOL * abs( fstar ) )
    return ( stat in ( MINLGO.SUCCESSFUL, MINLGO.INTERRUPTED ) and finc >= fstar - 10.*tol and fbnd <= fstar + tol
             and ( stat != MINLGO.SUCCESSFUL or finc - fbnd <= gap ) )
  if only in ( None, "PWREF" ):
    M = MINLGO(); build_haverly2( M ); setopt( M, OPT.PWREF ); M.options.REDUCE = 2; M.setup()
    pre = M.presolve(); stat = M.optimize() if pre == MINLGO.SUCCESSFUL else pre
    check( pre == MINLGO.SUCCESSFUL and valid( M, stat, -600. ),
           "HAVERLY2, PWREF with REDUCE = 2: variables eliminated in presolve, status %s, incumbent %.6g, valid bound %.6g" % ( stat, M.incumbent_value, M.best_bound ) )
    # nothing to eliminate: REDUCE is of no consequence
    def reduce2( M ): M.options.REDUCE = 2
    solve( "HS071", "PWREF", reduce2, " with REDUCE = 2, no variable to eliminate" )
  def build_dagext( M, wrap ):
    # min (x-2)^2 + (y-1)^2 + 0.3 x y s.t. x y <= 2, with the two functions in one FFDAGEXT operation or as they are;
    # the objective is convex and its stationary point satisfies the constraint
    DAG = pymc.FFGraph(); x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" )
    M.set_dag( DAG ); M.add_decision( [x,y], 0.5, 4., 0 )
    F = [ pymc.sqr(x-2.) + pymc.sqr(y-1.) + 0.3*x*y, x*y - 2. ]
    if wrap: F = pymc.FFDAGEXT()( [x,y], pymc.DAGEXT( DAG, [x,y], F ) )
    M.set_objective( M.MIN, F[0] ); M.add_constraint( M.LE, F[1] )
  yopt = 1.4/1.955; xopt = 2. - 0.15*yopt; fopt = (xopt-2.)**2 + (yopt-1.)**2 + 0.3*xopt*yopt
  for strategy, wrap in ( ( "PWREF", False ), ( "FSBB", True ), ( "PWREF", True ) ):
    if only is not None and only != strategy: continue
    M = MINLGO(); build_dagext( M, wrap ); setopt( M, STRATEGIES[strategy] ); M.setup()
    pre = M.presolve(); stat = M.optimize() if pre == MINLGO.SUCCESSFUL else pre
    check( pre == MINLGO.SUCCESSFUL and valid( M, stat, fopt ) and ( stat == MINLGO.SUCCESSFUL or ( strategy == "PWREF" and wrap ) ),
           "model %s an FFDAGEXT operation, %s: status %s, incumbent %.6f, valid bound %.6f for the optimum %.6f"
           % ( "given with" if wrap else "without", strategy, stat, M.incumbent_value, M.best_bound, fopt ) )
  for s in ( NLPSLV.SNOPT, NLPSLV.IPOPT, NLPSLV.SLSQP, NLPSLV.TORCH ):
    if NLPSLV.available( s ): continue
    M = MINLGO(); build_qlin( M ); setopt( M, OPT.PWREF ); M.options.set_nlp_solver( s )
    check( refused( lambda: M.setup(), disp=True ), "set_nlp_solver( %s ), a solver not in this build: refused at setup" % s.name )
  M = MINLGO(); build_qlin( M ); setopt( M, OPT.PWREF )
  r1 = refused( lambda: M.presolve() ); M.setup(); r2 = refused( lambda: M.optimize() )
  check( r1 and r2 and M.status == MINLGO.ABORTED, "presolve before setup and optimize before presolve refused; status ABORTED before any solve" )
  M = MINLGO(); build_param( M ); setopt( M, OPT.PWREF ); M.setup()
  check( refused( lambda: M.presolve() ), "presolve without the parameter values refused" )
  # The Chebyshev models in the monomial basis without scaling are refused in this release (MC++ 5.2.1 converts
  # them wrongly in several variables), before anything is solved: SCPOLY.SCALE is off by default in MINLGO
  def scmonom( scale, where="MINLPBND" ):
    M = MINLGO(); build_hs071( M ); setopt( M, OPT.FSBB )
    B = getattr( M.options, where )
    B.RELAXMETH = { B.DRL, B.SCDRL }; B.SCMODPROP = 3; B.SCPOLY.BASIS = B.SCPOLY.MONOM; B.SCPOLY.SCALE = scale
    M.setup()
    return M
  why = []
  for where in ( "MINLPBND", "MINLPPRE" ):
    try: scmonom( False, where ).presolve()
    except RuntimeError as e: why.append( str( e ) )
  print( "        ", why[0] if why else "" )
  M = scmonom( True ); pre = M.presolve(); r3 = False
  M.options.MINLPBND.SCPOLY.SCALE = False
  try: M.optimize()
  except RuntimeError: r3 = True
  M.options.MINLPBND.SCPOLY.SCALE = True
  stat = M.optimize() if pre == MINLGO.SUCCESSFUL else pre
  check( len( why ) == 2 and "options.MINLPBND" in why[0] and "options.MINLPPRE" in why[1] and all( "SCPOLYSCALE" in w for w in why )
         and pre == MINLGO.SUCCESSFUL and r3 and stat == MINLGO.SUCCESSFUL and abs( M.incumbent_value - 17.014017 ) <= 1e-3,
         "HS071, SCDRL in the monomial basis: refused at presolve with SCPOLY.SCALE off, in the options of the search and of the presolve, and at optimize; solved with it on (%s, %.6f)"
         % ( stat, M.incumbent_value ) )
  wrong = False
  try: M.presolve( par=[ 1., 2. ] )
  except ValueError: wrong = True
  check( wrong, "wrong number of parameter values refused (ValueError)" )
  for strategy in ( "PWREF", "FSBB" ):
    if only is not None and only != strategy: continue
    DAG = pymc.FFGraph(); x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" )
    M = MINLGO(); M.set_dag( DAG ); M.add_decision( [x,y], 0., 1., 0 )
    M.set_objective( M.MIN, x + y ); M.add_constraint( M.GE, x*y - 2 )
    setopt( M, STRATEGIES[strategy] ); M.setup()
    stat = M.presolve()
    if stat == MINLGO.SUCCESSFUL: stat = M.optimize()
    check( stat == MINLGO.INFEASIBLE and len( M.incumbent.x ) == 0 and M.incumbent_value >= 1e30,
           "x*y >= 2 on the unit box, %s: status INFEASIBLE, no incumbent" % strategy )

  print( "\n=== OPTIONS" )
  O = OPT()
  check( O.STRATEGY == OPT.FSBB and O.MAXITER == 0 and O.REFORM == 0 and not O.MINLPBND.POLIMG.ALLOW_QUAD
         and O.MINLPBND.MIPSLV.SAFEBND == MIPSLV.SAFELP and MINLGO().options.STRATEGY == OPT.FSBB,
         "defaults: strategy FSBB, no node limit, no reformulation, linear relaxations, safe bounds" )
  N = OPT( OPT.NCVX )
  check( N.STRATEGY == OPT.NCVX and N.MAXITER == 1 and N.REFORM == 2 and N.MINLPBND.POLIMG.ALLOW_QUAD and not N.MINLPPRE.POLIMG.ALLOW_QUAD
         and N.MINLPBND.MIPSLV.SAFEBND == MIPSLV.SAFELP,
         "NCVX: one iteration, quadratization, quadratic terms retained in the relaxations but not in presolve, safe bounds" )
  check( O.REDCUTS == 1 and OPT( OPT.PWREF ).REDCUTS == 1 and OPT( OPT.RSBB ).REDCUTS == 0 and N.REDCUTS == 0,
         "defaults: reduction constraints of order 1 with FSBB and PWREF, none with NCVX and RSBB" )
  check( N.MINLPBND.AUXINT and not O.MINLPBND.AUXINT and not OPT( OPT.PWREF ).MINLPBND.AUXINT
         and not OPT( OPT.RSBB ).MINLPBND.AUXINT and not N.MINLPPRE.AUXINT,
         "defaults: integer auxiliary variables (MINLPBND.AUXINT) with NCVX only" )
  check( OPT( OPT.PWREF ).MINLPBND.MIPSLV.POOLSIZE == 10 and O.MINLPBND.MIPSLV.POOLSIZE == 1 and N.MINLPBND.MIPSLV.POOLSIZE == 1
         and OPT( OPT.RSBB ).MINLPBND.MIPSLV.POOLSIZE == 1,
         "defaults: local searches of PWREF from up to 10 solutions of a relaxation (MINLPBND.MIPSLV.POOLSIZE), 1 with the other strategies" )
  check( O.SBBMINDIAM == 1e-8 and not O.MINLPBND.ELIMGSBND and OPT( OPT.RSBB ).MINLPBND.ELIMGSBND,
         "defaults: minimum relative width 1e-8 of a branching variable, invertibility check in the elimination with RSBB only" )
  check( O.BCHVAR == OPT.VIOL and O.BCHVIOLRTOL == 0.1 and O.BCHVIOLSPLIT == OPT.WIDTH and O.BCHINT == OPT.TIED and O.BCHVIOLINT == OPT.FIRST,
         "defaults: branching from the violation scores, tolerance 0.1, shares by width, the integer variables in no nonlinear operation without score; on the integer variables in a nonlinear operation or tied to one by a constraint" )
  check( O.STGBCHDEPTH == 0 and O.STGBCHVMAX == 0 and O.STGBCHDRMAX == 1 and O.STGBCHRTOL == 1e-6 and O.STGBCHATOL == 1e-9,
         "defaults: no strong branching; every variable, one round of bound tightening, tolerances 1e-6 and 1e-9 with it" )
  check( O.BCHRELIAB == 0 and O.BCHLOOKAHEAD == 4 and O.BCHSCORE == OPT.WEIGHTED,
         "defaults: no reliability branching; lookahead 4 with it; weighted scores" )
  check( O.MINLPSLV.NLPSLV.FEASREL == 1e-7 and O.MINLPBND.BKPTDELTA == 0. and O.MINLPBND.BKPTVARS == O.MINLPBND.ALLVARS
         and not O.BKPTINC and O.MINLPBND.OBBTCONT,
         "defaults: relative feasibility tolerance 1e-7 for the local solutions, breakpoints at the relaxation point on all image variables" )
  O.reset( OPT.PWREF )
  check( O.STRATEGY == OPT.PWREF and O.MAXITER == 10 and O.BKPTINC and O.MINLPBND.OBBTCONT and O.MINLPPRE.OBBTCONT,
         "reset( PWREF ): breakpoint at the incumbent, bound tightening on the continuous relaxation" )
  O.reset( OPT.RSBB )
  check( O.STRATEGY == OPT.RSBB and O.MAXITER == 0 and O.REFORM == 0 and O.REDUCE == 2 and not O.MINLPBND.POLIMG.ALLOW_QUAD
         and O.BCHVAR == OPT.RGREL,
         "reset( RSBB ): no iteration limit, elimination, linear relaxations, widest variable relative to its root range" )
  check( OPT( OPT.FSBB ).STRATEGY == OPT.FSBB and OPT( OPT.FSBB ).MAXITER == 0, "options constructed for a strategy" )
  O.CVRTOL = 0.0123; O.MINLPBND.OBBTMAX = 7; O.MINLPSLV.MSLOC = 3
  C = OPT( O )
  C.CVRTOL = 0.5
  check( C.STRATEGY == OPT.RSBB and C.MINLPBND.OBBTMAX == 7 and C.MINLPSLV.MSLOC == 3 and O.CVRTOL == 0.0123, "copy of the options, independent of the original" )
  M = MINLGO(); M.options = O
  M.options.MINLPBND.OBBTMAX = 9
  check( M.options.STRATEGY == OPT.RSBB and M.options.CVRTOL == 0.0123 and M.options.MINLPBND.OBBTMAX == 9 and O.MINLPBND.OBBTMAX == 7,
         "options assigned to a solver, then modified in place" )
  for s in ( MIPSLV.GUROBI, MIPSLV.CPLEX, MIPSLV.HIGHS ):
    O.set_mip_solver( s )
    check( O.MINLPBND.MIPSLV.SOLVER == s and O.MINLPPRE.MIPSLV.SOLVER == s and O.MINLPSLV.MIPSLV.SOLVER == s,
           "set_mip_solver( %s ): bounders and local solver" % s )
  for s in ( NLPSLV.SNOPT, NLPSLV.IPOPT, NLPSLV.SLSQP, NLPSLV.TORCH ):
    O.set_nlp_solver( s )
    check( O.MINLPSLV.NLPSLV.SOLVER == s and O.MINLPSLV.MIPSLV.SOLVER == MIPSLV.HIGHS and O.MINLPBND.MIPSLV.SOLVER == MIPSLV.HIGHS,
           "set_nlp_solver( %s ): local solver, MIP solvers unchanged" % s )

  # Option file: keys of the earlier versions, and the new ones
  name = optfile( "CVRTOL = 1e-7\nMAXITER = 15\nREDCUTS = -2\n[MINLPBND]\nPREOBBTMAX = 4\nOBBTMAX = 6\nMIPRELGAP = 4e-5\nPREMIPPRESOLVE = 2\n"
                  "RETAINNLIN = 0\nCPMAX = 5\n[MINLPSLV]\nMSLOC = 5\nNLPFEASTOL = 1e-8\nMIPABSGAP = 1e-4\n" )
  O = OPT(); O.read( name ); os.remove( name )
  check( O.STRATEGY == OPT.FSBB and O.CVRTOL == 1e-7 and O.MAXITER == 15 and O.MINLPPRE.OBBTMAX == 4 and O.MINLPBND.OBBTMAX == 6
         and O.MINLPBND.MIPSLV.MIPRELGAP == 4e-5 and len( O.MINLPBND.POLIMG.ALLOW_NLIN ) == 0 and O.MINLPBND.CPMAX == 5 and O.MINLPPRE.CPMAX == 5
         and O.MINLPBND.SRED.ORDER == 2 and not O.MINLPBND.SRED.NODIV
         and O.MINLPSLV.MSLOC == 5 and O.MINLPSLV.NLPSLV.FEASTOL == 1e-8 and O.MINLPSLV.MIPSLV.MIPABSGAP == 1e-4,
         "option file with keys of the earlier versions" )
  if MIPSLV.available( MIPSLV.GUROBI ):
    check( O.MINLPPRE.MIPSLV.GUROBI.PRESOLVE == 2, "solver key passed on to the GUROBI options" )
  if MIPSLV.available( MIPSLV.HIGHS ):
    check( O.MINLPPRE.MIPSLV.HIGHS.PRESOLVE == True, "solver key passed on to the HIGHS options" )
  name = optfile( "MAXITER = 44\nSTRATEGY = fsbb\nMIPSOLVER = HIGHS\nBCHVAR = rgabs\nBCHVIOLSPLIT = uniform\nBCHVIOLRTOL = 0.2\nBCHVIOLINT = probe\nBCHINT = nlin\nBCHRELIAB = 6\nBCHLOOKAHEAD = 0\nBCHSCORE = product\n[MINLPBND]\nPREMIPSOLVER = cplex\nMIPSAFEBND = 2\nRELAXMETH = DRL, scdrl\n"
                  "POLYDCCUTS = 1\nSCPOLYDCCUTS = 2\nSCPOLYPRODUCT = 1\nSCPOLYBASIS = 0\nBKPTDELTA = 8\nBKPTVARS = 2\n[MINLPSLV]\nNLPSOLVER = slsqp\nMIPSOLVER = gurobi\nNLPFEASREL = 1e-6\n" )
  O = OPT(); O.CVRTOL = 0.5; O.read( name ); os.remove( name )
  B = O.MINLPBND
  check( O.STRATEGY == OPT.FSBB and O.MAXITER == 44 and O.CVRTOL == 1e-3 and B.MIPSLV.SOLVER == MIPSLV.HIGHS
         and O.MINLPPRE.MIPSLV.SOLVER == MIPSLV.CPLEX and O.MINLPSLV.MIPSLV.SOLVER == MIPSLV.GUROBI and O.MINLPSLV.NLPSLV.SOLVER == NLPSLV.SLSQP
         and B.MIPSLV.SAFEBND == MIPSLV.SAFEALL and B.RELAXMETH == { B.DRL, B.SCDRL } and B.POLY.DCCUTS == 1
         and B.SCPOLY.DCCUTS == 2 and B.SCPOLY.PRODUCT == B.SCPOLY.MULTILINEAR and B.SCPOLY.BASIS == B.SCPOLY.MONOM
         and B.BKPTDELTA == 8. and B.BKPTVARS == B.ORIGVARS and O.MINLPSLV.NLPSLV.FEASREL == 1e-6
         and O.BCHVAR == OPT.RGABS and O.BCHVIOLSPLIT == OPT.UNIFORM and O.BCHVIOLRTOL == 0.2 and O.BCHINT == OPT.NLIN and O.BCHVIOLINT == OPT.PROBE
         and O.BCHRELIAB == 6 and O.BCHLOOKAHEAD == 0 and O.BCHSCORE == OPT.PRODUCT,
         "option file with the new keys: strategy (which resets the options first), branching variable selection, solvers, safe bounds, relaxation methods, polynomial relaxations, refinement, relative feasibility tolerance" )
  # NLP solver in all places with the key NLPSOLVER, as MIPSOLVER for the MIP solvers; the key of the local search
  # takes precedence, wherever the two stand in the file
  for s in ( NLPSLV.SNOPT, NLPSLV.IPOPT, NLPSLV.SLSQP, NLPSLV.TORCH ):
    other = NLPSLV.IPOPT if s == NLPSLV.SLSQP else NLPSLV.SLSQP
    got = []
    for text in ( "NLPSOLVER = %s\nMAXITER = 7\n" % s.name,
                  "NLPSOLVER = %s\n[MINLPSLV]\nNLPSOLVER = %s\n" % ( other.name, s.name ),
                  "MINLPSLV.NLPSOLVER = %s\nNLPSOLVER = %s\n" % ( s.name, other.name ) ):
      N = OPT(); N.MINLPSLV.NLPSLV.SOLVER = other
      name = optfile( text ); N.read( name ); os.remove( name )
      got.append( N.MINLPSLV.NLPSLV.SOLVER )
    check( got == [ s, s, s ], "option file: NLPSOLVER = %s selects the NLP solver in all places; MINLPSLV.NLPSOLVER takes precedence" % s.name )
  check( "--NLPSOLVER " in OPT().keys and "--MINLPSLV.NLPSOLVER " in OPT().keys, "NLPSOLVER among the keys listed, with MINLPSLV.NLPSOLVER" )
  bad = True
  for text in ( "NOSUCHKEY = 1\n", "STRATEGY = XYZ\n", "MIPSOLVER = XYZ\n", "NLPSOLVER = XYZ\n", "[MINLPSLV]\nNLPSOLVER = XYZ\n", "MAXITER = abc\n", "[MINLPBND]\nBKPTVARS = 3\n",
                "BCHVAR = XYZ\n", "BCHVIOLSPLIT = XYZ\n", "BCHVIOLINT = XYZ\n", "BCHINT = XYZ\n", "BCHSCORE = XYZ\n" ):
    name = optfile( text )
    if not refused( lambda: OPT().read( name ) ): bad = False
    os.remove( name )
  check( bad and refused( lambda: OPT().read( "/nonexistent/check_MINLGO.opt" ), disp=True ),
         "option file errors raise RuntimeError: missing file, unknown key, strategy, solvers, value, breakpoint variables, branching variable selection, split of the violation, integer rule of the violation, integer variable selection" )
  check( "MINLPBND.MIPSOLVER" in O.keys and "STRATEGY" in O.keys and "FSBB" in str( O ) and O.logfile == "",
         "description of the keys, display of the options" )

  print()
  if nfail: print( nfail, "check(s) failed" )
  else: print( "all checks passed" )
  return nfail

if __name__ == "__main__":
  sys.exit( main() )
