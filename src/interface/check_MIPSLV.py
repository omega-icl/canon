# Tests for the Python binding of mc::MIPSLV, whose solver (GUROBI, CPLEX, HIGHS)
# is selected at run time through options.SOLVER.
#
# Usage: python3 check_MIPSLV.py [GUROBI] [CPLEX] [HIGHS]
# The arguments restrict the tests to these solvers (default: every solver in the
# build). A solver that cannot start a model on this machine, e.g. for lack of a
# licence, is skipped with a message.
# The MC++ module is imported as pymcpp, or pymc if pymcpp is not found.
# Exits with the number of failed checks, or 77 if no solver could be tested.

import gc, os, random, sys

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
I = pymc.Interval
nfail = 0

def check( ok, what ):
  global nfail
  print( "  ok    " if ok else "  FAIL  ", what )
  nfail += not ok

def default_solver():
  # The default MIP solver: the first that can be used, a Community Edition of CPLEX after HIGHS
  av = MIPSLV.available_solvers()
  if canon.build_info().get( "cplex", {} ).get( "community" ) and MIPSLV.CPLEX in av and MIPSLV.HIGHS in av:
    av = [ s for s in av if s != MIPSLV.CPLEX ] + [ MIPSLV.CPLEX ]
  return av[0] if av else MIPSLV.GUROBI

def near( a, b, tol=1e-6 ):
  return abs( a - b ) <= tol * ( 1. + abs( b ) )

def refused( f, disp=False ):
  # MIPSLV exceptions are raised as RuntimeError
  try:
    f()
  except RuntimeError as e:
    if disp: print( "        ", e )
    return True
  return False

def configure( MIP, solver ):
  MIP.options.reset()
  MIP.options.SOLVER    = solver
  MIP.options.DISPLEVEL = 0

class Image:
  # A DAG with its polyhedral image: variables X with ranges rng, dependents F( X )
  def __init__( self, rng, F, cont=True, quad=False, breakpts=() ):
    self.DAG = pymc.FFGraph()
    self.IMG = pymc.PolImg()
    self.IMG.options.AGGREG_LQ       = True
    self.IMG.options.ALLOW_QUAD      = quad
    self.IMG.options.SANDWICH_MAXCUT = 5
    self.X   = [ pymc.FFVar( self.DAG, "X" + str(i) ) for i in range( len(rng) ) ]
    self.PX  = [ pymc.PolVar( self.IMG, x, r, cont ) for x, r in zip( self.X, rng ) ]
    for i, bkpts in enumerate( breakpts ):
      for b in bkpts: self.PX[i].add_breakpt( b )
    self.PF  = self.DAG.eval( F( self.X ), self.X, self.PX )
    self.IMG.generate_cuts( self.PF )

def image_lp():
  # LP: x in [0,4], y in [0,6]; F0 = x+2y, F1 = x+y
  return Image( [ I(0.,4.), I(0.,6.) ], lambda X: [ X[0]+2.*X[1], X[0]+X[1] ] )

def image_ip():
  # IP: x, y integer in [0,3]; F0 = x+y, F1 = 2x+2y
  return Image( [ I(0.,3.), I(0.,3.) ], lambda X: [ X[0]+X[1], 2.*X[0]+2.*X[1] ], cont=False )

def image_hs071( quad ):
  # Problem 71 of Hock & Schittkowski on [1,5]^4: F0 objective, F1 >= 25, F2 = 40. Without
  # quadratic cuts, the bilinear terms get piecewise-linear cuts with binary variables at the
  # breakpoints of x0 and x1, so that the model is a MILP
  F = lambda X: [ (X[0]*X[3])*(X[0]+X[1]+X[2])+X[2], X[0]*X[1]*X[2]*X[3],
                  pymc.sqr(X[0])+pymc.sqr(X[1])+pymc.sqr(X[2])+pymc.sqr(X[3]) ]
  return Image( [ I(1.,5.) ]*4, F, quad=quad, breakpts=() if quad else ( (2.,3.,4.), (2.,3.,4.) ) )

def solve_hs071( MIP, G ):
  MIP.set_cuts( G.IMG )
  MIP.set_objective( G.PF[0], MIP.MIN )
  MIP.add_constraint( G.PF[1], MIP.GE, 25. )
  MIP.add_constraint( G.PF[2], MIP.EQ, 40. )
  MIP.solve()

def test_unavailable( solver, usable ):
  print( MIPSLV.unavailable_reason( solver ) )
  G = image_lp()
  MIP = MIPSLV()
  configure( MIP, solver )
  check( refused( lambda: MIP.reset(), True ) and refused( lambda: MIP.set_cuts( G.IMG ) ), "reset and set_cuts refused" )
  check( refused( lambda: MIP.set_objective( G.PF[0], MIP.MAX ) ) and refused( lambda: MIP.solve() ), "set_objective and solve refused" )
  check( not MIP.has_model and MIP.status == MIPSLV.OTHER and MIP.solver == solver and refused( lambda: MIP.val_objective() ),
         "no model, status OTHER, no solution to read" )
  # The options of a solver exist when it is compiled in, usable or not (GUROBI: its library is loaded at run time)
  compiled = canon.build_info()["mip_solvers"][solver.name]
  check( hasattr( MIP.options, solver.name ) == compiled and hasattr( MIPSLV, "Options" + solver.name ) == compiled,
         ( "options." + solver.name + ": compiled in, not usable" ) if compiled else ( "no options." + solver.name ) )
  if not usable: return
  MIP.options.SOLVER = usable[0]
  MIP.set_cuts( G.IMG )
  MIP.set_objective( G.PF[0], MIP.MAX )
  MIP.solve()
  check( MIP.status == MIPSLV.OPTIMAL and near( MIP.val_objective(), 16. ), "then solved with " + usable[0].name + " on the same object: " + str( MIP.val_objective() ) )
  MIP.options.SOLVER = solver
  check( refused( lambda: MIP.solve() ) and MIP.has_model and near( MIP.val_objective(), 16. ),
         "selected over a " + usable[0].name + " model: solve refused, solution still readable" )
  check( refused( lambda: MIP.reset() ) and not MIP.has_model and MIP.status == MIPSLV.OTHER, "reset refused, no model left" )

def test_solver( solver ):
  print( solver.name )

  # LP with known optima
  G = image_lp()
  MIP = MIPSLV()
  configure( MIP, solver )
  check( not MIP.has_model and MIP.status == MIPSLV.OTHER and refused( lambda: MIP.solve(), True ) and refused( lambda: MIP.val_objective() ),
         "before a model: status OTHER, solve and solution refused" )
  MIP.reset()
  check( MIP.has_model and refused( lambda: MIP.set_objective( G.PF[0], MIP.MAX ) ) and refused( lambda: MIP.solve() ),
         "after reset, before set_cuts: model changes and solve refused" )
  MIP.set_cuts( G.IMG )
  MIP.set_objective( G.PF[0], MIP.MAX )
  check( MIP.solver == solver and refused( lambda: MIP.val_objective(), True ), "model set, before a solve: solution refused" )
  check( not MIP.refused and MIP.dropped == 0, "image taken whole: not refused, no cut left out" )
  ctr = MIP.add_constraint( G.PF[1], MIP.LE, 5. )
  MIP.solve()
  check( MIP.status == MIPSLV.OPTIMAL and near( MIP.val_objective(), 10. ) and near( MIP.bnd_objective(), 10. ),
         "LP max x+2y s.t. x+y <= 5: optimum " + str( MIP.val_objective() ) + " (10)" )
  check( near( MIP.val_variable( G.PX[0] ), 0. ) and near( MIP.val_variable( G.PX[1] ), 5. )
         and near( MIP.val_variable( G.X[0] ), 0. ) and near( MIP.val_variable( G.X[1] ), 5. ), "at (0, 5), from the PolVar and the FFVar" )
  W = pymc.PolVar( G.IMG, I(0.,1.), True )
  check( refused( lambda: MIP.val_variable( W ), True ), "value of a variable that is not in the model refused" )

  # Constraint updated and removed
  MIP.update_constraint( ctr, 3. )
  check( refused( lambda: MIP.val_variable( G.X[1] ) ), "constraint updated: solution refused until the next solve" )
  MIP.solve()
  check( near( MIP.val_objective(), 6. ), "right-hand side 3: optimum " + str( MIP.val_objective() ) + " (6)" )
  MIP.remove_constraint( ctr )
  MIP.solve()
  check( ctr.null and near( MIP.val_objective(), 16. ), "constraint removed: optimum " + str( MIP.val_objective() ) + " (16)" )
  MIP.update_constraint( ctr, 1. )
  MIP.remove_constraint( ctr )
  dum = MIP.dummy_constraint()
  MIP.remove_constraint( dum )
  check( dum.null and near( MIP.val_objective(), 16. ), "removed and dummy constraints: update and remove without effect" )

  # Constraint and objective with several terms
  both = MIP.add_constraint( G.PX, [1.,1.], MIP.LE, 4. )
  MIP.set_objective( G.PX, [3.,-1.], MIP.MAX )
  MIP.solve()
  check( not both.null and near( MIP.val_objective(), 12. ) and near( MIP.val_variable( G.X[0] ), 4. ),
         "max 3x-y s.t. x+y <= 4, as lists of terms: optimum " + str( MIP.val_objective() ) + " (12)" )
  MIP.update_objective( G.PX[1], 5. )
  MIP.solve()
  check( near( MIP.val_objective(), 20. ), "objective term updated to 3x+5y: optimum " + str( MIP.val_objective() ) + " (20)" )
  try:
    MIP.add_constraint( G.PX, [1.], MIP.LE, 4. )
    check( False, "2 variables for 1 coefficient: ValueError" )
  except ValueError as e:
    check( True, "2 variables for 1 coefficient: ValueError" )

  # Variables created after set_cuts, and used through temporary Python objects only
  S = pymc.PolVar( G.IMG, I(0.,1.), True )
  MIP.add_constraint( [ G.PX[0], G.PX[1], pymc.PolVar( S ) ], [1.,1.,-10.], MIP.LE, 0. )
  MIP.set_objective( [ pymc.PolVar( G.PX[0] ), pymc.PolVar( G.PX[1] ), pymc.PolVar( G.IMG, I(0.,2.), True ) ], [3.,5.,1.], MIP.MAX )
  MIP.add_constraint( pymc.PolVar( G.IMG, I(-1.,7.), True ), MIP.GE, 6.5 )
  del S
  gc.collect()
  junk = [ pymc.PolVar( G.IMG, I(0.,1.), True ) for i in range( 100 ) ]
  MIP.solve()
  check( MIP.status == MIPSLV.OPTIMAL and near( MIP.val_objective(), 22. ),
         "variables appended from temporary PolVar objects: optimum " + str( MIP.val_objective() ) + " (22)" )
  del junk

  # A constraint is only accepted by the model it was added to
  MIP2 = MIPSLV()
  configure( MIP2, solver )
  MIP2.set_cuts( G.IMG )
  check( refused( lambda: MIP2.update_constraint( both, 1. ), True ), "constraint of another object refused" )
  MIP.set_cuts( G.IMG )
  check( refused( lambda: MIP.remove_constraint( both ) ) and not both.null, "constraint of the model before set_cuts refused" )

  # Infeasible model; error of the solver
  MIP.set_objective( G.PF[0], MIP.MAX )
  MIP.add_constraint( G.PF[1], MIP.GE, 11. )
  MIP.solve()
  check( MIP.status in ( MIPSLV.INFEASIBLE, MIPSLV.INFORUNBND ) and refused( lambda: MIP.val_objective(), True )
         and refused( lambda: MIP.val_variable( G.X[0] ) ), "x+y >= 11: status " + MIP.status.name + ", solution refused" )
  Z = pymc.PolVar( G.IMG, I(0.,1.), True )
  check( refused( lambda: MIP.set_objective( Z, MIP.MAX, False ), True ), "variable not in the model, appvar False: solver error raised" )
  MIP.terminate()

  # Product with a variable that has no upper bound, its range ending at 1e30: two of the four McCormick cuts
  # hold coefficients of 1e30, with which no solver can work -- left out of the model, which is still a relaxation
  G = Image( [ I(1.,2.), I(.5,1e30) ], lambda X: [ X[0]*X[1] ] )
  MIP = MIPSLV()
  configure( MIP, solver )
  check( MIPSLV.Options().CUTCOEFMAX == 1e15 and MIPSLV.Options().CUTRHSMAX == 1e20,
         "CUTCOEFMAX = 1e15 and CUTRHSMAX = 1e20 by default" )
  MIP.set_cuts( G.IMG ); MIP.set_objective( G.PF[0], MIP.MIN ); MIP.solve()
  check( MIP.dropped == 2 and not MIP.refused and MIP.status == MIPSLV.OPTIMAL and near( MIP.val_objective(), .5 ),
         "x*y with x in [1,2], y in [0.5,1e30]: the two cuts with coefficients 1e30 left out (%d), minimum of the "
         "relaxation %s (0.5), status %s"
         % ( MIP.dropped, MIP.val_objective() if MIP.status == MIPSLV.OPTIMAL else "-", MIP.status.name ) )
  # the limits are options: with infinite ones every finite cut is passed to the solver (the solve is not made --
  # each solver deals with such rows in its own way); with a limit of 1.5 on the coefficients, the cut with a
  # coefficient 2 is left out too, and the cut that gives the minimum stays
  MIP.options.CUTCOEFMAX = MIP.options.CUTRHSMAX = float( "inf" )
  MIP.set_cuts( G.IMG )
  none = MIP.dropped
  MIP.options.CUTCOEFMAX = 1.5; MIP.options.CUTRHSMAX = 1e20
  MIP.set_cuts( G.IMG ); MIP.set_objective( G.PF[0], MIP.MIN ); MIP.solve()
  check( none == 0 and MIP.dropped == 3 and MIP.status == MIPSLV.OPTIMAL and near( MIP.val_objective(), .5 ),
         "options CUTCOEFMAX, CUTRHSMAX: no cut left out with infinite limits (%d), three with CUTCOEFMAX = 1.5 (%d)"
         % ( none, MIP.dropped ) )
  MIP.terminate()

  # Integer program, common and solver-specific options
  G = image_ip()
  MIP = MIPSLV()
  configure( MIP, solver )
  def build():
    MIP.set_cuts( G.IMG )
    MIP.set_objective( G.PF[0], MIP.MAX )
    MIP.add_constraint( G.PF[1], MIP.LE, 5. )
  build()
  check( MIP.set_variable( G.PX[0], 2. ) and MIP.set_variable( G.PX[1], 0., priority=1 ) and MIP.set_variable( G.PX[1] ), "start values set" )
  MIP.solve()
  x, y = MIP.val_variable( G.X[0] ), MIP.val_variable( G.X[1] )
  check( MIP.status == MIPSLV.OPTIMAL and near( MIP.val_objective(), 2. ) and near( x, round( x ) ) and near( y, round( y ) ),
         "IP max x+y s.t. 2x+2y <= 5, x and y integer: optimum " + str( MIP.val_objective() ) + " (2) at (" + str( x ) + ", " + str( y ) + ")" )
  MIP.options.CONTRELAX = True
  build()
  MIP.solve()
  check( near( MIP.val_objective(), 2.5 ), "options.CONTRELAX: optimum " + str( MIP.val_objective() ) + " (2.5)" )
  MIP.options.CONTRELAX = False
  build()
  file = "check_MIPSLV_" + solver.name + "_py.lp"
  if os.path.exists( file ): os.remove( file )
  MIP.options.OUTPUTFILE = file
  MIP.solve()
  check( os.path.exists( file ), "options.OUTPUTFILE: " + file + " written" )
  if os.path.exists( file ): os.remove( file )
  MIP.options.OUTPUTFILE = ""
  MIP.options.MIPRELGAP = 2e-3
  MIP.options.TIMELIMIT = 50.
  MIP.options.MAXTHREAD = 1
  specific = getattr( MIP.options, solver.name )
  if solver == MIPSLV.HIGHS: specific.PRESOLVE = False
  else:                      specific.MIPFOCUS = 2
  MIP.solve()
  check( MIP.status == MIPSLV.OPTIMAL and near( MIP.val_objective(), 2. ) and MIP.options.MAXTHREAD == 1
         and type( specific ).__name__ == "Options" + solver.name and ( specific.PRESOLVE == False if solver == MIPSLV.HIGHS else specific.MIPFOCUS == 2 ),
         "common options and options." + solver.name + " set after the model: optimum " + str( MIP.val_objective() ) + " (2)" )
  MIP.options.reset()
  check( MIP.options.MIPRELGAP == 1e-4 and MIP.options.MAXTHREAD == 0 and ( specific.PRESOLVE == True if solver == MIPSLV.HIGHS else specific.MIPFOCUS == 0 )
         and MIP.options.SOLVER == default_solver(), "options.reset: defaults, including options." + solver.name )

  # Relaxation of problem 71
  G = image_hs071( False )
  MIP = MIPSLV()
  configure( MIP, solver )
  solve_hs071( MIP, G )
  check( MIP.status == MIPSLV.OPTIMAL and near( MIP.val_objective(), 12.0161, 1e-4 ) and MIP.bnd_objective() <= MIP.val_objective() + 1e-6,
         "piecewise-linear relaxation of problem 71: " + str( MIP.val_objective() ) + " (12.0161)" )

  # Quadratic cuts: solved to global optimality by GUROBI, not supported by HIGHS
  if solver != MIPSLV.CPLEX:
    G = image_hs071( True )
    MIP = MIPSLV()
    configure( MIP, solver )
    if solver == MIPSLV.GUROBI:
      solve_hs071( MIP, G )
      check( MIP.status == MIPSLV.OPTIMAL and near( MIP.val_objective(), 17.0140173, 1e-3 ),
             "problem 71 with quadratic cuts: optimum " + str( MIP.val_objective() ) + " (17.0140)" )
    else:
      check( refused( lambda: solve_hs071( MIP, G ), True ) and not MIP.has_model and refused( lambda: MIP.solve() ),
             "quadratic cuts: solver error raised, no model left, solve refused" )

  # A value that is not a number refuses the model: no exception, status OTHER, nothing solved
  G = image_lp()
  MIP = MIPSLV()
  configure( MIP, solver )
  MIP.set_cuts( G.IMG )
  MIP.set_objective( G.PF[0], MIP.MAX )
  MIP.add_constraint( G.PF[1], MIP.LE, float( "nan" ) )
  MIP.solve()
  check( MIP.refused and not MIP.has_model and MIP.status == MIPSLV.OTHER and refused( lambda: MIP.val_objective() ),
         "constraint with a right-hand side that is not a number: model refused, status OTHER, no solution" )
  MIP.set_cuts( G.IMG )
  MIP.set_objective( G.PF[0], MIP.MAX )
  MIP.add_constraint( G.PF[1], MIP.LE, 5. )
  MIP.solve()
  check( not MIP.refused and MIP.status == MIPSLV.OPTIMAL and near( MIP.val_objective(), 10. ),
         "next model accepted: optimum " + str( MIP.val_objective() ) + " (10)" )

def test_change( usable ):
  # Another solver selected over the current model: any solver in the build
  solver = usable[0]
  others = [ s for s in MIPSLV.available_solvers() if s != solver ]
  if others:
    print( "Change of solver,", solver.name, "to", others[0].name )
    G = image_lp()
    MIP = MIPSLV()
    configure( MIP, solver )
    MIP.set_cuts( G.IMG )
    MIP.set_objective( G.PF[0], MIP.MAX )
    ctr = MIP.add_constraint( G.PF[1], MIP.LE, 5. )
    MIP.solve()
    MIP.options.SOLVER = others[0]
    check( refused( lambda: MIP.solve(), True ) and refused( lambda: MIP.update_constraint( ctr, 3. ) ) and refused( lambda: MIP.set_cuts( G.IMG, False ) ),
           "solver changed over the current model: solve and model changes refused" )
    check( MIP.solver == solver and MIP.status == MIPSLV.OPTIMAL and near( MIP.val_objective(), 10. ), "whose status and solution stay readable" )
    MIP.options.SOLVER = solver
    MIP.update_constraint( ctr, 3. )
    MIP.solve()
    check( near( MIP.val_objective(), 6. ), "solver selected back: model updated and solved, optimum " + str( MIP.val_objective() ) + " (6)" )

  # One model solved by every solver in turn on one object
  print( "Relaxation of problem 71 with every solver on one object" )
  G = image_hs071( False )
  MIP = MIPSLV()
  values = []
  for s in usable:
    configure( MIP, s )
    solve_hs071( MIP, G )
    values.append( MIP.val_objective() )
    print( "  ", s.name, MIP.status.name, MIP.val_objective(), "at", [ round( MIP.val_variable( x ), 5 ) for x in G.X ] )
  check( all( near( v, 12.0161, 1e-4 ) for v in values ), "same optimum with " + str( len(values) ) + " solver(s)" )

  # The polyhedral image is kept alive by the model
  G = image_lp()
  MIP = MIPSLV()
  configure( MIP, usable[0] )
  MIP.set_cuts( G.IMG )
  MIP.set_objective( G.PF[0], MIP.MAX )
  X = G.X
  del G
  gc.collect()
  MIP.solve()
  check( near( MIP.val_objective(), 16. ) and near( MIP.val_variable( X[1] ), 6. ), "image and variables deleted in Python before the solve: optimum " + str( MIP.val_objective() ) + " (16)" )

all_solvers = [ MIPSLV.GUROBI, MIPSLV.CPLEX, MIPSLV.HIGHS ]
names = sys.argv[1:]
def test_pool( solver ):
  # Knapsack, 14 binary variables: max c.x s.t. w.x <= W -- several feasible points are met on the
  # way to the optimum, which the solution pool keeps (POOLSIZE)
  rnd = random.Random( 14 )
  c = [ float( rnd.randint( 10, 60 ) ) for _ in range( 14 ) ]
  w = [ ci + float( rnd.randint( -5, 5 ) ) for ci in c ]
  W = sum( w ) / 2. + 0.5
  n = len( c )
  G = Image( [ I(0.,1.) ]*n, lambda X: [ sum( ci*xi for ci, xi in zip( c, X ) ), sum( wi*xi for wi, xi in zip( w, X ) ) ], cont=False )
  def knapsack( poolsize ):
    # a new solver object for each solve: a solve warm started from the previous solution meets no other point
    MIP = MIPSLV()
    configure( MIP, solver )
    if poolsize: MIP.options.POOLSIZE = poolsize
    MIP.set_cuts( G.IMG )
    MIP.set_objective( G.PF[0], MIP.MAX )
    MIP.add_constraint( G.PF[1], MIP.LE, W )
    MIP.solve()
    return MIP
  check( MIPSLV.Options().POOLSIZE == 1, "POOLSIZE is 1 by default" )
  MIP = knapsack( None )
  best = MIP.val_objective()
  check( MIP.status == MIPSLV.OPTIMAL and MIP.solution_count == 1 and refused( lambda: MIP.val_variable( G.PX[0], 1 ) ),
         "POOLSIZE = 1: one solution, the best, optimum " + str( best ) )
  MIP = knapsack( 10 )
  npool = MIP.solution_count
  pts = [ [ MIP.val_variable( x, k ) for x in G.PX ] for k in range( npool ) ]
  ok = all( all( abs( v - round( v ) ) <= 1e-5 for v in x ) and sum( wi*xi for wi, xi in zip( w, x ) ) <= W + 1e-6
            and sum( ci*xi for ci, xi in zip( c, x ) ) <= best + 1e-6 for x in pts )
  check( MIP.status == MIPSLV.OPTIMAL and 1 <= npool <= 10 and near( sum( ci*xi for ci, xi in zip( c, pts[0] ) ), best ) and ok
         and refused( lambda: MIP.val_variable( G.PX[0], npool ) ),
         "POOLSIZE = 10: " + str( npool ) + " solution(s), the best first, all feasible and integer, none better; values "
         + ", ".join( "%g" % sum( ci*xi for ci, xi in zip( c, x ) ) for x in pts ) )
  MIP = knapsack( 2 )
  check( MIP.solution_count == min( npool, 2 ), "POOLSIZE = 2: " + str( MIP.solution_count ) + " solution(s)" )
  # An LP: its solution only
  L = image_lp()
  LP = MIPSLV()
  configure( LP, solver )
  LP.options.POOLSIZE = 10
  LP.set_cuts( L.IMG )
  LP.set_objective( L.PF[0], LP.MAX )
  LP.add_constraint( L.PF[1], LP.LE, 5. )
  LP.solve()
  check( LP.status == MIPSLV.OPTIMAL and LP.solution_count == 1 and near( LP.val_variable( L.PX[1], 0 ), 5. ),
         "LP with POOLSIZE = 10: one solution" )
  # No solution: none
  LP.add_constraint( L.PF[1], LP.GE, 20. )
  LP.solve()
  check( LP.solution_count == 0, "infeasible LP: no solution" )

def test_safe( solver ):
  # Safe bounds (options.SAFEBND): bound and infeasibility of an LP checked after the solve
  print( solver.name + ", safe bounds" )
  check( MIPSLV.Options().SAFEBND == MIPSLV.NOSAFE and MIPSLV.Options().SAFEPOLISH and near( MIPSLV.Options().SAFEBKOFF, 1e-6 ),
         "no safe bounds by default" )
  G = image_lp()
  MIP = MIPSLV(); configure( MIP, solver )
  MIP.set_cuts( G.IMG ); MIP.set_objective( G.PF[0], MIP.MAX ); MIP.add_constraint( G.PF[1], MIP.LE, 7. )
  MIP.solve()
  ref = MIP.bnd_objective()
  check( MIP.status == MIPSLV.OPTIMAL and not MIP.bound_proven and MIP.bound_correction == 0., "NOSAFE: bound %g not proven" % ref )
  MIP.options.SAFEBND = MIPSLV.SAFELP
  MIP.solve()
  check( MIP.status == MIPSLV.OPTIMAL and MIP.bound_proven and ref - 1e-9 <= MIP.bnd_objective() <= ref + 1e-6 * ( 1. + abs( ref ) )
         and MIP.bound_correction <= 1e-6 * ( 1. + abs( ref ) ),
         "SAFELP: bound of the LP proven, on the safe side: %.12g (correction %.1e)" % ( MIP.bnd_objective(), MIP.bound_correction ) )
  MIP.set_objective_floor( ref - 1. ); MIP.solve()
  check( near( MIP.bnd_objective(), ref - 1. ) and not MIP.bound_proven, "tighter bound known for the problem returned" )
  MIP.set_objective( G.PF[0], MIP.MAX ); MIP.solve()
  check( near( MIP.bnd_objective(), ref ) and MIP.bound_proven, "and dropped when the objective is set again" )
  MIP.add_constraint( G.PF[1], MIP.GE, 20. ); MIP.solve()
  check( MIP.status == MIPSLV.INFEASIBLE and MIP.bound_proven, "infeasible LP: infeasibility proven" )
  # MIP: bound of the solver backed off (SAFELP), bound of the continuous relaxation (SAFEALL)
  G = image_ip()
  MIP = MIPSLV(); configure( MIP, solver ); MIP.options.SAFEBND = MIPSLV.SAFELP
  MIP.set_cuts( G.IMG ); MIP.set_objective( G.PF[0], MIP.MAX ); MIP.add_constraint( G.PF[1], MIP.LE, 7. )
  MIP.solve()
  check( MIP.status == MIPSLV.OPTIMAL and not MIP.bound_proven and 3. < MIP.bnd_objective() <= 3. + 1e-5,
         "SAFELP, MIP: bound %.9g backed off from 3, not proven" % MIP.bnd_objective() )
  MIP.options.SAFEBND = MIPSLV.SAFEALL
  MIP.set_cuts( G.IMG ); MIP.set_objective( G.PF[0], MIP.MAX ); MIP.add_constraint( G.PF[1], MIP.LE, 7. )
  MIP.solve()
  check( MIP.status == MIPSLV.OPTIMAL and MIP.bound_proven and near( MIP.bnd_objective(), 3.5 ),
         "SAFEALL, MIP: proven bound %.9g of the continuous relaxation" % MIP.bnd_objective() )

def test_sos( solver ):
  # Special ordered sets (PolImg BREAKPOINT_TYPE = SOS2): left out of the continuous relaxation, with CONTRELAX
  # or the safe bounds SAFEALL, which is then an LP -- also for HiGHS, which has no SOS constraints and refuses
  # the MIP. x^2 - 2.5 x on [0,3] with breakpoints at 1 and 2: maximum 1.5 at x = 3
  print( solver.name + ", SOS constraints" )
  DAG = pymc.FFGraph()
  IMG = pymc.PolImg()
  IMG.options.BREAKPOINT_TYPE = pymc.PolImg.Options.SOS2
  X  = [ pymc.FFVar( DAG, "X0" ) ]
  PX = [ pymc.PolVar( IMG, X[0], I( 0., 3. ), True ) ]
  for b in ( 1., 2. ): PX[0].add_breakpt( b )
  PF = DAG.eval( [ pymc.sqr( X[0] ) - 2.5 * X[0] ], X, PX )
  IMG.generate_cuts( PF )
  res = {}
  for mode in ( "MIP", "CONTRELAX", "SAFEALL" ):
    MIP = MIPSLV(); configure( MIP, solver )
    MIP.options.CONTRELAX = ( mode == "CONTRELAX" )
    if mode == "SAFEALL": MIP.options.SAFEBND = MIPSLV.SAFEALL
    try:
      MIP.set_cuts( IMG ); MIP.set_objective( PF[0], MIP.MAX ); MIP.solve()
      res[mode] = ( MIP.status, MIP.bnd_objective(), MIP.bound_proven )
    except RuntimeError:
      res[mode] = None
    MIP.terminate()
  rel, saf, mip = res["CONTRELAX"], res["SAFEALL"], res["MIP"]
  check( rel is not None and rel[0] == MIPSLV.OPTIMAL and rel[1] >= 1.5 - 1e-6,
         "CONTRELAX: the SOS2 constraints left out, bound %s of the relaxation" % ( rel[1] if rel else "-" ) )
  check( saf is not None and saf[0] == MIPSLV.OPTIMAL and saf[2] and near( saf[1], rel[1] if rel else float( "nan" ) ),
         "SAFEALL: an LP, its bound %s proven" % ( saf[1] if saf else "-" ) )
  if solver.name == "HIGHS":
    check( mip is None, "MIP with SOS2 constraints refused by HiGHS" )
  else:
    check( mip is not None and mip[0] == MIPSLV.OPTIMAL and near( mip[1], 1.5 )
           and ( rel is None or mip[1] <= rel[1] + 1e-6 ),
           "MIP with SOS2 constraints: maximum %s (1.5), below that of the relaxation" % ( mip[1] if mip else "-" ) )

def test_options():
  # Options of a MIP solver over mc::Interval, as held by other classes (e.g. the options
  # SELIM.MIPSLV of MINLPREF): the class MIPSLV.Options itself if this module is built with
  # mc::Interval, else MIPSLV.Options_Interval, with conversions from and to MIPSLV.Options
  if not hasattr( MIPSLV, "Options_Interval" ):
    print( "options: a single class (module built with mc::Interval)" )
    return
  print( "options over another interval type" )
  O, OI = MIPSLV.Options, MIPSLV.Options_Interval
  a = O(); a.FEASTOL = 3e-8; a.SAFEBND = MIPSLV.SAFEALL; a.OUTPUTFILE = "x.lp"; a.MAXTHREAD = 3
  sub = [ n for n in ( "GUROBI", "CPLEX", "HIGHS" ) if hasattr( a, n ) ]
  for n in sub: getattr( a, n ).FEASTOL = 7e-9; getattr( a, n ).OUTPUTFILE = n
  if sub: a.SOLVER = getattr( MIPSLV, sub[-1] )
  b = OI( a )
  check( b.FEASTOL == 3e-8 and b.SAFEBND == MIPSLV.SAFEALL and b.OUTPUTFILE == "x.lp" and b.MAXTHREAD == 3 and b.SOLVER == a.SOLVER
         and all( getattr( b, n ).FEASTOL == 7e-9 and getattr( b, n ).OUTPUTFILE == n for n in sub ),
         "Options_Interval constructed from Options, solver options and enumerations included" )
  b.MIPRELGAP = 0.5; b.SAFEBND = MIPSLV.SAFELP
  for n in sub: getattr( b, n ).DISPLEVEL = 4
  c = O( b )
  check( c.MIPRELGAP == 0.5 and c.SAFEBND == MIPSLV.SAFELP and c.FEASTOL == 3e-8 and all( getattr( c, n ).DISPLEVEL == 4 for n in sub ),
         "and Options from Options_Interval" )
  for n in sub:
    so = type( getattr( b, n ) )( getattr( a, n ) )
    check( type( so ).__name__ == "Options" + n + "_Interval" and so.FEASTOL == 7e-9, "Options" + n + "_Interval constructed from Options" + n )

for n in names:
  if n not in [ s.name for s in all_solvers ]:
    sys.exit( "Unknown solver " + n + "; usage: check_MIPSLV.py [GUROBI] [CPLEX] [HIGHS]" )
available = MIPSLV.available_solvers()
print( "Solvers:", "  ".join( s.name + ( " [off]" if not MIPSLV.available( s ) else " [on]" if not names or s.name in names else " [on, not tested]" ) for s in all_solvers ) )
check( available == [ s for s in all_solvers if MIPSLV.available( s ) ], "available_solvers() consistent with available()" )
check( all( ( MIPSLV.unavailable_reason( s ) == "" ) == MIPSLV.available( s ) for s in all_solvers ),
       "unavailable_reason() empty exactly for the available solvers" )
check( MIPSLV.Options().SOLVER == default_solver(),
       "default solver " + default_solver().name + ": the first available"
       + ( ", the Community Edition of CPLEX after HIGHS" if canon.build_info().get( "cplex", {} ).get( "community" ) else "" ) )

# A solver that cannot start a model here (e.g. no licence) is skipped
usable = []
for solver in available:
  if names and solver.name not in names: continue
  MIP = MIPSLV()
  configure( MIP, solver )
  try:
    MIP.reset()
    usable.append( solver )
  except RuntimeError as e:
    print( solver.name + ": SKIPPED, cannot start a model\n        ", e )
    check( not MIP.has_model, "no model left" )

for solver in all_solvers:
  if not MIPSLV.available( solver ): test_unavailable( solver, usable )
for solver in usable: test_solver( solver )
for solver in usable: test_safe( solver )
for solver in usable: test_pool( solver )
for solver in usable: test_sos( solver )
if usable: test_change( usable )
test_options()

if not usable and not nfail:
  print( "SKIPPED: no solver to test" )
  sys.exit( 77 )
print( "PASSED" if not nfail else "FAILED: " + str( nfail ) )
sys.exit( nfail )
