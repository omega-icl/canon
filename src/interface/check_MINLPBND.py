# Tests for the Python binding of mc::MINLPBND: polyhedral relaxations of a factorable MINLP, on
# the model as reformulated with the methods of MINLPREF. For each model and configuration, with
# the known optimum (x*, f*):
#  - x* is feasible in the reformulation, with the objective f*
#  - the relaxation bound is not above f*
#  - the relaxation is feasible at x*, with a value not above f*
#  - the relaxation refined with breakpoints still gives a bound not above f*
#  - the box after bound tightening contains x*, and the bound in that box is not above f*
#  - a copy gives a bound not above f*
# The same models and configurations as in test/MINLPBND/check_MINLPBND.cpp.
#
# Usage: python3 check_MINLPBND.py [GUROBI|CPLEX|HIGHS] [SAFELP|SAFEALL|NOSAFE] [configuration]
# (default: first MIP solver in this build, the safe bounds of MINLPBND, all configurations).
# Without safe bounds (NOSAFE), an LP solver may return a wrong optimum within its tolerances on a
# badly scaled model, and checks may fail on TUNC29.
# The MC++ module is imported as pymcpp, or pymc if pymcpp is not found; the models and helpers
# are those of check_MINLPREF.py, in the same directory.
# Exits with the number of failed checks, or 77 if no MIP solver is available.

import copy, gc, math, os, sys, tempfile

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
from check_MINLPREF import MODELS, check, failures, near, refused, mip_solver, full_point, reformulation_at, in_box

MINLPBND = canon.MINLPBND
MIPSLV   = canon.MIPSLV
INF      = canon.BASEOPT.INF

slv  = mip_solver( sys.argv )
safe = None
only = None
for a in sys.argv[1:]:
  if a in ( "NOSAFE", "SAFELP", "SAFEALL" ): safe = getattr( MIPSLV, a )
  elif a not in ( "GUROBI", "CPLEX", "HIGHS" ): only = a

def setopt( B ):
  B.options.DISPLEVEL = 0
  B.options.MIPSLV.DISPLEVEL = 0
  B.options.MIPSLV.SOLVER = slv
  B.options.SELIM.MIPSLV.SOLVER = slv
  B.options.SRED.MIPSLV.SOLVER = slv
  if safe is not None: B.options.MIPSLV.SAFEBND = safe

def solved( stat ):
  return stat in ( MIPSLV.OPTIMAL, MIPSLV.SUBOPTIMAL )

def bound( B, stat ):
  return B.relax_solver.bnd_objective() if solved( stat ) else -1e30

def value( B, stat ):
  # optimal value of the relaxation as the solver reports it, not proven
  return B.relax_solver.val_objective() if solved( stat ) else -1e30

def relax( B, tag, fstar, tol=1e-5, **args ):
  stat = B.relax_model( **args )
  lb = bound( B, stat )
  print( "        %s: status %s, bound %.8g" % ( tag, stat.name, lb ) )
  check( solved( stat ) and lb <= fstar + tol * max( 1., abs( fstar ) ), tag + " bound <= f*" )
  return lb

def configurations():
  O = MINLPBND.Options
  def drl( B ): B.setup()
  def scdrl( B ): B.options.RELAXMETH = { O.SCDRL }; B.options.SCMODPROP = 3; B.setup()
  def scq( B ): B.options.RELAXMETH = { O.SCQ }; B.options.SCMODPROP = 3; B.setup()
  def drl_scdrl( B ): B.options.RELAXMETH = { O.DRL, O.SCDRL }; B.options.SCMODPROP = 3; B.setup()
  def nco( B ): B.options.NCOCUTS = True; B.setup()
  def lift( B ): B.setup(); B.propagate_bounds(); B.lift_polynomial_subexpressions( True )
  def lift_quad( B ): lift( B ); B.flatten_linear_functions( True ); B.quadratize_polynomial_functions( True )
  def quad_drlq( B ):
    B.options.RELAXMETH = { O.DRLQ }; B.setup(); B.propagate_bounds(); B.quadratize_polynomial_functions( False )
  def lift_quad_drlq( B ): B.options.RELAXMETH = { O.DRLQ }; lift_quad( B )
  def drlq_scdrl( B ):
    B.options.RELAXMETH = { O.DRLQ, O.SCDRL }; B.options.SCMODPROP = 3
    B.setup(); B.propagate_bounds(); B.quadratize_polynomial_functions( False )
  def elim( B ):
    B.options.SELIM.ELIMMLIN = True; B.setup(); B.propagate_bounds(); B.eliminate_invertible_constraints( True )
  def elim_gs( B ): B.options.ELIMGSBND = True; elim( B )
  def elim_gs_ipow( B ):
    B.options.SELIM.ELIMNLIN = { pymc.FFInv.Options.IPOW, pymc.FFInv.Options.SQRT }
    B.options.ELIMLINPREF = False; elim_gs( B )
  def red( B ): B.setup(); B.propagate_bounds(); B.append_reduction_constraints( True )
  def red_elim( B ): B.options.REDELIM = True; red( B )
  return { "DRL": drl, "SCDRL": scdrl, "SCQ": scq, "DRL+SCDRL": drl_scdrl, "NCO": nco, "LIFT": lift,
           "LIFT+QUAD": lift_quad, "QUAD(false)+DRLQ": quad_drlq, "LIFT+QUAD+DRLQ": lift_quad_drlq,
           "DRLQ+SCDRL": drlq_scdrl, "ELIM": elim, "ELIM+GS": elim_gs, "ELIM+GS+IPOW": elim_gs_ipow,
           "RED": red, "RED+ELIM": red_elim }

def main():
  if slv is None or not MIPSLV.available( slv ):
    print( "no MIP solver available" )
    return 77
  print( "MIP solver:", slv.name, " safe bounds:", ( safe if safe is not None else MINLPBND.Options().MIPSLV.SAFEBND ).name )
  check( MINLPBND.Options().MIPSLV.SAFEBND == MIPSLV.SAFELP and MIPSLV.Options().SAFEBND == MIPSLV.NOSAFE,
         "safe bounds by default in MINLPBND (SAFELP), not in MIPSLV (NOSAFE)" )

  for name, ( build, fstar, xstar, check_at ) in MODELS.items():
    print( "\n===", name )
    for tag, cfg in configurations().items():
      if only is not None and only != tag: continue
      print( "---", tag )
      B = MINLPBND(); setopt( B ); build( B )
      try:
        cfg( B )
        if tag != "NCO":
          viol, f = reformulation_at( B, xstar )
          check( viol < 2e-6 and near( f, fstar ), tag + " x* feasible in the reformulation (%d variables, %d functions)"
                 % ( len( B.variables ), len( B.functions ) ) )
        relax( B, tag + " relaxation", fstar )
        if check_at and tag != "NCO":
          stat = B.relax_eval( xstar )
          lb = bound( B, stat )
          print( "        %s: relaxation at x*: status %s, value %.8g" % ( tag, stat.name, lb ) )
          check( solved( stat ) and lb <= fstar + 1e-5 * max( 1., abs( fstar ) ), tag + " relaxation feasible at x*, with a value <= f*" )
        if tag in ( "DRL", "LIFT" ) and check_at:
          relax( B, tag + " relaxation with 2 refinements", fstar, nref=2 )
        stat, nred = B.reduce_bounds()
        print( "        %s: bound tightening: status %s, %d round(s)" % ( tag, stat.name, nred ) )
        check( solved( stat ), tag + " bound tightening status" )
        check( in_box( B, xstar ), tag + " box after bound tightening contains x*" )
        relax( B, tag + " relaxation after bound tightening", fstar, resetbnd=False )
        relax( copy.copy( B ), tag + " copy relaxation", fstar )
      except RuntimeError as e:
        check( False, tag + ": exception " + str( e ) )

  if only is not None:
    print( "\n%d check(s) failed" % failures() if failures() else "\nall checks passed" )
    return failures()

  print( "\n=== OPTIONS" )
  B = MINLPBND(); o = B.options
  check( o.RELAXMETH == { o.DRL } and o.OBBTMAX == 5 and o.OBBTCONT and o.SCMODPROP == 3 and o.SCPOLY.SQUAD.BASIS == o.SCPOLY.SQUAD.CHEB
         and o.SCPOLY.BASIS == o.SCPOLY.CHEB and o.SCPOLY.SCALE and o.SCPOLY.PRODUCT == o.SCPOLY.BILINEAR and o.SCPOLY.DCCUTS == 0
         and o.POLY.SQUAD.BASIS == o.POLY.SQUAD.MONOM and o.POLY.DCCUTS == 0 and not o.POLY.SQUADOPTIM
         and o.CPMAX == 20 and o.MIPSLV.DISPLEVEL == 0 and isinstance( o, canon.MINLPREF.Options ),
         "default options, those of MINLPREF included" )
  o.RELAXMETH = { o.DRLQ, o.SCQ }; o.OBBTMAX = 2; o.OBBTTHRES = 0.2; o.LINCTRSEP = True; o.SCMODDMAX = 10.
  o.MIPSLV.FEASTOL = 1e-8; o.MIPSLV.SAFEBND = MIPSLV.SAFEALL; o.POLIMG.BREAKPOINT_RTOL = 1e-4; o.SCMODEL.MIXED_IA = False
  o.SCPOLY.SQUAD.MIPSLV.TIMELIMIT = 7.; o.CPTHRES = 0.5
  o.SCPOLY.BASIS = o.SCPOLY.MONOM; o.SCPOLY.PRODUCT = o.SCPOLY.MULTILINEAR; o.SCPOLY.SCALE = False; o.SCPOLY.PSDCUTS = 1
  o.POLY.DCCUTS = 2; o.POLY.DCTOL = 1e-9; o.POLY.SQUAD.REDUC = True
  o = B.options
  check( o.RELAXMETH == { o.DRLQ, o.SCQ } and o.OBBTMAX == 2 and o.OBBTTHRES == 0.2 and o.LINCTRSEP and o.SCMODDMAX == 10.
         and o.MIPSLV.FEASTOL == 1e-8 and o.MIPSLV.SAFEBND == MIPSLV.SAFEALL and o.POLIMG.BREAKPOINT_RTOL == 1e-4
         and not o.SCMODEL.MIXED_IA and o.SCPOLY.SQUAD.MIPSLV.TIMELIMIT == 7. and o.CPTHRES == 0.5
         and o.SCPOLY.BASIS == o.SCPOLY.MONOM and o.SCPOLY.PRODUCT == o.SCPOLY.MULTILINEAR and not o.SCPOLY.SCALE and o.SCPOLY.PSDCUTS == 1
         and o.SCPOLY.DCCUTS == 0 and o.POLY.DCCUTS == 2 and o.POLY.DCTOL == 1e-9 and o.POLY.SQUAD.REDUC and not o.SCPOLY.SQUAD.REDUC
         and isinstance( o.POLY, canon.MINLPREF.OptionsPOLYREL ) and isinstance( o.SCPOLY, canon.MINLPREF.OptionsPOLYREL )
         and type( o.POLY ) is canon.MINLPREF.OptionsPOLY and type( o.SCPOLY ) is canon.MINLPBND.OptionsSCPOLY,
         "options set and read back, nested options and sets included" )
  B.options.SELIM.MIPSLV = B.options.MIPSLV
  check( B.options.SELIM.MIPSLV.FEASTOL == 1e-8 and B.options.SELIM.MIPSLV.SAFEBND == MIPSLV.SAFEALL,
         "MIPSLV options assigned to SELIM.MIPSLV" )
  o2 = MINLPBND.Options( B.options ); B.options.reset()
  check( o2.OBBTMAX == 2 and B.options.OBBTMAX == 5 and B.options.RELAXMETH == { o.DRL } and len( str( o2 ) ) > 0,
         "options copied, reset and displayed" )

  print( "\n=== SAFE BOUNDS" )
  build, fstar, xstar, _ = MODELS["HS071"]
  vals = {}
  for mode in ( MIPSLV.NOSAFE, MIPSLV.SAFELP, MIPSLV.SAFEALL ):
    B = MINLPBND(); setopt( B ); B.options.MIPSLV.SAFEBND = mode; build( B ); B.setup()
    s0 = B.relax_model(); S = B.relax_solver
    vals[mode] = ( S.bnd_objective(), S.bound_proven, S.bound_correction )
    s2 = B.relax_model( nref=2 )
    vals[mode] += ( S.bnd_objective(), S.bound_proven )
    print( "        %s: bound %.9g, proven %s, correction %.1e; with 2 refinements: bound %.9g, proven %s" % ( ( mode.name, ) + vals[mode] ) )
    check( solved( s0 ) and solved( s2 ) and vals[mode][0] <= fstar and vals[mode][3] <= fstar, mode.name + ": bounds <= f*" )
  check( not vals[MIPSLV.NOSAFE][1] and vals[MIPSLV.NOSAFE][2] == 0., "NOSAFE: bound of the LP relaxation not proven" )
  check( vals[MIPSLV.SAFELP][1] and near( vals[MIPSLV.SAFELP][0], vals[MIPSLV.NOSAFE][0], 1e-5 ), "SAFELP: bound of the LP relaxation proven, close to the solver's" )
  check( not vals[MIPSLV.SAFELP][4] and vals[MIPSLV.SAFELP][3] >= vals[MIPSLV.SAFELP][0] - 1e-9,
         "SAFELP: bound of the refined (MIP) relaxation not proven, and not below the proven LP bound" )
  check( vals[MIPSLV.SAFEALL][1] and near( vals[MIPSLV.SAFEALL][3], vals[MIPSLV.SAFEALL][0], 1e-6 ),
         "SAFEALL: integer variables relaxed, the refined relaxation gives the proven LP bound" )

  print( "\n=== RELAXATION SOLVER, BOXES AND INCUMBENT" )
  B = MINLPBND(); setopt( B ); build( B ); B.setup()
  stat = B.relax_model(); S = B.relax_solver
  xrel = [ S.val_variable( V ) for V in B.variables ]
  check( solved( stat ) and S.status == stat and isinstance( S, MIPSLV ) and near( S.val_objective(), S.bnd_objective(), 1e-5 )
         and all( 1. - 1e-6 <= x <= 5. + 1e-6 for x in xrel ), "solution of the relaxation read from the solver: " + str( [ round( x, 4 ) for x in xrel ] ) )
  lb0 = S.bnd_objective()
  I = pymc.Interval
  X = [ I( max( 1., x - 0.25 ), min( 5., x + 0.25 ) ) for x in xstar ]
  stat = B.relax_model( X )
  check( solved( stat ) and lb0 <= S.bnd_objective() <= fstar + 1e-5, "bound in a box around x* tighter: %.8g" % S.bnd_objective() )
  check( all( b.l >= Xi.l - 1e-9 and b.u <= Xi.u + 1e-9 for b, Xi in zip( B.variable_bounds, X ) ), "variable bounds within that box" )
  stat = B.relax_model( inc=fstar + 1., xinc=xstar )
  check( solved( stat ) and S.bnd_objective() <= fstar + 1e-5, "relaxation with an incumbent value and point" )
  stat = B.relax_model( inc=10. )
  check( stat == MIPSLV.INFEASIBLE, "relaxation with an incumbent value below the bound: " + stat.name )
  stat, nred = B.reduce_bounds( inc=fstar + 1e-3 )
  check( solved( stat ) and in_box( B, xstar ) and any( b.u - b.l < 4. - 1e-6 for b in B.variable_bounds ),
         "bound tightening with the incumbent value f* reduces the box, which contains x* (%d round(s))" % nred )
  stat, nred = B.reduce_bounds( [ I(1,1.1), I(1,1.1), I(1,1.1), I(1,1.1) ] )
  check( stat == MIPSLV.INFEASIBLE, "bound tightening in an infeasible box: " + stat.name )
  check( B.propagate_bounds() and B.bounded_domain( 10., pymc.FFDep.TYPE.P ) and not B.bounded_domain( 1e-3, pymc.FFDep.TYPE.P ),
         "bounded_domain: ranges of the variables in polynomial terms narrower than 10, not than 1e-3" )
  st = B.stats
  check( st.total_slvmip > 0 and st.walltime_slvmip >= 0. and st.walltime_polimg >= 0. and "MIP SOLVE" in str( st ),
         "statistics: %d MIP models solved" % st.total_slvmip )
  B.setup()
  check( B.stats.total_slvmip == 0, "statistics reset at setup" )
  B.relax_model(); B.init_polrelax(); B.update_polrelax(); B.refine_polrelax( xstar )
  check( True, "polyhedral relaxation set, updated and refined directly" )

  print( "\n=== REFUSALS" )
  B = MINLPBND(); setopt( B )
  check( refused( lambda: B.relax_model(), disp=True ), "relax_model before setup refused" )
  check( refused( lambda: B.reduce_bounds() ), "reduce_bounds before setup refused" )
  build( B ); B.setup()
  check( refused( lambda: B.relax_model( [ I(1,2) ] ), ValueError, True ), "box of the wrong size refused" )
  check( refused( lambda: B.relax_eval( [ 1., 2. ] ), ValueError, True ), "point of the wrong size refused" )
  check( refused( lambda: B.relax_model( xinc=[ 1. ] ), ValueError ), "incumbent point of the wrong size refused" )
  check( refused( lambda: B.relax_model( par=[ 1. ] ), ValueError ), "parameter values without parameters refused" )
  unavailable = [ s for s in ( MIPSLV.GUROBI, MIPSLV.CPLEX, MIPSLV.HIGHS ) if not MIPSLV.available( s ) ]
  if unavailable:
    B.options.MIPSLV.SOLVER = unavailable[0]
    check( refused( lambda: B.relax_model(), disp=True ), "MIP solver " + unavailable[0].name + " not in this build: refused" )
    B.options.MIPSLV.SOLVER = slv
    check( solved( B.relax_model() ), "then solved with " + slv.name )
  B.options.NCOCUTS = True; B.setup(); B.lift_polynomial_subexpressions( True )
  check( refused( lambda: B.relax_eval( xstar ), ValueError, True ), "point of the original variables refused with optimality cuts" )

  print( "\n=== PARAMETERS" )
  # min (x-p)^2 + y + exp(p*x)/10  s.t.  x*y >= 1,  x in [0.5,2], y in [0.5,4], with the optimum
  # for each value of the parameter p located on a grid of the curve x*y = 1
  def fpar( x, y, p ): return (x-p)**2 + y + math.exp( p*x )/10.
  def model_par( B ):
    DAG = pymc.FFGraph()
    x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" ); p = pymc.FFVar( DAG, "p" )
    B.set_dag( DAG )
    B.add_decision( [x], 0.5, 2., 0 ); B.add_decision( [y], 0.5, 4., 0 ); B.add_parameter( [p] )
    B.set_objective( B.MIN, pymc.sqr( x - p ) + y + pymc.exp( p*x )/10. ); B.add_constraint( B.GE, x*y - 1 )
  O = MINLPBND.Options
  for tag, meth in ( ( "DRL", { O.DRL } ), ( "SCDRL", { O.SCDRL } ), ( "SCQ", { O.SCQ } ) ):
    B = MINLPBND(); setopt( B ); model_par( B ); B.options.RELAXMETH = meth; B.setup()
    if tag == "DRL": check( refused( lambda: B.relax_model(), disp=True ), "relaxation without parameter values refused" )
    for pv in ( 1., 2. ):
      fs, xs = min( ( fpar( xv, max( 0.5, 1./xv ), pv ), xv ) for xv in ( 0.5 + 1.5*i/3000. for i in range( 3001 ) ) )
      stat = B.relax_model( par=[ pv ] ); lb = bound( B, stat )
      stat2, nred = B.reduce_bounds( par=[ pv ], inc=fs )
      check( solved( stat ) and fs - 1. <= lb <= fs + 1e-6 and solved( stat2 ) and in_box( B, [ xs, max( 0.5, 1./xs ) ], 1e-3 ),
             "%s, p = %g: bound %.6g <= f* = %.6g; bound tightening with the incumbent value keeps x*" % ( tag, pv, lb, fs ) )

  # Quadratization with parameters: the parameter is in the coefficients of the quadratic forms,
  # which are computed once. For each value of the parameter the bound must be the one obtained
  # with that number in the model
  def fpar2( x, y, p ): return p*x**3*y + (x-p)**2 + y - p*x*y*y
  def model_par2( B, num=None ):
    DAG = pymc.FFGraph()
    x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" )
    B.set_dag( DAG ); B.add_decision( [x], 0.5, 2., 0 ); B.add_decision( [y], 0.5, 4., 0 )
    if num is None:
      p = pymc.FFVar( DAG, "p" ); B.add_parameter( [p] )
    else:
      p = num
    B.set_objective( B.MIN, p*x*x*x*y + pymc.sqr( x - p ) + y - p*x*y*y ); B.add_constraint( B.GE, x*y - 1 )
  def quad_drlq( B, add2dag ): B.options.RELAXMETH = { O.DRLQ }; B.setup(); B.quadratize_polynomial_functions( add2dag )
  def lift_quad_drlq( B, add2dag ):
    B.options.RELAXMETH = { O.DRLQ }; B.setup(); B.lift_polynomial_subexpressions( True ); B.flatten_linear_functions( True )
    B.quadratize_polynomial_functions( add2dag )
  for tag, cfg, add2dag in ( ( "QUAD+DRLQ", quad_drlq, True ), ( "QUAD(false)+DRLQ", quad_drlq, False ), ( "LIFT+QUAD+DRLQ", lift_quad_drlq, True ) ):
    B = MINLPBND(); setopt( B ); model_par2( B ); cfg( B, add2dag )
    if tag == "QUAD+DRLQ": check( refused( lambda: B.relax_model(), disp=True ), "quadratized model: relaxation without parameter values refused" )
    for pv in ( 1., 2., -0.5, 0. ):
      fs = min( fpar2( xv, yv, pv ) for xv in ( 0.5 + 1.5*i/150. for i in range( 151 ) ) for yv in ( 0.5 + 3.5*j/175. for j in range( 176 ) ) if xv*yv >= 1. )
      lb = bound( B, B.relax_model( par=[ pv ] ) )
      N = MINLPBND(); setopt( N ); model_par2( N, pv ); cfg( N, add2dag ); lbn = bound( N, N.relax_model() )
      # (same number of variables too, except with the number 0, which removes terms from the model)
      check( lb <= fs + 1e-6 and near( lb, lbn, 1e-6 ) and ( len( B.variables ) == len( N.variables ) or pv == 0. ),
             "%s, p = %g: bound %.8g <= f* = %.6g, equal to the bound with the number in the model (%.8g)" % ( tag, pv, lb, fs, lbn ) )

  print( "\n=== DC CUTS" )
  # Quadratic cuts with the eigenvalue decomposition of the quadratic forms (POLY.DCCUTS for the
  # polynomial functions, SCPOLY.DCCUTS for the Chebyshev models; 1: in place of the products): the
  # bound stays below f*, and is not below the bound without these cuts beyond the tolerances;
  # the relaxation is feasible at x*
  cfgs = configurations()
  for name, ( build, fstar, xstar, check_at ) in MODELS.items():
    for tag in ( "QUAD(false)+DRLQ", "LIFT+QUAD+DRLQ", "SCQ" ):
      if only is not None and only != tag: continue
      # the proven bound stays below f*, and the optimal value, as the solver reports it, is not
      # below the value without DC cuts: the proven bound is recovered from the multipliers of the
      # solver, and on a badly scaled relaxation can be well below the optimal value while valid
      lbs = {}; vals = {}; feas = True
      for dc in ( False, True ):
        B = MINLPBND(); setopt( B ); build( B ); B.options.POLY.DCCUTS = B.options.SCPOLY.DCCUTS = int( dc )
        try:
          cfgs[tag]( B )
          stat = B.relax_model()
          lbs[dc] = bound( B, stat ); vals[dc] = value( B, stat )
          if dc and check_at:
            stat = B.relax_eval( xstar )
            feas = solved( stat ) and bound( B, stat ) <= fstar + 1e-5 * max( 1., abs( fstar ) )
        except RuntimeError as e:
          print( "        exception", e ); lbs[dc] = vals[dc] = 1e30
      tol = 1e-5 * max( 1., abs( fstar ) )
      check( lbs[True] <= fstar + tol and vals[True] >= vals[False] - tol and feas,
             "%s, %s with DC cuts: bound %.8g <= f* = %.8g, value %.8g not below the value without them (%.8g)%s"
             % ( name, tag, lbs[True], fstar, vals[True], vals[False], "; relaxation feasible at x*" if check_at else "" ) )
  lbs = {}
  for dc in ( False, True ):
    B = MINLPBND(); setopt( B ); model_par( B ); B.options.SCPOLY.DCCUTS = int( dc ); B.options.RELAXMETH = { O.SCQ }; B.setup()
    lbs[dc] = bound( B, B.relax_model( par=[ 2. ] ) )
  check( lbs[True] > lbs[False] + 1e-3 and lbs[True] <= 2.57512 + 1e-5,
         "parametric model, SCQ with p = 2: the DC cuts raise the bound from %.6g to %.6g <= f* = 2.57512" % ( lbs[False], lbs[True] ) )
  # the relaxation can be rebuilt any number of times
  B = MINLPBND(); setopt( B ); MODELS["HS071"][0]( B ); B.options.POLY.DCCUTS = 1; cfgs["QUAD(false)+DRLQ"]( B )
  rep = [ bound( B, B.relax_model() ) for k in range( 3 ) ]
  stat, nred = B.reduce_bounds()
  rep.append( bound( B, B.relax_model( resetbnd=False ) ) )
  check( near( rep[0], rep[1], 1e-9 ) and near( rep[0], rep[2], 1e-9 ) and solved( stat ) and rep[3] >= rep[0] - 1e-6 and rep[3] <= MODELS["HS071"][1] + 1e-5,
         "HS071 with DC cuts: same bound from repeated relaxations (%.8g); bound tightening, then %.8g" % ( rep[0], rep[3] ) )
  # Eigen-terms with a negligible eigenvalue are not given a variable and cuts (DCTOL, relative
  # to the largest eigenvalue of the quadratic form): same optimal value as with all the eigen-terms
  # (0) and a smaller model, counted in lines of the model file. With a tolerance that also neglects
  # eigen-terms that matter, the relaxation remains valid since their range is accounted for. No
  # limit on the width of the eigen-terms here (DCMAXRATIO), which would leave EX6_1_4 without
  # DC cuts, unless a ratio is given
  def dc_tol( build, tag, tol, xstar=None, par=None, ratio=INF, dc=True, val=False ):
    B = MINLPBND(); setopt( B ); build( B ); B.options.POLY.DCCUTS = B.options.SCPOLY.DCCUTS = int( dc )
    if tol is not None: B.options.POLY.DCTOL = B.options.SCPOLY.DCTOL = tol
    if ratio is not None: B.options.POLY.DCMAXRATIO = B.options.SCPOLY.DCMAXRATIO = ratio
    lp = os.path.join( tmpdir, "dc.lp" ); B.options.MIPSLV.OUTPUTFILE = lp
    cfgs[tag]( B ) if tag in cfgs else B.setup()
    stat = B.relax_model() if par is None else B.relax_model( par=par )
    lb = value( B, stat ) if val else bound( B, stat )
    with open( lp ) as f: size = sum( 1 for line in f )
    os.remove( lp )
    feas = True
    if xstar is not None:
      B.options.MIPSLV.OUTPUTFILE = ""
      stat = B.relax_eval( xstar ); feas = solved( stat )
    return lb, size, feas
  check( MINLPBND().options.POLY.DCTOL == 1e-12 and MINLPBND().options.SCPOLY.DCTOL == 1e-12, "POLY.DCTOL and SCPOLY.DCTOL are 1e-12 by default" )
  tmpdir = tempfile.mkdtemp()
  for name, tag in ( ( "HS071", "QUAD(false)+DRLQ" ), ( "HS071", "SCQ" ), ( "EX6_1_4", "QUAD(false)+DRLQ" ), ( "EX6_1_4", "SCQ" ), ( "TUNC29", "SCQ" ) ):
    if only is not None and only != tag: continue
    build, fstar, xstar, check_at = MODELS[name]
    tol = 1e-5 * max( 1., abs( fstar ) )
    lb0, size0, _ = dc_tol( build, tag, 0., val=True )
    lbd, sized, feasd = dc_tol( build, tag, None, xstar if check_at else None, val=True )
    check( abs( lbd - lb0 ) <= tol and sized < size0 and feasd,
           "%s, %s: value %.8g without the negligible eigen-terms, %.8g with all of them; model of %d lines instead of %d"
           % ( name, tag, lbd, lb0, sized, size0 ) )
    res = [ dc_tol( build, tag, t, xstar if check_at else None ) for t in ( 1e-3, 0.3, 2. ) ]
    check( all( lb <= fstar + tol and feas for lb, size, feas in res ) and res[2][1] < sized and all( size <= sized for lb, size, feas in res ),
           "%s, %s with DCTOL 1e-3, 0.3 and 2: bounds %s <= f* = %.8g%s; models of %s lines"
           % ( name, tag, ", ".join( "%.8g" % r[0] for r in res ), fstar, ", relaxations feasible at x*" if check_at else "", ", ".join( "%d" % r[1] for r in res ) ) )
  # A quadratic form gets no DC cuts if one of its eigen-terms is much wider than the form itself
  # (DCMAXRATIO): HS071 keeps its DC cuts; EX6_1_4, whose eigen-terms are up to 1e5 times wider
  # than their forms, gets none, and its relaxation is then the one without DC cuts
  check( MINLPBND().options.POLY.DCMAXRATIO == 10. and MINLPBND().options.SCPOLY.DCMAXRATIO == 10., "POLY.DCMAXRATIO and SCPOLY.DCMAXRATIO are 10 by default" )
  for name in ( "HS071", "EX6_1_4", "TUNC29" ):
    tag = "QUAD(false)+DRLQ"
    if only is not None and only != tag: continue
    build, fstar, xstar, check_at = MODELS[name]
    tol = 1e-5 * max( 1., abs( fstar ) )
    lb0, size0, _ = dc_tol( build, tag, None, dc=False )
    lbd, sized, feasd = dc_tol( build, tag, None, xstar if check_at else None, ratio=None )
    lbi, sizei, _ = dc_tol( build, tag, None )
    ok = lbd <= fstar + tol and feasd and size0 <= sized <= sizei
    if name == "HS071":   ok = ok and sized == sizei and sized > size0
    if name == "EX6_1_4": ok = ok and sized == size0 and sizei > size0 and abs( lbd - lb0 ) <= tol
    check( ok, "%s, %s with DC cuts: model of %d lines, %d without limit on the width of the eigen-terms and %d without DC cuts; bound %.8g <= f* = %.8g%s"
               % ( name, tag, sized, sizei, size0, lbd, fstar, ", relaxation feasible at x*" if check_at else "" ) )
  def scq_par( B ): model_par( B ); B.options.RELAXMETH = { O.SCQ }
  res = [ dc_tol( scq_par, "", t, par=[ 2. ] )[0] for t in ( 0., None, 2. ) ]
  check( near( res[0], res[1], 1e-6 ) and res[1] > lbs[False] + 1e-3 and res[2] >= lbs[False] - 1e-6 and res[2] <= 2.57512 + 1e-5,
         "parametric model, SCQ with p = 2: bound %.6g without the negligible eigen-terms, %.6g with all of them; %.6g <= f* = 2.57512 with every eigen-term neglected" % ( res[1], res[0], res[2] ) )
  # Options of the polynomial parts of the Chebyshev models (SCPOLY): the products of SCDRL as chains
  # (default) or as multilinear terms, and the basis of SCDRL apart from that of the quadratic forms
  # of SCQ, reach the relaxations; sizes counted in lines of the model file
  def scpoly( meth, set ):
    def build( B ): MODELS["HS071"][0]( B ); B.options.RELAXMETH = { meth }; set( B.options.SCPOLY )
    return dc_tol( build, "", None, dc=False )[:2]
  def multi( P ): P.PRODUCT = P.MULTILINEAR
  def monom( P ): P.BASIS = P.MONOM
  def qmonom( P ): P.SQUAD.BASIS = P.SQUAD.MONOM
  def none( P ): pass
  fs = MODELS["HS071"][1]
  d0, dml, dm, dq = ( scpoly( O.SCDRL, f ) for f in ( none, multi, monom, qmonom ) )
  s0, sm, sb, sml = ( scpoly( O.SCQ, f ) for f in ( none, qmonom, monom, multi ) )
  check( all( r[0] <= fs + 1e-5 for r in ( d0, dml, dm, s0, sm ) ) and d0[1] < dml[1] and dm[1] != d0[1] and dq == d0
         and sm[1] != s0[1] and sb == s0 and sml == s0,
         "HS071: SCPOLY.PRODUCT (models of %d lines with chains, %d with multilinear terms) and SCPOLY.BASIS (%d in the monomial basis) act on SCDRL only; SCPOLY.SQUAD.BASIS (%d lines, %d in the monomial basis) on SCQ only; bounds <= f*"
         % ( d0[1], dml[1], dm[1], s0[1], sm[1] ) )
  os.rmdir( tmpdir )

  # Remainder of the Chebyshev models in the monomial basis (SCPOLY.BASIS for SCDRL, SCPOLY.SQUAD.BASIS
  # for SCQ): the polynomial converted to that basis keeps the remainder of the model. It was dropped,
  # and the bound was -2.50732 for f* = -2.8125 on the first model, -3.37403 for f* = -3.38906 on the
  # second, with SCDRL as with SCQ
  def model_rem( B, f, lo, up ):
    DAG = pymc.FFGraph(); x = pymc.FFVar( DAG, "x" )
    B.set_dag( DAG ); B.add_decision( [x], lo, up, 0 ); B.set_objective( B.MIN, f( x ) )
  for name, f, lo, up, fs in ( ( "x^2 - x^4 on [-1,1.5]", lambda x: pymc.sqr( x ) - pymc.pow( x, 4 ), -1., 1.5, -2.8125 ),
                               ( "2x - exp(x) on [0,2]", lambda x: 2.*x - pymc.exp( x ), 0., 2., 4. - math.exp( 2. ) ) ):
    lbs = []
    for meth, opt in ( ( O.SCDRL, none ), ( O.SCDRL, monom ), ( O.SCQ, none ), ( O.SCQ, qmonom ) ):
      B = MINLPBND(); setopt( B ); model_rem( B, f, lo, up )
      B.options.RELAXMETH = { meth }; B.options.SCMODPROP = 3; opt( B.options.SCPOLY ); B.setup()
      lbs.append( bound( B, B.relax_model() ) )
    check( all( fs - 1. <= lb <= fs + 1e-6 for lb in lbs ),
           "%s at order 3, f* = %.6g: SCDRL %.6g in the Chebyshev basis, %.6g in the monomial basis; SCQ %.6g, %.6g with the forms in the monomial basis"
           % ( ( name, fs ) + tuple( lbs ) ) )

  # The monomial basis in the model variables (SCPOLY.SCALE off) is refused in this release: MC++ 5.2.1 converts a
  # Chebyshev model in several variables to the model variables wrongly (corrected in MC++ 5.2.2). The basis that a
  # method does not use, and the Chebyshev basis, are not concerned
  def unscaled( meth, opt ):
    B = MINLPBND(); setopt( B ); model_rem( B, lambda x: pymc.sqr( x ) - pymc.pow( x, 4 ), -1., 1.5 )
    B.options.RELAXMETH = { meth }; B.options.SCMODPROP = 3; opt( B.options.SCPOLY ); B.options.SCPOLY.SCALE = False; B.setup()
    try: B.relax_model()
    except RuntimeError as e: return str( e )
    return ""
  why = [ unscaled( meth, opt ) for meth, opt in ( ( O.SCDRL, monom ), ( O.SCQ, qmonom ), ( O.SCDRL, none ), ( O.SCDRL, qmonom ), ( O.SCQ, monom ) ) ]
  print( "        ", why[0] )
  check( all( "SCPOLY.SCALE" in w and "refused" in w for w in why[:2] ) and why[2:] == [ "" ]*3,
         "SCPOLY.SCALE off: the monomial basis of SCDRL (SCPOLY.BASIS) and that of SCQ (SCPOLY.SQUAD.BASIS) refused, with a message that names the option; the Chebyshev basis, and the basis of the other method, accepted" )

  # Quadratic forms of the polynomial functions in the Chebyshev basis (POLY.SQUAD.BASIS, in the
  # model variables): DRLQ takes their monomials in the basis of the forms. It read them as powers,
  # and the bound of QLIN was -1.5625 for f* = -2
  for name in ( "QLIN", "QLIN2", "HS071" ):
    tag = "QUAD(false)+DRLQ"
    if only is not None and only != tag: continue
    build, fstar, xstar, check_at = MODELS[name]
    tol = 1e-5 * max( 1., abs( fstar ) )
    B = MINLPBND(); setopt( B ); build( B ); B.options.POLY.SQUAD.BASIS = B.options.POLY.SQUAD.CHEB
    cfgs[tag]( B )
    lb = bound( B, B.relax_model() )
    stat = B.relax_eval( xstar )
    check( lb <= fstar + tol and solved( stat ) and bound( B, stat ) <= fstar + tol,
           "%s, %s with the quadratic forms in the Chebyshev basis: bound %.8g <= f* = %.8g, relaxation feasible at x*" % ( name, tag, lb, fstar ) )

  # Reduction constraints in the reformulation: redcuts gives the order of the search, and its sign
  # the divisions. Model 1 has one reduction constraint at order 2, x1*y*(x1 + x2 - 1), and none at
  # order 1; model 2 has one with a division, (FT*x1 + FT*x2 - FT)/FT, and none without
  if only is None:
    print( "\n=== REDUCTION CONSTRAINTS IN THE REFORMULATION" )
    def red( model, redcuts ):
      B = MINLPBND(); setopt( B ); DAG = pymc.FFGraph()
      if model == 1:
        x1, x2, y = X = [ pymc.FFVar( DAG, n ) for n in ( "x1", "x2", "y" ) ]
        B.set_dag( DAG ); B.set_decision( X, 0.1, 2., 0 ); B.set_objective( B.MIN, y - x1 )
        B.add_constraint( B.EQ, x1 + x2 - 1. ); B.add_constraint( B.GE, x1*x1*y + 2.*x1*x2*y - x1*y - 0.2 )
      else:
        FT, F1, F2, x1, x2 = X = [ pymc.FFVar( DAG, n ) for n in ( "FT", "F1", "F2", "x1", "x2" ) ]
        B.set_dag( DAG ); B.set_decision( X, 0.1, 10., 0 ); B.set_objective( B.MIN, F1 + F2 - 2.*FT )
        B.add_constraint( B.EQ, x1*FT - F1 ); B.add_constraint( B.EQ, x2*FT - F2 ); B.add_constraint( B.EQ, x1*FT + x2*FT - FT )
      B.setup(); B.propagate_bounds(); n0 = len( B.functions )
      B.reformulate_model( -1, redcuts )   # the model as it is written
      return ( len( B.functions ) - n0, B.options.SRED.ORDER, B.options.SRED.NODIV )
    check( red( 1, 0 )[0] == 0 and red( 1, 1 ) == ( 0, 1, True ) and red( 1, 2 ) == ( 1, 2, True ) and red( 1, -2 ) == ( 1, 2, False ),
           "model 1: none with redcuts 0 or 1, one reduction constraint at order 2, without (2) and with (-2) divisions" )
    check( red( 2, 1 ) == ( 0, 1, True ) and red( 2, -1 ) == ( 1, 1, False ),
           "model 2: none with redcuts 1, one reduction constraint with divisions (-1)" )

  # The flattened functions are those of the model from then on, in the relaxation too, also when the
  # bounds were updated before the flattening -- the expression trees of the functions date from that
  # update. On [0,1]^2: sqr(x-y) has the bound 0 as written and -0.5 once expanded;
  # (x+y)*(x-y) - sqr(x) + sqr(y) + x has the bound -0.75 as written, and is x once flattened, a
  # linear function with the bound 0; and x + y subject to sqr(x-y) >= 0.25, of minimum 0.5, has the
  # bound 0 as written and 0.25 with the constraint expanded. Then the reformulation without
  # auxiliary variables (SLIFT.NOAUXIL): the factors are kept at level 1, where the functions are not
  # flattened, and expanded at level 3. Level 0 is level 1 without auxiliary variables whatever the
  # option holds, which it leaves as it was; level -1 is the model as it is written
  if only is None:
    print( "\n=== FLATTENING AND THE RELAXATION" )
    def flat( model, how=None, level=None, noaux=False ):
      B = MINLPBND(); setopt( B ); DAG = pymc.FFGraph()
      x, y = X = [ pymc.FFVar( DAG, n ) for n in ( "x", "y" ) ]
      B.set_dag( DAG ); B.set_decision( X, 0., 1., 0 )
      if model == 1:   B.set_objective( B.MIN, pymc.sqr( x - y ) )
      elif model == 2: B.set_objective( B.MIN, (x + y)*(x - y) - pymc.sqr( x ) + pymc.sqr( y ) + x )
      elif model == 4: B.set_objective( B.MIN, x*y*x - pymc.sqr( x )*y + x )   # one monomial written in two forms
      else:            B.set_objective( B.MIN, x + y ); B.add_constraint( B.GE, pymc.sqr( x - y ) - 0.25 )
      B.options.SLIFT.NOAUXIL = noaux
      B.setup()
      if how is not None:
        how( B ); B.flatten_linear_functions( True ); B.flatten_quadratic_functions( True ); B.flatten_polynomial_functions( True )
      if level is not None: B.reformulate_model( level, 0 )
      return ( bound( B, B.relax_model() ), len( B.variables ), B.problem_class, B.options.SLIFT.NOAUXIL )
    updated, propagated = ( lambda B: B.update_bounds() ), ( lambda B: B.propagate_bounds() )
    s0, s1, s2 = flat( 1 ), flat( 1, updated ), flat( 1, propagated )
    check( near( s0[0], 0. ) and near( s1[0], -0.5 ) and near( s2[0], -0.5 ),
           "sqr(x-y): bound %g as written, %g and %g flattened after the bounds were updated, propagated" % ( s0[0], s1[0], s2[0] ) )
    c0, c1, c2 = flat( 2 ), flat( 2, updated ), flat( 2, propagated )
    check( near( c0[0], -0.75 ) and c0[2] == pymc.FFDep.TYPE.Q and near( c1[0], 0. ) and c1[2] == pymc.FFDep.TYPE.L and near( c2[0], 0. ),
           "terms that cancel: bound %g as written, a quadratic model; %g flattened, a linear one" % ( c0[0], c1[0] ) )
    k0, k1 = flat( 3 ), flat( 3, updated )
    check( near( k0[0], 0. ) and near( k1[0], 0.25 ),
           "sqr(x-y) >= 0.25 in a constraint: bound %g as written, %g flattened" % ( k0[0], k1[0] ) )
    a1, a3, n1, n3 = flat( 1, level=1 ), flat( 1, level=3 ), flat( 1, level=1, noaux=True ), flat( 1, level=3, noaux=True )
    check( a1[1] > 2 and near( a1[0], 0. ) and n1[1] == 2 and near( n1[0], 0. ),
           "sqr(x-y) at level 1: factor kept with %d auxiliary variables, and without any (NOAUXIL), bounds %g, %g" % ( a1[1] - 2, a1[0], n1[0] ) )
    check( near( a3[0], -0.5 ) and n3[1] == 2 and near( n3[0], -0.5 ),
           "sqr(x-y) at level 3: expanded, bounds %g, %g (NOAUXIL)" % ( a3[0], n3[0] ) )
    m1, m3 = flat( 2, level=1, noaux=True ), flat( 2, level=3, noaux=True )
    check( m1[1] == 2 and near( m1[0], -0.75 ) and m3[1] == 2 and near( m3[0], 0. ),
           "terms that cancel, NOAUXIL: bound %g at level 1, factors kept; %g at level 3" % ( m1[0], m3[0] ) )
    z1, z2, w1, w2 = flat( 1, level=0 ), flat( 2, level=0 ), flat( 1, level=-1 ), flat( 2, level=-1 )
    check( z1[1] == 2 and near( z1[0], n1[0] ) and z2[1] == 2 and near( z2[0], m1[0] ) and z2[2] == m1[2] and not z1[3] and not z2[3],
           "level 0: level 1 without auxiliary variables (bounds %g, %g), with SLIFT.NOAUXIL left off" % ( z1[0], z2[0] ) )
    check( w1[:3] == s0[:3] and w2[:3] == c0[:3],
           "level -1: the model as it is written (bounds %g, %g)" % ( w1[0], w2[0] ) )
    r4, w4, z4 = flat( 4 ), flat( 4, level=-1 ), flat( 4, level=0 )
    check( r4[2] == pymc.FFDep.TYPE.P and w4[2] == pymc.FFDep.TYPE.P and z4[2] == pymc.FFDep.TYPE.L and z4[1] == 2,
           "x*y*x - sqr(x)*y + x: a polynomial model as written and at level -1, a linear one at level 0, where the two forms of the monomial are one" )

  # Refinement of the relaxation with breakpoints (refine_polrelax): number of breakpoints added,
  # bisection when the point of the relaxation is already a breakpoint, more breakpoints around the
  # point with BKPTDELTA, fewer with the original variables only (BKPTVARS), and the refined
  # relaxations remain valid
  if only is None or only == "DRL":
    print( "\n=== REFINEMENT" )
    build, fstar, xstar, check_at = MODELS["HS071"]
    tol = 1e-5 * max( 1., abs( fstar ) )
    def refined( delta, vars_ ):
      B = MINLPBND(); setopt( B ); build( B )
      B.options.BKPTDELTA = delta; B.options.BKPTVARS = vars_
      B.setup()
      lb0 = bound( B, B.relax_model() )
      n1 = B.refine_polrelax( resetcuts=False )  # at the point of the relaxation, cuts kept
      n2 = B.refine_polrelax()                   # the same point again: bisection
      lb2 = bound( B, B.relax_model( reinit=False ) )
      return n1, n2, lb0, lb2
    n1, n2, lb0, lb2 = refined( 0., O.ALLVARS )
    check( n1 > 0 and n2 > 0 and lb2 <= fstar + tol and lb2 >= lb0 - tol,
           "HS071, DRL: %d breakpoints at the point of the relaxation, %d by bisection when it is already a breakpoint; bound %.8g then %.8g <= f* = %.8g" % ( n1, n2, lb0, lb2, fstar ) )
    d1, d2, dlb0, dlb2 = refined( 10., O.ALLVARS )
    check( d1 > n1 and dlb2 <= fstar + tol and dlb2 >= dlb0 - tol,
           "HS071, DRL with BKPTDELTA = 10: %d breakpoints around the point of the relaxation (%d without); bound %.8g <= f* = %.8g" % ( d1, n1, dlb2, fstar ) )
    o1, o2, olb0, olb2 = refined( 0., O.ORIGVARS )
    check( 0 < o1 <= 4 and o1 < n1 and olb2 <= fstar + tol and olb2 >= olb0 - tol,
           "HS071, DRL with BKPTVARS = ORIGVARS: %d breakpoints on the 4 original variables (%d on all the variables of the image); bound %.8g <= f* = %.8g" % ( o1, n1, olb2, fstar ) )
    check( O().BKPTDELTA == 0. and O().BKPTVARS == O.ALLVARS, "BKPTDELTA is 0 and BKPTVARS is ALLVARS by default" )

    # A variable whose cuts are all left out of the relaxation -- here those of the product c*b*a,
    # over ranges of up to 1e29 -- has no value at the point of the relaxation: the refinement
    # places no breakpoint on it, where it stopped with MIPSLV::Exceptions::VARIABLE. The minimum
    # of x*u - x^2 over [0,3]x[-1,2] is -12
    B = MINLPBND(); setopt( B ); DAG = pymc.FFGraph()
    x, u, a, b, c, w = X = [ pymc.FFVar( DAG, n ) for n in ( "x", "u", "a", "b", "c", "w" ) ]
    B.set_dag( DAG ); B.set_decision( X, [ 0., -1., -1e29, -1e29, -1e28, -INF ], [ 3., 2., 1e29, 1e29, 1e28, INF ], [ 0 ]*6 )
    B.set_objective( B.MIN, x*u - pymc.sqr( x ) ); B.add_constraint( B.EQ, w - c*b*a )
    try:
      B.setup(); B.relax_model(); nadd = B.refine_polrelax(); lb = bound( B, B.relax_model() ); err = ""
    except Exception as e:
      nadd, lb, err = 0, -1e30, str( e )
    check( not err and nadd > 0 and near( lb, -12. ),
           "variables left out of the relaxation get no breakpoint: %d added, refined bound %g = f* = -12%s" % ( nadd, lb, err and " (" + err + ")" ) )

  print( "\n=== COPIES AND LIFETIMES" )
  B = MINLPBND(); setopt( B ); MODELS["EX6_1_4"][0]( B ); configurations()["LIFT+QUAD+DRLQ"]( B )
  fstar = MODELS["EX6_1_4"][1]
  lb = bound( B, B.relax_model() )
  C1 = MINLPBND( B ); C2 = copy.copy( B ); C3 = copy.deepcopy( B ); C4 = MINLPBND(); C4.copy_from( B )
  lbs = [ bound( C, C.relax_model() ) for C in ( C1, C2, C3, C4 ) ]
  check( all( near( l, lb, 1e-6 ) for l in lbs ) and lb <= fstar + 1e-5 and len( C4.variables ) == len( B.variables )
         and C3.options.RELAXMETH == B.options.RELAXMETH, "copies give the bound of the original: %.8g" % lb )
  n = len( B.variables ); C1.setup()
  check( len( B.variables ) == n and len( C1.variables ) == 7 and near( bound( B, B.relax_model() ), lb, 1e-6 ),
         "a copy set up again leaves the original as it was" )
  S, V, F, D = B.relax_solver, B.variables, B.functions, B.dag()
  xs = full_point( B, MODELS["EX6_1_4"][2] )
  f0 = D.eval( F, V, xs )[0]
  v0 = S.val_variable( V[0] )
  B.setup(); B.relax_model()
  check( near( D.eval( F, V, xs )[0], f0 ) and B.relax_solver.status == MIPSLV.OPTIMAL,
         "expressions obtained before a second setup still valid" )
  B.copy_from( C2 )
  check( S.status == MIPSLV.OTHER and B.relax_solver.status == MIPSLV.OTHER and near( D.eval( F, V, xs )[0], f0 ),
         "solver and expressions obtained before copy_from still valid (the solver without a model)" )
  check( near( bound( B, B.relax_model() ), lb, 1e-6 ), "the object copied onto gives the bound of the original" )
  S2 = B.relax_solver
  del B, C1, C2, C3, C4; gc.collect()
  check( S.status == MIPSLV.OTHER and S2.status == MIPSLV.OPTIMAL and near( S2.bnd_objective(), lb, 1e-6 )
         and near( D.eval( F, V, xs )[0], f0 ), "solver and expressions still valid after the objects are deleted" )
  del S, S2, V, F, D; gc.collect()

  print( "\n%d check(s) failed" % failures() if failures() else "\nall checks passed" )
  return failures()

if __name__ == "__main__":
  sys.exit( main() )
