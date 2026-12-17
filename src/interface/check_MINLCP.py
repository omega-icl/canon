# Tests for the Python binding of mc::MINLCP: enclosure of the feasible set of small models by
# branch-and-prune search, with the MIP solver selected at run time.
#  - status SUCCESSFUL, inner boxes inside the set and inner + open boxes covering it (sampling),
#    volumes on either side of the exact area, hull, clusters
#  - resume at a tighter tolerance and after a node limit, two threads, unresolved boxes
#  - inclusion tests by Chebyshev models and by relaxation
#  - equalities, empty sets, integer variable, reduced space, parameter
#  - options: defaults by strategy, copies, solver selection; calls out of order refused
#  - the methods of MINLPBND the inclusion tests rely on
#
# Usage: python3 check_MINLCP.py [GUROBI|CPLEX|HIGHS]
# (default: first MIP solver in this build)
# The MC++ module is imported as pymcpp, or pymc if pymcpp is not found.
# Exits with the number of failed checks, or 77 if the MIP solver is not in this build.

import math, os, random, sys, tempfile, time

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

MINLCP = canon.MINLCP
MIPSLV = canon.MIPSLV
OPT    = MINLCP.Options
I      = pymc.Interval
nfail  = 0

def check( ok, what ):
  global nfail
  print( "  ok    " if ok else "  FAIL  ", what )
  nfail += not ok

def refused( f ):
  # MINLCP exceptions, and those of the solvers it calls, are raised as RuntimeError
  try:
    f()
  except RuntimeError:
    return True
  return False

solver = None
for a in sys.argv[1:]:
  if a in ( "GUROBI", "CPLEX", "HIGHS" ): solver = getattr( MIPSLV, a )
  else: sys.exit( "Unknown argument " + a )
if solver is None:
  for s in ( MIPSLV.GUROBI, MIPSLV.CPLEX, MIPSLV.HIGHS ):
    if MIPSLV.available( s ): solver = s; break
if solver is None or not MIPSLV.available( solver ):
  print( "MIP solver not in this build" )
  sys.exit( 77 )

def setopt( M, strategy=OPT.FSBP, tol=1e-2 ):
  O = M.options
  O.reset( strategy )
  O.set_mip_solver( solver )
  O.CVTOL = tol
  O.DISPLEVEL = 0
  O.TIMELIMIT = 120.; O.PRETIMELIMIT = 60.
  O.MINLPBND.DISPLEVEL = O.MINLPPRE.DISPLEVEL = 0
  O.MINLPBND.MIPSLV.DISPLEVEL = O.MINLPPRE.MIPSLV.DISPLEVEL = 0

def inside( B, x, n ):
  return all( B[i].l <= x[i] <= B[i].u for i in range( n ) )

def cover( M, lo, up, feasin, feasout, ncmp, complete=None, intvar=(), nsam=4000 ):
  # Sampling of the box [lo,up]: every point that satisfies the constraints with a margin must be
  # in an inner, open or unresolved box, and every point of an inner box must satisfy them
  inner = M.inner_boxes; undet = M.open_boxes + M.unresolved_boxes
  rng = random.Random( 42 )
  covered = sound = True
  for k in range( nsam ):
    x = [ rng.uniform( l, u ) for l, u in zip( lo, up ) ]
    for i in intvar: x[i] = float( round( x[i] ) )
    if complete: complete( x )
    isinner = any( inside( B, x, ncmp ) for B in inner )
    if feasin( x ) and not isinner and not any( inside( B, x, ncmp ) for B in undet ): covered = False
    if isinner and not feasout( x ): sound = False
  return covered, sound

# 1. Disc cut by a parabola: { x^2+y^2 <= 1, y >= x^2-0.5 }

def build1( M, obj=False ):
  DAG = pymc.FFGraph()
  x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" )
  M.set_dag( DAG )
  M.add_decision( [x,y], -2., 2., 0 )
  if obj: M.set_objective( M.MIN, x + y )
  M.add_constraint( M.LE, pymc.sqr(x) + pymc.sqr(y) - 1 )
  M.add_constraint( M.GE, y - pymc.sqr(x) + 0.5 )

in1  = lambda x: x[0]**2 + x[1]**2 <= 1 - 1e-4 and x[1] >= x[0]**2 - 0.5 + 1e-4
out1 = lambda x: x[0]**2 + x[1]**2 <= 1 + 1e-9 and x[1] >= x[0]**2 - 0.5 - 1e-9
xs = 0.75**0.25; N = 20000
area1 = sum( ( math.sqrt( 1 - x*x ) - x*x + 0.5 )*2*xs/N for x in ( -xs + (k+0.5)*2*xs/N for k in range( N ) ) )

print( "\nSet 1: disc cut by a parabola" )
M = MINLCP(); setopt( M ); build1( M )
check( M.status == MINLCP.ABORTED, "status ABORTED before any run" )
check( refused( lambda: M.presolve() ), "presolve before setup refused" )
M.setup()
check( refused( lambda: M.solve() ), "solve before presolve refused" )
check( M.presolve() == MINLCP.SUCCESSFUL, "presolve" )
X = M.variable_bounds
check( len( X ) == 2 and X[0].l > -1 and X[0].u < 1 and X[1].l >= -0.51 and X[1].u <= 1.01, "presolve tightens the bounds" )
check( refused( lambda: M.solve( resume=True ) ), "resume without a search refused" )
# The Chebyshev models in the monomial basis without scaling are refused in this release, before anything is solved
def scmonom( scale ):
  M = MINLCP(); build1( M ); setopt( M )
  B = M.options.MINLPBND
  B.RELAXMETH = { B.DRL, B.SCDRL }; B.SCPOLY.BASIS = B.SCPOLY.MONOM; B.SCPOLY.SCALE = scale
  M.setup()
  return M
check( refused( lambda: scmonom( False ).presolve() ) and not refused( lambda: scmonom( True ).presolve() ),
       "SCDRL in the monomial basis: presolve refused with SCPOLY.SCALE off, accepted with it on" )
check( M.solve() == MINLCP.SUCCESSFUL and M.status == MINLCP.SUCCESSFUL, "solve" )
n_inner, n_open, n_nodes, v_inner = len( M.inner_boxes ), len( M.open_boxes ), M.nodes_processed, M.inner_volume
check( 0 < M.open_measure < 1e-2, "measure below tolerance" )
check( v_inner <= area1 <= v_inner + M.open_volume and v_inner > 0.95*area1, "area between inner and inner + open volumes" )
covered, sound = cover( M, [-2,-2], [2,2], in1, out1, 2 )
check( covered, "every feasible sample is in a box" )
check( sound, "every sample of an inner box is feasible" )
H = M.hull
check( len( H ) == 2 and -0.94 < H[0].l <= -0.9306 and 0.9306 <= H[0].u and H[1].l <= -0.5 and 1 <= H[1].u < 1.01, "hull" )
check( len( M.clusters() ) == 1 and not M.unresolved_boxes and not M.eliminated_variables, "one boundary cluster, no unresolved box, no elimination" )
S = M.stats
check( S.inner_incl + S.inner_cheb == n_inner and S.failed == 0 and S.inner_relax == 0 and S.lp_inner == 0
       and S.walltime_all > 0 and S.walltime_slvrel > 0 and "INNER BOXES" in str( S ), "statistics" )
with tempfile.TemporaryDirectory() as d:
  fo, fi = os.path.join( d, "open.out" ), os.path.join( d, "inner.out" )
  M.output_nodes( fo, fi )
  lo, li = open( fo ).read().splitlines(), open( fi ).read().splitlines()
  check( len( lo ) == n_open and len( li ) == n_inner and len( li[0].split() ) == 4, "boxes written to files" )
check( not M.outer_boxes and not M.options.OUTERBOXES, "no outer box kept by default" )
M.options.CVTOL = 5e-3
check( M.solve( resume=True ) == MINLCP.SUCCESSFUL and M.open_measure < 5e-3, "resume at a tighter tolerance" )
check( v_inner <= M.inner_volume <= area1 <= M.inner_volume + M.open_volume, "resume refines the enclosure" )

# outer boxes kept: the four kinds of boxes partition the declared box, and the outer ones hold no
# feasible point
M = MINLCP(); setopt( M ); build1( M ); M.options.OUTERBOXES = True; M.setup(); M.presolve(); M.solve()
area = lambda boxes: sum( ( B[0].u - B[0].l )*( B[1].u - B[1].l ) for B in boxes )
outer = M.outer_boxes
check( len( M.inner_boxes ) == n_inner and len( M.open_boxes ) == n_open and outer
       and abs( area( M.inner_boxes ) + area( M.open_boxes ) + area( M.unresolved_boxes ) + area( outer ) - 16 ) < 1e-9,
       "outer boxes kept: same search, and the boxes partition the declared box" )
check( abs( M.inner_volume + M.open_volume + M.outer_volume - 16 ) < 1e-9 and abs( M.outer_volume - area( outer ) ) < 1e-9,
       "outer boxes kept: inner, open and outer volumes add up to that of the declared box" )
# with strong branching, which removes parts of a box: these are outer boxes too
for nthr in ( 1, 2 ):
  MS = MINLCP(); setopt( MS ); build1( MS ); MS.options.OUTERBOXES = True; MS.options.STGBCHDEPTH = 6; MS.options.PRESOLVE = 0
  MS.options.SBPTHREADS = nthr; MS.setup(); MS.presolve()
  stat = MS.solve()
  covered, sound = cover( MS, [-2,-2], [2,2], in1, out1, 2 )
  atot = area( MS.inner_boxes ) + area( MS.open_boxes ) + area( MS.unresolved_boxes ) + area( MS.outer_boxes )
  check( stat == MINLCP.SUCCESSFUL and covered and sound and abs( atot - 16 ) < 1e-9,
         "strong branching, outer boxes kept, %d thread(s): cover, and the boxes partition the declared box (total area %.10g)" % ( nthr, atot ) )
rng = random.Random( 7 )
check( not any( in1( [ rng.uniform( B[0].l, B[0].u ), rng.uniform( B[1].l, B[1].u ) ] ) for B in outer for k in range( 10 ) ),
       "outer boxes kept: no feasible sample in them" )
with tempfile.TemporaryDirectory() as d:
  fo, fi, fx = ( os.path.join( d, f ) for f in ( "open.out", "inner.out", "outer.out" ) )
  M.output_nodes( fo, fi, outer=fx )
  check( len( open( fx ).read().splitlines() ) == len( outer ), "outer boxes written to a file" )

M = MINLCP(); setopt( M ); build1( M )
M.options.MAXITER = 10
M.setup(); M.presolve()
check( M.solve() == MINLCP.INTERRUPTED and M.nodes_processed == 10, "interrupted at the node limit" )
M.options.MAXITER = 0
check( M.solve( resume=True ) == MINLCP.SUCCESSFUL and ( len( M.inner_boxes ), len( M.open_boxes ), M.nodes_processed ) == ( n_inner, n_open, n_nodes ),
       "resume after the node limit: same partition as the uninterrupted search" )

# One object for several solves: the statistics are those of one solve, from which the time limit is counted. setup
# starts them anew, and presolve starts from the time of the setup
tprev = M.stats.walltime_all
t0 = time.perf_counter(); M.setup(); S = M.stats   # monotonic, fine resolution (time.time: 15.6 ms on MS-Windows before Python 3.13)
anew = abs( S.walltime_all - S.walltime_setup ) <= 1e-4 and S.walltime_preproc == 0. and S.walltime_incl == 0. and S.inner_incl == 0
tsetup = S.walltime_setup
M.presolve(); stat = M.solve(); tall, tel = M.stats.walltime_all, time.perf_counter() - t0
check( stat == MINLCP.SUCCESSFUL and tprev > 0. and anew and 0. < tall <= tel + 1e-3 and M.nodes_processed == n_nodes,
       "second solve on one object: statistics started anew by setup, total %.4f s for %.4f s elapsed (%.4f s before)" % ( tall, tel, tprev ) )
M.presolve(); S = M.stats
check( S.walltime_setup == tsetup and S.inner_incl == 0 and abs( S.walltime_all - tsetup - S.walltime_preproc ) <= 1e-3,
       "presolve again without setup: a new solve, with the time of the setup kept" )

M = MINLCP(); setopt( M ); build1( M, obj=True )
M.options.SBPTHREADS = 2
M.setup(); M.presolve()
check( M.solve() == MINLCP.SUCCESSFUL and ( len( M.inner_boxes ), len( M.open_boxes ), M.nodes_processed ) == ( n_inner, n_open, n_nodes )
       and abs( M.inner_volume - v_inner ) < 1e-10, "two threads, with an objective: same partition as serial without" )
check( M.stats.threads == 2 and "SUMMED OVER 2 THREADS" in str( M.stats ), "two threads: times of the tests reported as summed over the threads" )

M = MINLCP(); setopt( M, tol=1e-3 ); build1( M )
M.options.SBPMINDIAM = 0.1
M.setup(); M.presolve()
check( M.solve() == MINLCP.INTERRUPTED and len( M.unresolved_boxes ) > 0, "minimum branching width: unresolved boxes, interrupted" )
covered, sound = cover( M, [-2,-2], [2,2], in1, out1, 2 )
check( covered and sound, "cover with unresolved boxes" )

# 2. Set with repeated variables: Chebyshev and relaxation inner tests

def build2( M ):
  DAG = pymc.FFGraph()
  x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" )
  M.set_dag( DAG )
  M.add_decision( [x,y], -2., 2., 0 )
  M.add_constraint( M.LE, x*y*(x+y) - x*x*x*y + 0.1 )
  M.add_constraint( M.LE, pymc.exp(x) - 2.*y*x - 1 )

g2a = lambda x: x[0]*x[1]*(x[0]+x[1]) - x[0]**3*x[1] + 0.1
g2b = lambda x: math.exp( x[0] ) - 2*x[1]*x[0] - 1
in2  = lambda x: g2a( x ) <= -1e-4 and g2b( x ) <= -1e-4
out2 = lambda x: g2a( x ) <=  1e-9 and g2b( x ) <=  1e-9

print( "\nSet 2: repeated variables, inclusion tests" )
vol, nop = {}, {}
for name, cheb, relax in ( ( "interval", 0, False ), ( "Chebyshev", 2, False ), ( "relaxation", 0, True ) ):
  M = MINLCP(); setopt( M ); build2( M )
  M.options.INCLCHEB = cheb; M.options.INCLRELAX = relax
  M.setup(); M.presolve()
  check( M.solve() == MINLCP.SUCCESSFUL, name + ": solve" )
  covered, sound = cover( M, [-2,-2], [2,2], in2, out2, 2 )
  check( covered and sound, name + ": inner boxes inside the set, all boxes cover it" )
  vol[name], nop[name] = M.inner_volume, len( M.open_boxes )
  if name == "Chebyshev":  check( M.stats.inner_cheb > 0, name + ": inner boxes from Chebyshev models" )
  if name == "relaxation": check( M.stats.inner_relax > 0 and M.stats.lp_inner > 0 and M.stats.walltime_inner > 0, name + ": inner boxes from relaxations" )
check( vol["Chebyshev"] >= vol["interval"] and vol["relaxation"] >= vol["interval"]
       and nop["Chebyshev"] <= nop["interval"] and nop["relaxation"] <= nop["interval"],
       "Chebyshev and relaxation tests: at least the inner volume of the interval test, no more open boxes" )

# 3. Equalities: circle and line, two points

print( "\nSet 3: equalities" )
M = MINLCP(); setopt( M, tol=1e-3 )
DAG = pymc.FFGraph()
x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" )
M.set_dag( DAG ); M.add_decision( [x,y], -2., 2., 0 )
M.add_constraint( M.EQ, pymc.sqr(x) + pymc.sqr(y) - 1 )
M.add_constraint( M.EQ, y - x )
M.setup(); M.presolve()
check( M.solve() == MINLCP.SUCCESSFUL and not M.inner_boxes and len( M.open_boxes ) > 0, "solve, no inner box" )
C = M.clusters(); s = math.sqrt( 0.5 )
check( len( C ) == 2 and all( any( inside( B, [sg*s,sg*s], 2 ) for B in C ) for sg in ( -1, 1 ) ), "two clusters, which enclose the two solutions" )
check( 0 <= M.hull[0].u - s < 1e-2, "tight hull" )

# 4. Empty sets

print( "\nSet 4: empty sets" )
M = MINLCP(); setopt( M )
DAG = pymc.FFGraph()
x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" )
M.set_dag( DAG ); M.add_decision( [x,y], -2., 2., 0 )
M.add_constraint( M.LE, pymc.sqr(x) + pymc.sqr(y) - 1 )
M.add_constraint( M.GE, x + y - 3 )
M.setup()
check( M.presolve() == MINLCP.INFEASIBLE and M.solve() == MINLCP.INFEASIBLE and not M.hull and not M.open_boxes, "infeasible in presolve, no box" )

M = MINLCP(); setopt( M )
M.options.PRESOLVE = 0
DAG = pymc.FFGraph()
x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" )
M.set_dag( DAG ); M.add_decision( [x,y], -2., 3., 0 )
M.add_constraint( M.LE, pymc.sqr(x) + pymc.sqr(y) - 1 )
M.add_constraint( M.LE, pymc.sqr(x-1.5) + pymc.sqr(y-1.5) - 1.2 )
M.setup(); M.presolve()
check( M.solve() == MINLCP.INFEASIBLE and not M.open_boxes and not M.inner_boxes, "two discs apart: empty set proven" )

# 5. Integer variable

print( "\nSet 5: integer variable" )
M = MINLCP(); setopt( M )
DAG = pymc.FFGraph()
x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" )
M.set_dag( DAG ); M.add_decision( [x], -2., 2., 1 ); M.add_decision( [y], -2., 2., 0 )
M.add_constraint( M.LE, pymc.sqr(x) + pymc.sqr(y) - 2.25 )
M.setup(); M.presolve()
check( M.solve() == MINLCP.SUCCESSFUL, "solve" )
check( len( M.inner_boxes ) > 0 and all( B[0].l == B[0].u == round( B[0].l ) for B in M.inner_boxes ), "inner boxes at integer values" )
tot = 3 + 4*math.sqrt( 1.25 )
check( M.inner_volume <= tot <= M.inner_volume + M.open_volume + 1e-9 and M.inner_volume > 0.9*tot, "total length of the slices" )
covered, sound = cover( M, [-2,-2], [2,2], lambda x: x[0]**2+x[1]**2 <= 2.25-1e-4, lambda x: x[0]**2+x[1]**2 <= 2.25+1e-9, 2, intvar=(0,) )
check( covered and sound and len( M.clusters() ) == 6, "cover at integer values, six boundary clusters" )

# 5b. Binary variable in linear constraints only: the left cap of the disc with b = 0, the right one with b = 1

print( "\nSet 5b: binary variable in linear constraints" )
in5b  = lambda x: x[0]**2+x[1]**2 <= 1-1e-4 and x[0] <= -0.5+3*x[2]-1e-4 and x[0] >= -2.5+3*x[2]+1e-4
out5b = lambda x: x[0]**2+x[1]**2 <= 1+1e-9 and x[0] <= -0.5+3*x[2]+1e-9 and x[0] >= -2.5+3*x[2]-1e-9
for name, thr, stg in ( ( "serial", 1, 0 ), ( "2 threads", 2, 0 ), ( "strong branching, outer boxes", 1, 4 ) ):
  M = MINLCP(); setopt( M ); M.options.SBPTHREADS = thr; M.options.STGBCHDEPTH = stg; M.options.OUTERBOXES = ( stg > 0 )
  DAG = pymc.FFGraph()
  x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" ); b = pymc.FFVar( DAG, "b" )
  M.set_dag( DAG ); M.add_decision( [x,y], -2., 2., 0 ); M.add_decision( [b], 0., 1., 1 )
  M.add_constraint( M.LE, pymc.sqr(x) + pymc.sqr(y) - 1 )
  M.add_constraint( M.LE, x + 0.5 - 3*b )
  M.add_constraint( M.GE, x + 2.5 - 3*b )
  M.setup(); M.presolve()
  ok = M.solve() == MINLCP.SUCCESSFUL
  fixed = len( M.inner_boxes ) > 0 and all( B[2].l == B[2].u and ( ( B[2].l == 0 and B[0].u <= -0.5+1e-9 ) or ( B[2].l == 1 and B[0].l >= 0.5-1e-9 ) )
                                            for B in M.inner_boxes )
  covered, sound = cover( M, [-2,-2,0], [2,2,1], in5b, out5b, 3, intvar=(2,) )
  part = True
  if stg:
    area = sum( ( B[0].u-B[0].l )*( B[1].u-B[1].l )*( B[2].u-B[2].l+1 )
                for boxes in ( M.inner_boxes, M.open_boxes, M.unresolved_boxes, M.outer_boxes ) for B in boxes )
    part = abs( area - 32 ) < 1e-9
    rng = random.Random( 3 )
    for k in range( 4000 ):
      p = [ rng.uniform( -2, 2 ), rng.uniform( -2, 2 ), float( rng.randint( 0, 1 ) ) ]
      if in5b( p ) and any( inside( B, p, 3 ) for B in M.outer_boxes ): part = False; break
  check( ok and fixed and covered and sound and part, name + ": inner boxes at b = 0 on the left cap and b = 1 on the right one, cover"
         + ( ", boxes partition the domain, no feasible sample in an outer box" if stg else "" ) )

# 6. Reduced space: { z = x y, x^2+y^2 <= 1, z >= 0.2 }

print( "\nSet 6: reduced space" )
in6  = lambda x: x[0]**2 + x[1]**2 <= 1 - 1e-4 and x[0]*x[1] >= 0.2 + 1e-4
out6 = lambda x: x[0]**2 + x[1]**2 <= 1 + 1e-9 and x[0]*x[1] >= 0.2 - 1e-9
def comp6( x ): x[2] = x[0]*x[1]
for strategy in ( OPT.FSBP, OPT.RSBP ):
  M = MINLCP(); setopt( M, strategy )
  DAG = pymc.FFGraph()
  x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" ); z = pymc.FFVar( DAG, "z" )
  M.set_dag( DAG ); M.add_decision( [x,y], -2., 2., 0 ); M.add_decision( [z], -10., 10., 0 )
  M.add_constraint( M.EQ, z - x*y )
  M.add_constraint( M.LE, pymc.sqr(x) + pymc.sqr(y) - 1 )
  M.add_constraint( M.GE, z - 0.2 )
  M.setup(); M.presolve()
  name = "RSBP" if strategy == OPT.RSBP else "FSBP"
  check( M.solve() == MINLCP.SUCCESSFUL, name + ": solve" )
  if strategy == OPT.RSBP:
    check( set( M.eliminated_variables ) == {2} and len( M.inner_boxes ) > 0, name + ": z eliminated, inner boxes in the reduced space" )
    covered, sound = cover( M, [-2,-2,0], [2,2,0], in6, out6, 2, comp6 )
    check( covered and sound, name + ": cover over the remaining variables" )
    covered, sound = cover( M, [-2,-2,0], [2,2,0], in6, out6, 3, comp6 )
    check( covered and len( M.clusters() ) == 2, name + ": the range of z in the boxes encloses its expression, two clusters" )
  else:
    check( not M.eliminated_variables and not M.inner_boxes, name + ": no elimination, no inner box" )
    covered, sound = cover( M, [-2,-2,0], [2,2,0], in6, out6, 3, comp6 )
    check( covered, name + ": cover" )

# 7. Parameter

print( "\nSet 7: parameter" )
M = MINLCP(); setopt( M )
M.options.REFORM = 1
DAG = pymc.FFGraph()
x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" ); p = pymc.FFVar( DAG, "p" )
M.set_dag( DAG ); M.add_parameter( [p] ); M.add_decision( [x,y], -2., 2., 0 )
M.add_constraint( M.LE, pymc.sqr(x) + pymc.sqr(y) - p )
M.setup()
check( refused( lambda: M.presolve() ), "missing parameter values refused" )
for pval in ( 1., 0.25 ):
  M.presolve( par=[pval] )
  check( M.solve() == MINLCP.SUCCESSFUL and M.inner_volume <= math.pi*pval <= M.inner_volume + M.open_volume and M.inner_volume > 0.9*math.pi*pval,
         "disc area for p = " + str( pval ) )
try:
  M.presolve( X=[I(-1,1)], par=[1.] ); wrong = False
except ValueError:
  wrong = True
check( wrong, "box of the wrong size raises ValueError" )

# 8. Options and statuses

print( "\nOptions and statuses" )
F, R = OPT( OPT.FSBP ), OPT( OPT.RSBP )
GO = canon.MINLGO.Options
GF, GR = GO( GO.FSBB ), GO( GO.RSBB )
check( F.STRATEGY == OPT.FSBP and R.STRATEGY == OPT.RSBP and F.REDUCE == 0 and R.REDUCE == 2
       and F.VARMEAS == OPT.ALLVARS and R.VARMEAS == OPT.INDEPVARS, "defaults by strategy" )
check( F.MINLPBND.ELIMGSBND == GF.MINLPBND.ELIMGSBND and R.MINLPBND.ELIMGSBND == GR.MINLPBND.ELIMGSBND == 1
       and F.MINLPBND.OBBTMAX == GF.MINLPBND.OBBTMAX, "bounder defaults of MINLGO's FSBB and RSBB" )
check( F.INCLCHEB == 2 and not F.INCLRELAX and F.CTRBACKOFF == 0 and F.FEASTOL == 1e-5 and F.CVTOL == 1e-3
       and F.NODEMEAS == OPT.RELMEANLEN and F.BRANCHVAR == OPT.RGREL and F.SBPTHREADS == 1 and F.SBPMINDIAM == 1e-10, "defaults" )
check( F.REFORM == -1 and R.REFORM == -1 and GF.REFORM == 0 and GR.REFORM == 0,
       "defaults: the model as it is read (REFORM -1), not the rewriting of MINLGO's FSBB and RSBB (REFORM 0)" )
F.set_mip_solver( solver )
check( F.MINLPBND.MIPSLV.SOLVER == solver and F.MINLPPRE.MIPSLV.SOLVER == solver, "set_mip_solver" )
F.CVTOL = 0.5; F.NODEMEAS = OPT.ABSMAXLEN; F.VARMEAS = OPT.USERVARS; F.VARSEL = {1}; F.INCLCHEB = 3; F.INCLRELAX = True
C = OPT( F )
check( C.CVTOL == 0.5 and C.NODEMEAS == OPT.ABSMAXLEN and C.VARMEAS == OPT.USERVARS and set( C.VARSEL ) == {1}
       and C.INCLCHEB == 3 and C.INCLRELAX, "options set and copied" )
C.reset( OPT.RSBP )
check( C.CVTOL == 1e-3 and C.REDUCE == 2 and F.CVTOL == 0.5, "reset; the copy is independent" )
check( "FSBP" in str( F ) and "STOPPING TOLERANCE" in str( F ), "display" )

M = MINLCP(); setopt( M )
M.options.VARMEAS = OPT.USERVARS; M.options.VARSEL = {1}; M.options.NODEMEAS = OPT.ABSMAXLEN; M.options.CVTOL = 0.05
build1( M ); M.setup(); M.presolve()
check( M.solve() == MINLCP.SUCCESSFUL and all( B[1].u - B[1].l < 0.05 for B in M.open_boxes ), "measure over the selected variable only" )

M = MINLCP(); setopt( M )
DAG = pymc.FFGraph()
x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" )
M.set_dag( DAG ); M.add_decision( [x], -2., 2., 0 ); M.add_decision( [y], -1e30, 1e30, 0 )
M.add_constraint( M.GE, y - pymc.sqr(x) )
M.setup()
check( M.presolve() == MINLCP.UNBOUNDED and M.solve() == MINLCP.UNBOUNDED and not M.open_boxes, "unbounded variable: no search" )

# 9. The methods of MINLPBND behind the inclusion tests

print( "\nMINLPBND: enclosures and bounds of functions" )
B = canon.MINLPBND()
B.options.MIPSLV.SOLVER = solver; B.options.DISPLEVEL = 0; B.options.MIPSLV.DISPLEVEL = 0
build2( B ); B.setup()
check( B.function_range_lower[1] <= -1e29 and B.function_range_upper[1] == 0. and len( B.function_range_lower ) == 3, "function ranges without objective" )
box = [ I(0.1,0.3), I(0.1,0.3) ]
F0, X0 = B.enclose_functions( X=box )
F2, _  = B.enclose_functions( X=box, scmord=2 )
F1, _  = B.enclose_functions( X=box, scmord=2, ndx={1} )
check( len( F0 ) == 3 and len( X0 ) == 2 and all( F0[j].l <= F2[j].l and F2[j].u <= F0[j].u for j in (1,2) )
       and F2[1].u - F2[1].l < F0[1].u - F0[1].l, "Chebyshev enclosures within the interval ones, and tighter" )
check( F1[1].l == F2[1].l and F1[2].l == F0[2].l, "Chebyshev enclosure of the selected function only" )
rng = random.Random( 1 )
pts = [ [ rng.uniform( 0.1, 0.3 ), rng.uniform( 0.1, 0.3 ) ] for k in range( 500 ) ]
check( all( F2[1].l - 1e-12 <= g2a( x ) <= F2[1].u + 1e-12 and F2[2].l - 1e-12 <= g2b( x ) <= F2[2].u + 1e-12 for x in pts ), "enclosures hold at sampled points" )
st, up, xup = B.bound_function( 1, True, X=box )
st2, lo, _  = B.bound_function( 1, False, setup=False )
check( st == MIPSLV.OPTIMAL and st2 == MIPSLV.OPTIMAL and all( lo - 1e-9 <= g2a( x ) <= up + 1e-9 for x in pts ), "relaxation bounds hold at sampled points" )
check( F0[1].l - 1e-9 <= lo and up <= F0[1].u + 1e-9 and len( xup ) == 2 and inside( box, xup, 2 ), "relaxation bounds within the interval enclosure; point of the relaxation in the box" )
check( abs( B.eval_function( 1, [0.2,0.25] ) - g2a( [0.2,0.25] ) ) < 1e-12, "function value at a point" )
check( B.enclose_functions( X=[ I(3,4), I(0,1) ] ) is None, "box outside the declared bounds" )
B.widen_function_ranges( 0.1 )
check( B.function_range_upper[1] == 0.1 and B.function_range_lower[1] <= -1e29, "widened function ranges" )
check( B.relax_model( X=[ I(-1.2,-0.8), I(-1.2,-0.8) ] ) == MIPSLV.OPTIMAL and B.relax_model( X=box ) == MIPSLV.INFEASIBLE,
       "relaxation without objective is a feasibility problem: feasible and infeasible boxes" )

O = canon.MINLPBND.Options(); O.reset_search( presolve=False, reduced=True )
G = canon.MINLGO.Options( canon.MINLGO.Options.RSBB )
check( O.ELIMGSBND == G.MINLPBND.ELIMGSBND == 1 and O.OBBTLIN == G.MINLPBND.OBBTLIN == 2 and O.SELIM.ELIMMLIN == G.MINLPBND.SELIM.ELIMMLIN == 1,
       "reset_search: the defaults MINLGO takes for RSBB" )
O.reset_search( presolve=True )
check( O.ELIMGSBND == 0 and O.OBBTLIN == 1 and O.SELIM.ELIMMLIN == 0, "reset_search: presolve bounder, full space" )

def build6( B ):
  DAG = pymc.FFGraph()
  x = pymc.FFVar( DAG, "x" ); y = pymc.FFVar( DAG, "y" ); z = pymc.FFVar( DAG, "z" )
  B.set_dag( DAG ); B.add_decision( [x,y], -2., 2., 0 ); B.add_decision( [z], -10., 10., 0 )
  B.add_constraint( B.EQ, z - x*y )
  B.add_constraint( B.LE, pymc.sqr(x) + pymc.sqr(y) - 1 )
  B.add_constraint( B.GE, z - 0.2 )
for level in ( 0, 2 ):
  B = canon.MINLPBND()
  B.options.reset_search( presolve=False, reduced=True )
  B.options.MIPSLV.SOLVER = solver; B.options.SELIM.MIPSLV.SOLVER = solver; B.options.DISPLEVEL = 0; B.options.MIPSLV.DISPLEVEL = 0
  build6( B ); B.setup()
  ok = B.reduce_model( level )
  X = B.variable_bounds
  check( ok and X[0].l >= -1 - 1e-9 and X[0].u <= 1 + 1e-9 and set( B.eliminated_variables ) == ( {2} if level else set() ),
         "reduce_model, level " + str( level ) + ": bounds propagated" + ( ", z eliminated" if level else ", nothing eliminated" ) )
B = canon.MINLPBND()
B.options.reset_search( presolve=False )
B.options.MIPSLV.SOLVER = solver; B.options.DISPLEVEL = 0; B.options.MIPSLV.DISPLEVEL = 0
build6( B ); B.setup()
check( not B.reduce_model( 0, X=[ I(1.5,2), I(1.5,2), I(-10,10) ] ), "reduce_model: infeasible box" )
B = canon.MINLPBND()
B.options.reset_search( presolve=False )
B.options.MIPSLV.SOLVER = solver; B.options.DISPLEVEL = 0; B.options.MIPSLV.DISPLEVEL = 0
build2( B ); B.setup()
n0 = len( B.variables )
B.reformulate_model( -1 )
nm = len( B.variables )
B.reformulate_model( 0 )
n1 = len( B.variables )
B.reformulate_model( 1 )
check( nm == n0 and n1 == n0 and len( B.variables ) > n0 and len( B.lifted_variables ) == len( B.variables ) - n0,
       "reformulate_model: level -1 leaves the model, level 0 adds no variable, level 1 lifts subexpressions" )

print( "\nFailed checks:", nfail )
sys.exit( nfail )
