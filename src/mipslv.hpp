// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

/*!
\page page_MIPSLV Mixed-Integer Optimization with a Solver Selected at Run Time
\author Benoit Chachuat <tt>(b.chachuat@imperial.ac.uk)</tt>
\version 5
\date 2026

The class mc::MIPSLV builds and solves a mixed-integer program from a polyhedral image
(mc::PolImg) with one of the MIP solvers interfaced in CANON, chosen at run time through the
option mc::MIPSLV::Options::SOLVER:

| Value              | Class              | Problems                                          | Build flag          |
|--------------------|--------------------|---------------------------------------------------|---------------------|
| mc::MIPSLV::GUROBI | mc::MIPSLV_GUROBI  | MILP, MIQCP incl. nonconvex, nonlinear constraints| CANON__USE_GUROBI   |
| mc::MIPSLV::CPLEX  | mc::MIPSLV_CPLEX   | MILP, convex MIQCP (no quadratic equality)        | CANON__USE_CPLEX    |
| mc::MIPSLV::HIGHS  | mc::MIPSLV_HIGHS   | MILP                                              | CANON__USE_HIGHS    |

Only the solvers whose build flag is defined are compiled in. GUROBI and CPLEX need nothing of
these solvers to be compiled in: their library is loaded when it is first needed. For GUROBI
(Gurobi 12 or later), it is taken from the file or directory in the environment variable
CANON_GUROBI_LIBRARY, the installation in GUROBI_HOME, the Python package gurobipy, or the
library search path (see grbapi.hpp), and it must find a licence. For CPLEX (CPLEX 20.1 or
later), it is taken from CANON_CPLEX_LIBRARY, the CPLEX Optimization Studio in CPLEX_HOME (or
CPLEX_STUDIO_DIR<release>), the Python package cplex, or the library search path (see
cpxapi.hpp); the CPLEX of the package cplex is the Community Edition, which refuses models of
more than 1000 variables or 1000 constraints (mc::cpx::community).
mc::MIPSLV::available reports the solvers that can be used, and
mc::MIPSLV::unavailable_reason why another cannot. Selecting another solver is refused cleanly:
every call that builds or solves a model throws mc::MIPSLV::Exceptions::UNAVAILABLE, with that
reason, and nothing is solved.

The methods are those common to the three solvers, with the same signatures, so that mc::MIPSLV
can replace any of them as the MIP solver of another class. The options are in two layers:
- the options common to all the solvers (CONTRELAX, FEASTOL, INTFEASTOL, OPTIMTOL, MIPRELGAP,
  MIPABSGAP, TIMELIMIT, THREADS, POOLSIZE, DISPLEVEL, SAFEBND, SAFEBKOFF, SAFEPOLISH, OUTPUTFILE) are fields of
  mc::MIPSLV::Options, and are copied to the selected solver before each call that builds or
  solves the model,
  overriding the same fields of the solver-specific options; CUTCOEFMAX and CUTRHSMAX, which tell
  the cuts of a polyhedral image that are left out of the model, are options of mc::MIPSLV itself;
- the solver-specific options are the complete option structures of the compiled-in solvers,
  mc::MIPSLV::Options::GUROBI, <tt>CPLEX</tt> and <tt>HIGHS</tt> (e.g. GUROBI.NONCONVEX, CPLEX.MIPFOCUS,
  HIGHS.PRESOLVE), passed to the selected solver as they are.

mc::MIPSLV<T>::Options is a distinct type for each interval type <a>T</a>. The options of
mc::MIPSLV over one interval type can be constructed and assigned from those over another, the
solver-specific options included, e.g. to pass the options of a solver to a class that holds a
solver over mc::Interval:

\code
  mc::MIPSLV<I>::Options opt;                  // I: interval type of the relaxations
  opt.SOLVER = mc::MIPSLV<I>::HIGHS;
  mc::SElimEnv SE;
  SE.options.MIPSLV = opt;                     // mc::MIPSLV<mc::Interval>::Options
\endcode

\code
  // Linear relaxation of x*y - x on [0,1]^2
  mc::FFGraph DAG;
  std::vector<mc::FFVar> X = DAG.add_vars( 2 ), F = { X[0]*X[1]-X[0] };

  mc::PolImg<I> Env;
  std::vector<mc::PolVar<I>> PX( 2 ), PF( 1 );
  for( unsigned i=0; i<2; i++ ) PX[i].set( &Env, X[i], I(0.,1.) );
  DAG.eval( F, PF, X, PX );
  Env.generate_cuts( PF );

  mc::MIPSLV<I> MIP;
  MIP.options.SOLVER         = mc::MIPSLV<I>::HIGHS;
  MIP.options.DISPLEVEL      = 0;
  MIP.options.HIGHS.PRESOLVE = false;
  MIP.set_cuts( &Env );
  MIP.set_objective( PF[0], mc::BASE_OPT::MIN );
  MIP.solve();
  if( MIP.get_status() == mc::MIPSLV<I>::OPTIMAL )
    std::cout << MIP.get_objective() << " at " << MIP.get_variable( PX[0] ) << ", "
              << MIP.get_variable( PX[1] ) << std::endl;
\endcode

The solver is the one selected when the model is started, by mc::MIPSLV::reset or
mc::MIPSLV::set_cuts; the other calls need the polyhedral image set by mc::MIPSLV::set_cuts,
and throw mc::MIPSLV::Exceptions::MODEL without it. A change of mc::MIPSLV::Options::SOLVER
takes effect at the next mc::MIPSLV::reset or mc::MIPSLV::set_cuts; building or solving the
current model with another solver selected throws mc::MIPSLV::Exceptions::SOLVER, while its
status and solution remain readable.

Exceptions of the underlying solvers (GRBException, CPXException, std::exception) are rethrown
as mc::MIPSLV::Exceptions::FAILURE, with the solver's message; if this happens in
mc::MIPSLV::reset or mc::MIPSLV::set_cuts (e.g. no licence, or cuts that the solver does not
support), no model is left.

A cut of the polyhedral image whose coefficients or right-hand side are not finite -- the tangent
of a function at a point where its slope is not bounded, say -- is left out of the model: without
it, the image is still a relaxation, and a weaker one. So is a cut with a coefficient of magnitude
mc::MIPSLV::Options::CUTCOEFMAX (1e15) or more, or a right-hand side of magnitude
mc::MIPSLV::Options::CUTRHSMAX (1e20) or more -- the McCormick cuts of a product with a variable
that has no bound, whose range ends at mc::BASE_OPT::INF (1e30), say: a solver takes a side of that
size as infinite, and no linear solver can work with such coefficients beside ordinary ones. The
defaults are the limits of HiGHS, which leaves such rows out by itself whatever these options;
GUROBI took them, and reported relaxations that hold feasible points as infeasible. Both options
are those of mc::MIPSLV itself, not passed to a solver; an infinite value leaves out the cuts that
are not finite only. mc::MIPSLV::dropped returns the number of cuts left out of the last image.

A polyhedral image with a variable range that is not a number (NaN) is refused, since a solver may
accept such a model and report it infeasible: the arithmetic <a>T</a> failed on some operation,
which says nothing of the relaxed model, and a range cannot be left out as a cut can.
mc::MIPSLV::set_cuts then leaves no model in the solver and mc::MIPSLV::refused returns true;
until the next mc::MIPSLV::reset or mc::MIPSLV::set_cuts, the calls that set the objective, add
or change constraints, set a variable or solve do nothing, mc::MIPSLV::get_status returns
<tt>OTHER</tt> and there is no solution. The same holds from an objective or a constraint with
such a range, or with a coefficient or right-hand side that is not a number: these are asked for,
and are not left out. No exception is thrown, so that a relaxation that cannot be built
is a failure of the relaxation, not of the program.

A solver discards the coefficients under a threshold when it receives a row (1e-13 in GUROBI,
1e-9 in HIGHS), so a cut whose coefficients are all small, e.g. a secant over a variable range
of width 1e-13, would lose terms that matter in it and no longer hold. The linear cuts of a
polyhedral image whose coefficients are all below 0.5 in magnitude are therefore passed to the
solver multiplied by the power of two that brings the largest one into [0.5,1), see
mc::BASE_OPT::row_scale: the row is the same one, no digit of it changes, and the safe bounds
below are those of the row as the solver holds it; the constraints of a model built term by
term are such cuts. The other rows are passed as they are, and so are quadratic cuts and the
constraints added to the model of a polyhedral image with mc::MIPSLV::add_constraint, whose
right-hand side may be changed later. With HIGHS and GUROBI, a term of a cut whose coefficient
is under the threshold among larger ones is moved into the bounds of the row, with the range of
its variable rounded outward (mc::BASE_OPT::move_small_terms), so that the row holds wherever the
cut does; with GUROBI, an equality then becomes two inequalities. The rows passed to CPLEX are
left as they are.

The solution is read with mc::MIPSLV::get_variable, mc::MIPSLV::get_objective and
mc::MIPSLV::get_objective_bound, which throw mc::MIPSLV::Exceptions::SOLUTION if the model was
not solved since it was last changed, or was found infeasible or unbounded -- whichever the
solver, no stale or undefined value is returned. A solve that stops before finding a feasible
point, e.g. at the time limit, has no solution either: mc::MIPSLV::has_solution tells whether
there is one, and mc::MIPSLV::get_variable and mc::MIPSLV::get_objective throw
mc::MIPSLV::Exceptions::SOLUTION without it, while mc::MIPSLV::get_objective_bound still returns
the bound. mc::MIPSLV::get_variable throws
mc::MIPSLV::Exceptions::VARIABLE for a variable that is not in the model, which is the case of
a variable of the polyhedral image that takes part in no cut, constraint or objective.

Other feasible solutions of a solve, beside the best one, are read with
mc::MIPSLV::get_variable( X, k ) for k below mc::MIPSLV::solution_count, up to
mc::MIPSLV::Options::POOLSIZE solutions in all (1 by default: the best one only): the solutions of
the solution pool with GUROBI (its parameter PoolSolutions is raised to POOLSIZE above its default
10) and with CPLEX, after the incumbent, and the improving solutions found by the branch and bound
of HIGHS, the latest first (kept with its option mip_improving_solution_save where POOLSIZE is
above 1).

The solver-specific parts of an interface, such as the underlying model, are reached through
mc::MIPSLV::gurobi, mc::MIPSLV::cplex and mc::MIPSLV::highs.

\section sec_MIPSLV_terms Models built term by term

A model that is not the relaxation of a DAG, e.g. in mc::SQuadOpt, mc::SElim and mc::SRed, can be
built variable by variable and constraint by constraint, after mc::MIPSLV::reset, instead of
being set from a polyhedral image with mc::MIPSLV::set_cuts:

\code
  mc::MIPSLV<I> MIP;
  MIP.options.SOLVER = mc::MIPSLV<I>::HIGHS;
  MIP.reset();
  auto x = MIP.add_variable( 0., 4., MIP.CONTINUOUS, "x" );
  auto b = MIP.add_variable( 0., 1., MIP.BINARY,     "b" );
  MIP.add_constraint( x - 4.*b, mc::BASE_OPT::LE );        // x <= 4 b
  MIP.set_objective( x - 3.*b, mc::BASE_OPT::MAX );
  MIP.set_start( b, 1. );
  MIP.solve();
  if( MIP.has_solution() )
    std::cout << MIP.get_objective() << " at x = " << MIP.get_variable( x ) << std::endl;
\endcode

The variables are handles of type mc::MIPVar (mc::MIPSLV::Var) and the expressions of type
mc::MIPExpr (mc::MIPSLV::Expr), linear in the variables, with a constant term, and with bilinear
or square terms (products of two variables, e.g. <tt>x*b</tt>) in the constraints. A constraint with
such terms is a quadratic constraint, which only GUROBI solves: CPLEX refuses quadratic
equalities and HIGHS any quadratic constraint, and mc::MIPSLV::Exceptions::FAILURE is thrown by
mc::MIPSLV::solve. The objective is linear (mc::MIPSLV::Exceptions::OBJECTIVE otherwise).

The model is recorded and passed to the solver by mc::MIPSLV::solve, after which the solution is
read with mc::MIPSLV::get_variable, mc::MIPSLV::get_value, mc::MIPSLV::get_objective and
mc::MIPSLV::get_objective_bound, the last two with the constant term of the objective. Bounds and
start values can be changed until then, and between two solves; the bounds of a variable may
cross until the next solve, which throws mc::MIPSLV::Exceptions::BOUNDS if they still do.
Internally, every variable is a variable of a DAG, named as given (e.g. in the model files
written with the option mc::MIPSLV::Options::OUTPUTFILE), in a polyhedral image owned by
mc::MIPSLV whose cuts are the constraints. The calls of the polyhedral-image form that change the
model (set_objective, update_objective, add_constraint, update_constraint and remove_constraint
with variables of type mc::PolVar, set_variable) are refused for a model built term by term, and
the term-by-term calls for a model set with mc::MIPSLV::set_cuts, with
mc::MIPSLV::Exceptions::MODEL; mc::MIPSLV::reset and mc::MIPSLV::set_cuts start a new model.

A copy of an mc::MIPSLV has the same options and no model, so that a class holding one can be
copied.

\section sec_MIPSLV_safe Safe bounds

A solver returns the optimum of an LP within feasibility and optimality tolerances, so the value
it reports is not a valid bound in general: on a badly scaled model it can be wrong by orders of
magnitude, which is harmful where the value is used as a bound, e.g. to tighten variable ranges.
With the option mc::MIPSLV::Options::SAFEBND, the outcome of every solve is checked, and
mc::MIPSLV::get_objective_bound and mc::MIPSLV::get_status return the checked bound and status:

| Value               | LP                                         | MIP, QCP                                 |
|---------------------|--------------------------------------------|------------------------------------------|
| mc::MIPSLV::NOSAFE  | as the solver reports (default)            | as the solver reports                    |
| mc::MIPSLV::SAFELP  | bound and infeasibility proven             | solver's bound, backed off               |
| mc::MIPSLV::SAFEALL | bound and infeasibility proven             | no bound; the integer variables are relaxed and the SOS constraints left out, so that the model is an LP unless it has quadratic or nonlinear constraints |

- The bound of an LP is recomputed from the row multipliers of the solver in the interval
  arithmetic <a>T</a>, after Neumaier & Shcherbina (2004), see below. It is valid for any
  multipliers, whatever the tolerances, and matches the optimum up to the dual residuals times
  the widths of the variable ranges. Since the multipliers of a solver are dual feasible within
  its optimality tolerance only, the bound would be weak for variables with very wide ranges,
  and there would be none for a variable with an infinite range. Two steps keep it close to the
  optimum:
  - the multipliers are repaired: as many of them are changed as there are
    variables whose residual costs the bound, so that these residuals vanish -- exactly so for
    unbounded variables, through an enclosure of the new multipliers in <a>T</a>;
  - if the bound is still further than 10 times SAFEBKOFF from the solver's value (relative to
    one plus its magnitude), the LP is solved again from its solution with the tightest
    tolerances, for better multipliers (mc::MIPSLV::Options::SAFEPOLISH).
  .
  An infinite bound is returned if there is none, which remains possible with unbounded
  variables in an LP where more residuals vanish at the optimum than there are multipliers to
  set them (dual degenerate). The same applies when the solve stopped early (SUBOPTIMAL,
  TIMELIMIT).
- An LP reported infeasible is checked with a ray from the solver; if the solver has none, the
  LP is solved once more without presolve. If infeasibility cannot be proven, the status is
  mc::MIPSLV::INFORUNBND, i.e. undecided.
- A model reported infeasible or unbounded, as the presolve of a solver may do without telling
  which, is solved once more without presolve, and the status then obtained is checked as above.
- The bound of a MIP, as assembled by the solver from LPs solved within tolerances, cannot be
  proven from outside the solver. With SAFELP it is moved away from the optimum by SAFEBKOFF
  times one plus its magnitude; with SAFEALL only proven bounds are returned.
- mc::MINLPBND sets SAFELP by default for its lower bounding and bound tightening.
- mc::MIPSLV::set_objective_floor passes a bound that is known to hold for the problem being
  relaxed, e.g. the proven bound of a weaker relaxation solved before: the tighter of this bound
  and the bound of the solve is returned.

mc::MIPSLV::bound_proven tells whether the bound or infeasibility of the last solve is proven,
and mc::MIPSLV::bound_correction how far the bound is from the solver's.

<b>Bound of an LP from its row multipliers.</b> Following Neumaier & Shcherbina (<i>Safe bounds
in linear and mixed-integer linear programming</i>, Math. Program. 99:283-296, 2004), the row
multipliers of the solver are only used as weights: for the program
\f{align*}
  \min_x\ & c^{\sf T} x + c_0 \quad \text{s.t.} \quad b^L \leq A x \leq b^U,\ x^L \leq x \leq x^U
\f}
and <i>any</i> multipliers \f$y\f$, with \f$r = c - A^{\sf T} y\f$,
\f{align*}
  c^{\sf T} x + c_0 \geq c_0 + \sum_i \left( y_i^+ b_i^L - y_i^- b_i^U \right) + \sum_j \min_{x_j^L \leq x_j \leq x_j^U} r_j x_j
\f}
holds at every feasible point. The right-hand side is evaluated in the interval arithmetic
<a>T</a>, so that it is as rigorous as <a>T</a> is. With the multipliers of an optimal basis it
differs from the optimum by the residuals \f$r_j\f$ times the widths of the variable ranges: the
bound is useless for a variable with an infinite range and a nonzero residual, and weak with very
wide ranges. Likewise, multipliers \f$y\f$ prove the program infeasible if the right-hand side is
positive for \f$c = 0\f$, \f$c_0 = 0\f$.

The multipliers of a solver are dual feasible within its optimality tolerance only, and the
residual of a variable off its bounds, which is zero at an exact optimum, is of the order of that
tolerance, or of the rounding errors at best. Since any multipliers will do, they are
<i>repaired</i> before use: one multiplier is changed for each variable whose residual costs the
bound -- by \f$|r_j|\f$ times the distance of \f$x_j\f$ at the solution to the end of its
range that the sign of \f$r_j\f$ picks -- so that these residuals vanish, which takes the
solution of a small linear system. An unbounded variable needs a residual that is exactly zero,
unless it points to a finite bound: the solution of that system is then enclosed in the
arithmetic <a>T</a> -- the
error of the computed solution \f$\tilde{y}\f$ of \f$M y = b\f$ is at most \f$\|R (b - M
\tilde{y})\|_\infty / (1 - \|I - R M\|_\infty)\f$ for any matrix \f$R\f$ with
\f$\|I - R M\|_\infty < 1\f$, here the computed inverse -- and the bound is evaluated over
this enclosure, which contains multipliers for which these residuals are zero. The bound is the
best of those obtained with and without the repair. There remain programs with unbounded
variables for which no bound is found: those where more residuals vanish at the optimum than
there are multipliers to set them (dual degenerate), since a residual that is zero up to
rounding errors is not known to have the right sign.
*/

#ifndef CANON__MIPSLV_HPP
#define CANON__MIPSLV_HPP

#include <type_traits>
#include <atomic>
#include <deque>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <set>
#include <limits>
#include <stdexcept>

#include "base_opt.hpp"
#include "polimage.hpp"

// Former spellings of the build flags
#if defined(MC__USE_GUROBI) && !defined(CANON__USE_GUROBI)
  #define CANON__USE_GUROBI
#endif
#if defined(MC__USE_CPLEX) && !defined(CANON__USE_CPLEX)
  #define CANON__USE_CPLEX
#endif
#if defined(MC__USE_HIGHS) && !defined(CANON__USE_HIGHS)
  #define CANON__USE_HIGHS
#endif

#ifdef CANON__USE_GUROBI
  #include "mipslv_gurobi.hpp"
#endif
#ifdef CANON__USE_CPLEX
  #include "mipslv_cplex.hpp"
#endif
#ifdef CANON__USE_HIGHS
  #include "mipslv_highs.hpp"
#endif

namespace mc
{

template <typename T> class MIPSLV;

//! @brief Variable of a model built term by term in mc::MIPSLV -- a handle, valid until the
//!        model is reset
class MIPVar
{
  template <typename T> friend class MIPSLV;
  friend class MIPExpr;
public:
  //! @brief Default constructor: no variable
  MIPVar(): _ndx( -1 ) {}
  //! @brief Whether this is no variable
  bool null() const { return _ndx < 0; }
  //! @brief Index of the variable in the model, in the order of creation
  long index() const { return _ndx; }
private:
  explicit MIPVar( long ndx ): _ndx( ndx ) {}
  long _ndx;
};

//! @brief Expression of a model built term by term in mc::MIPSLV, with linear, bilinear and square
//!        terms in the variables and a constant term
class MIPExpr
{
  template <typename T> friend class MIPSLV;
public:
  //! @brief Constant expression
  MIPExpr( double const c=0. ): _cst( c ) {}
  //! @brief Expression c*x
  MIPExpr( MIPVar const& x, double const c=1. ): _cst( 0. ) { add( c, x ); }
  //! @brief Add term c*x
  MIPExpr& add( double const c, MIPVar const& x )
    { _check( x ); if( c != 0. ) _lin[ x._ndx ] += c; return *this; }
  //! @brief Add term c*x*y
  MIPExpr& add( double const c, MIPVar const& x, MIPVar const& y )
    {
      _check( x ); _check( y );
      if( c != 0. ) _quad[ std::minmax( x._ndx, y._ndx ) ] += c;
      return *this;
    }
  //! @brief Constant term
  double constant() const { return _cst; }
  //! @brief Whether the expression has bilinear or square terms
  bool quadratic() const { return !_quad.empty(); }
  MIPExpr& operator+=( MIPExpr const& e )
    {
      for( auto const& [i,c] : e._lin )  _lin[i]  += c;
      for( auto const& [p,c] : e._quad ) _quad[p] += c;
      _cst += e._cst;
      return *this;
    }
  MIPExpr& operator-=( MIPExpr e ){ return *this += ( e *= -1. ); }
  MIPExpr& operator*=( double const a )
    {
      for( auto& [i,c] : _lin )  c *= a;
      for( auto& [p,c] : _quad ) c *= a;
      _cst *= a;
      return *this;
    }
private:
  std::map<long,double> _lin;
  std::map<std::pair<long,long>,double> _quad;
  double _cst;
  static void _check( MIPVar const& x ){ if( x.null() ) throw std::invalid_argument( "MIPExpr: null variable" ); }
};

inline MIPExpr operator+( MIPExpr a, MIPExpr const& b ){ return a += b; }
inline MIPExpr operator-( MIPExpr a, MIPExpr const& b ){ return a -= b; }
inline MIPExpr operator-( MIPExpr a ){ return a *= -1.; }
inline MIPExpr operator*( double const a, MIPExpr e ){ return e *= a; }
inline MIPExpr operator*( MIPExpr e, double const a ){ return e *= a; }
inline MIPExpr operator*( MIPVar const& x, MIPVar const& y ){ MIPExpr e; return e.add( 1., x, y ); }

////////////////////////////////////////////////////////////////////////
//! @brief C++ class for solution of mixed-integer programs with a solver selected at run time
////////////////////////////////////////////////////////////////////////
//! mc::MIPSLV is a C++ class dispatching the construction and solution
//! of a mixed-integer program to mc::MIPSLV_GUROBI, mc::MIPSLV_CPLEX or
//! mc::MIPSLV_HIGHS, selected at run time. Further details can be found
//! at: \ref page_MIPSLV
////////////////////////////////////////////////////////////////////////
template <typename T>
class MIPSLV
: public virtual BASE_OPT
{
public:

  //! @brief MIP solvers
  enum SOLVER_TYPE{
    GUROBI=0,  //!< mc::MIPSLV_GUROBI
    CPLEX,     //!< mc::MIPSLV_CPLEX
    HIGHS      //!< mc::MIPSLV_HIGHS
  };

  //! @brief Safe bounds, see mc::MIPSLV::Options::SAFEBND
  enum SAFE_TYPE{
    NOSAFE=0,  //!< Bound and infeasibility as the solver reports them
    SAFELP,    //!< LP: bound recomputed from the row multipliers, infeasibility checked with a ray; MIP, QCP: bound of the solver with a back-off, infeasibility as the solver reports it
    SAFEALL    //!< Proven bounds and infeasibility only: as SAFELP for an LP, with the integer variables relaxed; no bound otherwise
  };

  //! @brief Variable of a model built term by term
  typedef MIPVar Var;

  //! @brief Expression of a model built term by term
  typedef MIPExpr Expr;

  //! @brief Variable types in a model built term by term
  enum VAR_TYPE{
    CONTINUOUS=0,  //!< Continuous variable
    BINARY,        //!< Binary variable, in {0,1}
    INTEGER        //!< Integer variable
  };

  //! @brief MIP solution status -- same values as in every interfaced solver
  enum STATUS{
     OPTIMAL=0,   //!< Optimal solution found within tolerances
     SUBOPTIMAL,  //!< Unable to satisfy optimality tolerances, but sub-optimal solution available
     INFEASIBLE,  //!< Infeasible, but not unbounded
     INFORUNBND,  //!< Infeasible or unbounded
     UNBOUNDED,   //!< Unbounded
     TIMELIMIT,   //!< Time limit reached
     OTHER        //!< Undefined, or no model
  };

  //! @brief Whether a solver can be used: compiled in and, for GUROBI and CPLEX, whose library is found and starts
  //!        an environment -- for GUROBI, finds a licence (tried once, see mc::grb::usable and mc::cpx::usable)
  static bool available
    ( SOLVER_TYPE const slv )
    {
      switch( slv ){
#ifdef CANON__USE_GUROBI
        case GUROBI: return grb::usable();
#endif
#ifdef CANON__USE_CPLEX
        case CPLEX:  return cpx::usable();
#endif
#ifdef CANON__USE_HIGHS
        case HIGHS:  return true;
#endif
        default:     return false;
      }
    }

  //! @brief Why a solver cannot be used: not compiled in, or -- GUROBI, CPLEX -- no library found, or for GUROBI no
  //!        licence found; empty for a solver that can be used
  static std::string unavailable_reason
    ( SOLVER_TYPE const slv )
    {
      if( available( slv ) ) return "";
      std::string why;
#ifdef CANON__USE_GUROBI
      if( slv == GUROBI && !grb::usable( &why ) ) return name( slv ) + ": " + why;
#endif
#ifdef CANON__USE_CPLEX
      if( slv == CPLEX && !cpx::usable( &why ) ) return name( slv ) + ": " + why;
#endif
      return name( slv ) + ": not compiled in";
    }

  //! @brief Solver name
  static std::string name
    ( SOLVER_TYPE const slv )
    {
      switch( slv ){
        case GUROBI: return "GUROBI";
        case CPLEX:  return "CPLEX";
        case HIGHS:  return "HIGHS";
        default:     return "UNKNOWN";
      }
    }

  //! @brief Constraint added to a MIP model -- holds the constraint of the solver that built
  //!        it, and is only accepted by the model it was added to
  struct t_MIPCtr
  {
    //! @brief Whether this is no constraint (dummy or removed constraint)
    bool null
      ()
      const
      { return solver < 0; }

    //! @brief Solver of the constraint (-1: none)
    int solver = -1;
    //! @brief Model of the constraint, as numbered by mc::MIPSLV (0: none)
    unsigned long model = 0;
#ifdef CANON__USE_GUROBI
    //! @brief Constraint in mc::MIPSLV_GUROBI
    typename MIPSLV_GUROBI<T>::t_MIPCtr gurobi{};
#endif
#ifdef CANON__USE_CPLEX
    //! @brief Constraint in mc::MIPSLV_CPLEX
    typename MIPSLV_CPLEX<T>::t_MIPCtr cplex{};
#endif
#ifdef CANON__USE_HIGHS
    //! @brief Constraint in mc::MIPSLV_HIGHS
    typename MIPSLV_HIGHS<T>::t_MIPCtr highs = -1;
#endif
  };

  //! @brief MIPSLV options
  struct Options
  {
    //! @brief Constructor
    Options()
      { reset(); }

    //! @brief Reset options to default: common options, and the default options of each solver
    void reset
      ()
      {
        SOLVER     = _default_solver();
        CONTRELAX  = false;
        FEASTOL    = 1e-6;
        INTFEASTOL = 1e-5;
        OPTIMTOL   = 1e-6;
        MIPRELGAP  = 1e-4;
        MIPABSGAP  = 1e-10;
        TIMELIMIT  = 6e2;
        THREADS    = 0;
        POOLSIZE   = 1;
        DISPLEVEL  = 1;
        SAFEBND    = NOSAFE;
        SAFEBKOFF  = 1e-6;
        SAFEPOLISH = true;
        CUTCOEFMAX = 1e15;
        CUTRHSMAX  = 1e20;
        OUTPUTFILE.clear();
#ifdef CANON__USE_GUROBI
        GUROBI.reset();
#endif
#ifdef CANON__USE_CPLEX
        CPLEX.reset();
#endif
#ifdef CANON__USE_HIGHS
        HIGHS.reset();
#endif
      }

    //! @brief Interval type of the solver class
    typedef T t_Interval;

    //! @brief Constructor from the options of mc::MIPSLV with another interval type
    template <typename OPT, typename = std::enable_if_t<
      !std::is_same_v<OPT,Options> && std::is_same_v<OPT,typename MIPSLV<typename OPT::t_Interval>::Options> >>
    Options ( OPT const& options )
      { *this = options; }

    //! @brief Assignment of the options of mc::MIPSLV with another interval type, e.g. to pass
    //!        the options of one solver to a class holding a solver over another interval type
    template <typename OPT, typename = std::enable_if_t<
      !std::is_same_v<OPT,Options> && std::is_same_v<OPT,typename MIPSLV<typename OPT::t_Interval>::Options> >>
    Options& operator= ( OPT const& options )
      {
        SOLVER     = (SOLVER_TYPE)(int)options.SOLVER;
        CONTRELAX  = options.CONTRELAX;
        FEASTOL    = options.FEASTOL;
        INTFEASTOL = options.INTFEASTOL;
        OPTIMTOL   = options.OPTIMTOL;
        MIPRELGAP  = options.MIPRELGAP;
        MIPABSGAP  = options.MIPABSGAP;
        TIMELIMIT  = options.TIMELIMIT;
        THREADS    = options.THREADS;
        POOLSIZE   = options.POOLSIZE;
        DISPLEVEL  = options.DISPLEVEL;
        SAFEBND    = (SAFE_TYPE)(int)options.SAFEBND;
        SAFEBKOFF  = options.SAFEBKOFF;
        SAFEPOLISH = options.SAFEPOLISH;
        CUTCOEFMAX = options.CUTCOEFMAX;
        CUTRHSMAX  = options.CUTRHSMAX;
        OUTPUTFILE = options.OUTPUTFILE;
#ifdef CANON__USE_GUROBI
        GUROBI     = options.GUROBI;
#endif
#ifdef CANON__USE_CPLEX
        CPLEX      = options.CPLEX;
#endif
#ifdef CANON__USE_HIGHS
        HIGHS      = options.HIGHS;
#endif
        return *this;
      }

    //! @brief Selected solver [Default: first that can be used among GUROBI, CPLEX, HIGHS -- a Community Edition of CPLEX after HIGHS]
    SOLVER_TYPE SOLVER;
    //! @brief Whether to relax the binary/integer variables as continuous variables, and to leave out the SOS constraints -- applies to the variables and cuts added after it is set [Default: false]
    bool CONTRELAX;
    //! @brief Primal feasibility tolerance [Default: 1e-6]
    double FEASTOL;
    //! @brief Integer feasibility tolerance [Default: 1e-5]
    double INTFEASTOL;
    //! @brief Dual feasibility (optimality) tolerance [Default: 1e-6]
    double OPTIMTOL;
    //! @brief Relative gap for termination of the MIP solve [Default: 1e-4]
    double MIPRELGAP;
    //! @brief Absolute gap for termination of the MIP solve [Default: 1e-10]
    double MIPABSGAP;
    //! @brief Maximum run time in seconds [Default: 600]
    double TIMELIMIT;
    //! @brief Maximum number of threads, 0 to let the solver decide [Default: 0]
    unsigned THREADS;
    //! @brief Largest number of feasible solutions of a solve that mc::MIPSLV::get_variable returns, the best one first: those that the solver keeps in its solution pool (GUROBI: PoolSolutions, set to POOLSIZE above its default 10; CPLEX: solution pool; HIGHS: the improving solutions, saved with mip_improving_solution_save above 1) [Default: 1]
    unsigned POOLSIZE;
    //! @brief Display level: 0 for no output, 1 for the solver's iterations, 2 to add the solution [Default: 1]
    int DISPLEVEL;
    //! @brief Safe bounds: whether mc::MIPSLV::get_objective_bound and mc::MIPSLV::get_status are checked after a solve, see the section on safe bounds [Default: NOSAFE; SAFELP in mc::MINLPBND]
    SAFE_TYPE SAFEBND;
    //! @brief Back-off of a bound that cannot be proven with SAFEBND = SAFELP, relative to 1 + the magnitude of the bound [Default: 1e-6]
    double SAFEBKOFF;
    //! @brief With safe bounds, whether an LP whose proven bound is further than 10*SAFEBKOFF (relative to 1 + the magnitude of the bound) from the solver's value is solved again with the tightest tolerances, for better multipliers [Default: true]
    bool SAFEPOLISH;
    //! @brief Magnitude from which a coefficient of a cut of a polyhedral image is too large for a solver: the cut is left out of the model, see mc::MIPSLV::dropped; infinity to keep every finite coefficient. HiGHS leaves out a row with a coefficient of 1e15 or more by itself [Default: 1e15]
    double CUTCOEFMAX;
    //! @brief Magnitude from which the right-hand side of a cut of a polyhedral image is too large for a solver, which takes it as infinite: the cut is left out of the model, see mc::MIPSLV::dropped; infinity to keep every finite right-hand side [Default: 1e20]
    double CUTRHSMAX;
    //! @brief Name of a file where the model is written before each solve, e.g. with suffix .lp or .mps [Default: none]
    std::string OUTPUTFILE;

#ifdef CANON__USE_GUROBI
    //! @brief GUROBI-specific options (the common options above override the same fields)
    typename MIPSLV_GUROBI<T>::Options GUROBI;
#endif
#ifdef CANON__USE_CPLEX
    //! @brief CPLEX-specific options (the common options above override the same fields)
    typename MIPSLV_CPLEX<T>::Options CPLEX;
#endif
#ifdef CANON__USE_HIGHS
    //! @brief HIGHS-specific options (the common options above override the same fields)
    typename MIPSLV_HIGHS<T>::Options HIGHS;
#endif

    //! @brief Display the common options and the options of the selected solver
    void display
      ( std::ostream& out=std::cout )
      const
      {
        out << std::left << std::scientific << std::setprecision(1)
            << std::setw(20) << "  SOLVER"     << MIPSLV<T>::name( SOLVER )    << std::endl
            << std::setw(20) << "  CONTRELAX"  << CONTRELAX                    << std::endl
            << std::setw(20) << "  FEASTOL"    << FEASTOL                      << std::endl
            << std::setw(20) << "  INTFEASTOL" << INTFEASTOL                   << std::endl
            << std::setw(20) << "  OPTIMTOL"   << OPTIMTOL                     << std::endl
            << std::setw(20) << "  MIPRELGAP"  << MIPRELGAP                    << std::endl
            << std::setw(20) << "  MIPABSGAP"  << MIPABSGAP                    << std::endl
            << std::setw(20) << "  TIMELIMIT"  << (TIMELIMIT>0?TIMELIMIT:0.)   << std::endl
            << std::setw(20) << "  THREADS"    << THREADS                      << std::endl
            << std::setw(20) << "  POOLSIZE"   << POOLSIZE                     << std::endl
            << std::setw(20) << "  DISPLEVEL"  << DISPLEVEL                    << std::endl
            << std::setw(20) << "  SAFEBND"    << (int)SAFEBND                 << std::endl
            << std::setw(20) << "  SAFEBKOFF"  << SAFEBKOFF                    << std::endl
            << std::setw(20) << "  SAFEPOLISH" << SAFEPOLISH                   << std::endl
            << std::setw(20) << "  CUTCOEFMAX" << CUTCOEFMAX                   << std::endl
            << std::setw(20) << "  CUTRHSMAX"  << CUTRHSMAX                    << std::endl
            << std::setw(20) << "  OUTPUTFILE" << OUTPUTFILE                   << std::endl;
      }

  private:
    static SOLVER_TYPE _default_solver
      ()
      {
        // The Community Edition of CPLEX, limited to small models, comes after HIGHS
        bool cplexce = false;
#ifdef CANON__USE_CPLEX
        cplexce = cpx::community();
#endif
        for( int s = MIPSLV<T>::GUROBI; s <= MIPSLV<T>::HIGHS; ++s )
          if( !( s == MIPSLV<T>::CPLEX && cplexce ) && MIPSLV<T>::available( (SOLVER_TYPE)s ) ) return (SOLVER_TYPE)s;
        if( cplexce ) return MIPSLV<T>::CPLEX;
        return MIPSLV<T>::GUROBI;
      }
  } options;

  //! @brief MIPSLV exceptions
  class Exceptions
  {
  public:
    //! @brief Enumeration type for MIPSLV exceptions
    enum TYPE{
      MODEL=0,       //!< No model to act on: no polyhedral image set with set_cuts
      SOLUTION,      //!< No solution: no solve since the model was last changed, infeasible/unbounded model, or no feasible point found (e.g. before a time limit)
      SOLVER,        //!< Selected solver changed since the model was started
      UNAVAILABLE,   //!< Selected solver not compiled in
      HANDLE,        //!< Constraint of another solver or model
      FAILURE,       //!< Error raised by the underlying solver
      VARIABLE,      //!< Value queried for a variable that is not in the model
      BOUNDS,        //!< Lower bound greater than upper bound, when a variable is added or the model solved
      OBJECTIVE,     //!< Objective with a bilinear or square term
      INTERN=-33     //!< Internal error
    };
    //! @brief Constructor for error <a>ierr</a>, with an optional message
    Exceptions( TYPE ierr, std::string const& msg="" ) : _ierr( ierr ), _msg( msg ){}
    //! @brief Error flag
    int ierr() const { return _ierr; }
    //! @brief Error description
    std::string what() const {
      std::string w;
      switch( _ierr ){
        case MODEL:       w = "MIPSLV::Exceptions  No model"; break;
        case SOLUTION:    w = "MIPSLV::Exceptions  No solution"; break;
        case SOLVER:      w = "MIPSLV::Exceptions  Solver changed since the model was started"; break;
        case UNAVAILABLE: w = "MIPSLV::Exceptions  Solver not available"; break;
        case HANDLE:      w = "MIPSLV::Exceptions  Constraint of another solver or model"; break;
        case FAILURE:     w = "MIPSLV::Exceptions  Solver error"; break;
        case VARIABLE:    w = "MIPSLV::Exceptions  Variable not in the model"; break;
        case BOUNDS:      w = "MIPSLV::Exceptions  Lower bound greater than upper bound"; break;
        case OBJECTIVE:   w = "MIPSLV::Exceptions  Objective with a bilinear or square term"; break;
        case INTERN:
        default:          w = "MIPSLV::Exceptions  Internal error"; break;
      }
      return _msg.empty()? w: w + ": " + _msg;
    }
  private:
    TYPE        _ierr;
    std::string _msg;
  };

  //! @brief Default constructor
  MIPSLV
    ()
    : _active( -1 ), _model( 0 ), _solved( false ), _POLenv( nullptr )
    {}

  //! @brief Destructor
  virtual ~MIPSLV
    ()
    {}

  //! @brief Copy constructor: same options, no model -- the model and its solver are not copied
  MIPSLV
    ( MIPSLV<T> const& src )
    : options( src.options ), _active( -1 ), _model( 0 ), _solved( false ), _POLenv( nullptr )
    {}

  //! @brief Copy assignment: same options, no model -- the current model and solver are released
  MIPSLV<T>& operator=
    ( MIPSLV<T> const& src )
    {
      if( this == &src ) return *this;
      release();
      options = src.options;
      return *this;
    }

  //! @brief Release the model and the solver (e.g. its licence)
  void release
    ();

  //! @brief Solver of the current model -- options.SOLVER if there is no model
  SOLVER_TYPE solver
    ()
    const
    { return _active < 0? options.SOLVER: (SOLVER_TYPE)_active; }

  //! @brief Whether a model was started, by reset or set_cuts
  bool has_model
    ()
    const
    { return _active >= 0; }

  //! @brief Whether the polyhedral image passed to set_cuts was refused for a variable range that
  //!        is not a number, or an objective or constraint added since for such a range, coefficient
  //!        or right-hand side: there is then no model, the calls that build or solve it do
  //!        nothing and get_status returns OTHER
  bool refused
    ()
    const
    { return _refused; }

  //! @brief Number of cuts of the polyhedral image last passed to set_cuts that were left out of
  //!        the model, for a coefficient or a right-hand side that is not finite, or too large
  //!        (options CUTCOEFMAX, CUTRHSMAX)
  unsigned dropped
    ()
    const
    { return _ndropped; }

  //! @brief Start an empty MIP model with the solver options.SOLVER, e.g. to build a model term
  //!        by term -- throws UNAVAILABLE if that solver is not compiled in, in which case no
  //!        model is left
  void reset
    ();

  //! @brief Set the variables and cuts of the polyhedral image env in the MIP model -- in a new
  //!        model with the solver options.SOLVER if reset_ is true or the current model is built
  //!        term by term, else appended to the current model; no model is left if the solver
  //!        rejects the image
  void set_cuts
    ( PolImg<T>* env, bool const reset_=true );

  //! @brief Set objective in MIP
  void set_objective
    ( PolVar<T> const& pObj, t_OBJ const& tObj, bool const appvar_=true );

  //! @brief Set objective in MIP
  void set_objective
    ( unsigned const nObj, PolVar<T> const* pObj, double const* cObj,
      t_OBJ const& tObj, bool const appvar_=true );

  //! @brief Update objective term in MIP
  void update_objective
    ( PolVar<T> const& pObj, double const& cObj, bool const appvar_=true );

  //! @brief Update objective terms in MIP
  void update_objective
    ( unsigned const nObj, PolVar<T> const* pObj, double const* cObj,
      bool const appvar_=true );

  //! @brief Add constraint in MIP
  t_MIPCtr add_constraint
    ( PolVar<T> const& pCtr, t_CTR const& tCtr, const double rhs=0.,
      bool const appvar_=true );

  //! @brief Add constraint in MIP
  t_MIPCtr add_constraint
    ( unsigned const nCtr, PolVar<T> const* pCtr, double const* cCtr,
      t_CTR const& tCtr, double const rhs=0., bool const appvar_=true );

  //! @brief Modify constraint RHS in MIP (no effect on a dummy or removed constraint) --
  //!        throws HANDLE for a constraint of another solver or model
  t_MIPCtr& update_constraint
    ( t_MIPCtr& ctr, double const rhs );

  //! @brief Dummy constraint in MIP
  t_MIPCtr dummy_constraint
    ()
    const
    { return t_MIPCtr(); }

  //! @brief Remove constraint from MIP (no effect on a dummy or removed constraint) --
  //!        throws HANDLE for a constraint of another solver or model
  void remove_constraint
    ( t_MIPCtr& ctr );

  //! @brief Solve MIP
  void solve
    ();

  //! @brief Set starting point and branch priority of PolImg variable <a>X</a>
  bool set_variable
    ( PolVar<T> const& X, double const* pval, unsigned const priority,
      bool const appvar_ );

  //! @brief Value of PolImg variable <a>X</a> after last MIP call -- throws VARIABLE if X is
  //!        not in the model, i.e. takes part in no cut, constraint or objective
  double get_variable
    ( PolVar<T> const& X )
    const;

  //! @brief Value of DAG variable <a>X</a> after last MIP call -- throws VARIABLE if X is not
  //!        in the model, i.e. takes part in no cut, constraint or objective
  double get_variable
    ( FFVar const& X )
    const;

  //! @brief Number of feasible solutions of the last MIP call that get_variable returns -- at
  //!        most options.POOLSIZE, 0 if there is no solution
  size_t solution_count
    ()
    const;

  //! @brief Value of PolImg variable <a>X</a> in the solution <a>k</a> of the last MIP call, the
  //!        best one for k = 0, then the other feasible solutions kept by the solver (see
  //!        options.POOLSIZE) -- throws SOLUTION if k is not below solution_count(), VARIABLE if
  //!        X is not in the model
  double get_variable
    ( PolVar<T> const& X, size_t const k )
    const;

  //! @brief Value of DAG variable <a>X</a> in the solution <a>k</a> of the last MIP call (see
  //!        get_variable for a PolImg variable)
  double get_variable
    ( FFVar const& X, size_t const k )
    const;

  //! @brief Optimal cost value after last MIP call
  double get_objective
    ()
    const;

  //! @brief Optimal cost bound after last MIP call
  double get_objective_bound
    ()
    const;

  //! @brief Status after last MIP call (OTHER if there is no model)
  STATUS get_status
    ()
    const;

  //! @brief Whether the last MIP call found a feasible solution, which get_variable and
  //!        get_objective return -- false if the model was not solved since it was last
  //!        changed, or if no feasible solution was found, e.g. before a time limit
  bool has_solution
    ()
    const;

  //! @brief Whether the bound of get_objective_bound, or the infeasibility reported by get_status,
  //!        is proven after the last MIP call: recomputed from the row multipliers of an LP, or
  //!        checked with a ray -- false without safe bounds (options.SAFEBND)
  bool bound_proven
    ()
    const
    { return _solved && _safe.done && _safe.proven; }

  //! @brief Magnitude of the correction made to the bound of the solver after the last MIP call,
  //!        with safe bounds (options.SAFEBND) -- 0 without them
  double bound_correction
    ()
    const
    { return _solved && _safe.done? _safe.corr: 0.; }

  //! @brief Set a bound on the objective that is known to hold for the problem the model relaxes
  //!        -- a lower bound if minimized, an upper bound if maximized -- e.g. from a weaker
  //!        relaxation solved before. With safe bounds (options.SAFEBND), get_objective_bound
  //!        returns the tighter of this bound and the bound of the last solve, and a bound that
  //!        cannot be proven is backed off by at least <a>backoff</a>, e.g. the correction
  //!        bound_correction() of that weaker relaxation. The bound is dropped whenever the
  //!        objective is set or updated, a constraint is modified or removed, or the model is
  //!        reset.
  void set_objective_floor
    ( double const bound, double const backoff=0. )
    { _floor.set = true; _floor.bound = bound; _floor.backoff = std::fabs( backoff ); }

  //! @brief Add a variable in [lb,ub] of type <a>type</a>, named <a>name</a> (default name if empty),
  //!        to a model built term by term
  Var add_variable
    ( double const lb, double const ub, VAR_TYPE const type=CONTINUOUS, std::string const& name="" );

  //! @brief Change the bounds of variable <a>x</a> of a model built term by term, e.g. to fix it
  void set_bounds
    ( Var const& x, double const lb, double const ub );

  //! @brief Change the lower bound of variable <a>x</a> of a model built term by term
  void set_lower
    ( Var const& x, double const lb );

  //! @brief Change the upper bound of variable <a>x</a> of a model built term by term
  void set_upper
    ( Var const& x, double const ub );

  //! @brief Set the start value of variable <a>x</a> of a model built term by term
  void set_start
    ( Var const& x, double const val );

  //! @brief Remove the start value of variable <a>x</a> of a model built term by term
  void clear_start
    ( Var const& x );

  //! @brief Whether variable <a>x</a> of a model built term by term has a start value
  bool has_start
    ( Var const& x )
    const;

  //! @brief Start value of variable <a>x</a> of a model built term by term (NaN if none)
  double get_start
    ( Var const& x )
    const;

  //! @brief Add constraint <a>lhs</a> <a>tCtr</a> <a>rhs</a>, e.g. x + y <= 1, to a model built term
  //!        by term
  void add_constraint
    ( Expr const& lhs, t_CTR const& tCtr, Expr const& rhs=Expr() );

  //! @brief Set the objective of a model built term by term: linear, with a constant term
  void set_objective
    ( Expr const& obj, t_OBJ const& tObj );

  //! @brief Numbers of variables and constraints of a model built term by term
  size_t num_variables
    ()
    const
    { return _tvar.size(); }
  size_t num_constraints
    ()
    const
    { return _tctr.size(); }

  //! @brief Value of variable <a>x</a> of a model built term by term after last MIP call
  double get_variable
    ( Var const& x )
    const;

  //! @brief Value of expression <a>e</a> of a model built term by term after last MIP call
  double get_value
    ( Expr const& e )
    const;

  //! @brief Terminate solve process (no effect if there is no model)
  void terminate
    ();

#ifdef CANON__USE_GUROBI
  //! @brief Underlying GUROBI interface, e.g. for get_model() -- null unless GUROBI holds the current model
  MIPSLV_GUROBI<T>* gurobi
    ()
    const
    { return _active == GUROBI? _gurobi.get(): nullptr; }
#endif
#ifdef CANON__USE_CPLEX
  //! @brief Underlying CPLEX interface, e.g. for get_model() -- null unless CPLEX holds the current model
  MIPSLV_CPLEX<T>* cplex
    ()
    const
    { return _active == CPLEX? _cplex.get(): nullptr; }
#endif
#ifdef CANON__USE_HIGHS
  //! @brief Underlying HIGHS interface, e.g. for get_model() -- null unless HIGHS holds the current model
  MIPSLV_HIGHS<T>* highs
    ()
    const
    { return _active == HIGHS? _highs.get(): nullptr; }
#endif

protected:

  //! @brief Linear program held by the solver, with the multipliers of its rows after a solve
  //!        (dual values, or a ray proving infeasibility), and the bound on its objective or
  //!        the proof of its infeasibility computed from them in the arithmetic <a>T</a>, see
  //!        the section on safe bounds. The solvers fill it in their method get_lp
  struct t_LP
  {
    //! @brief Whether the objective is minimized
    bool minimize = true;
    //! @brief Constant term of the objective
    double objcst = 0.;
    //! @brief Objective coefficients of the variables
    std::vector<double> colobj;
    //! @brief Lower bounds of the variables
    std::vector<double> collb;
    //! @brief Upper bounds of the variables
    std::vector<double> colub;
    //! @brief Coefficients of the linear rows: (variable, coefficient)
    std::vector<std::vector<std::pair<unsigned,double>>> row;
    //! @brief Lower bounds of the rows
    std::vector<double> rowlb;
    //! @brief Upper bounds of the rows
    std::vector<double> rowub;
    //! @brief Multipliers of the rows
    std::vector<double> rowmul;
    //! @brief Values of the variables at the solution, if any
    std::vector<double> colval;
    //! @brief Whether the model has integer variables or SOS constraints
    bool mip = false;
    //! @brief Whether constraints of the model are left out: quadratic, nonlinear, SOS
    bool partial = false;
    //! @brief Magnitude from which a bound is infinite
    double inf = 1e20;

    //! @brief Clear the program
    void clear
      ()
      {
        minimize = true; objcst = 0.; mip = partial = false; inf = 1e20;
        colobj.clear(); collb.clear(); colub.clear();
        row.clear(); rowlb.clear(); rowub.clear(); rowmul.clear(); colval.clear();
      }

    //! @brief Bound on the objective over the rows and variable ranges -- a lower bound if minimized, an upper bound if maximized -- from the multipliers <a>rowmul</a>, evaluated in the arithmetic <a>T</a>; infinite if there is none
    double safe_bound
      ()
      const;

    //! @brief Whether the multipliers <a>rowmul</a> prove that no point meets the rows and variable ranges, in the arithmetic <a>T</a>
    bool safe_infeasible
      ()
      const;

  private:

    //! @brief Lower bound of obj'x over the rows and variable ranges, with the multipliers sgn*rowmul -- repaired first if <a>repair</a> is true, see _repair
    double _lower
      ( std::vector<double> const& obj, double const sgn, bool const repair=false )
      const;

    //! @brief Repair the multipliers <a>y</a>: change one multiplier for each variable whose residual costs the bound, so that these residuals vanish. If one of these variables is unbounded, the new multipliers are enclosed: there are multipliers within <a>yrad</a> of <a>y</a> for which the residuals of the variables flagged in <a>exact</a> are exactly zero; <a>yrad</a> is empty otherwise. Returns false if nothing was changed
    bool _repair
      ( std::vector<double> const& obj, std::vector<double>& y, std::vector<double>& yrad,
        std::vector<char>& exact )
      const;
  };

private:

  //! @brief Solver of the current model (-1: no model)
  int _active;

  //! @brief Number of the current model, unique among all the models started (0: none)
  unsigned long _model;

  //! @brief Whether the model was solved since it was last changed
  bool _solved;

  //! @brief Whether the polyhedral image of the model was refused for a value that is not a number
  bool _refused = false;
  //! @brief Number of cuts left out of the last polyhedral image
  unsigned _ndropped = 0;

  //! @brief Outcome of the safe bounds after the last solve
  struct t_Safe
  {
    //! @brief Whether the bound and status below stand for the solver's
    bool done = false;
    //! @brief Whether the bound or the infeasibility is proven
    bool proven = false;
    //! @brief Whether there is a bound
    bool hasbound = false;
    //! @brief Bound on the objective, without the constant of a model built term by term
    double bound = 0.;
    //! @brief Magnitude of the correction made to the solver's bound
    double corr = 0.;
    //! @brief Status
    STATUS status = OTHER;
  } _safe;

  //! @brief Bound known to hold for the problem the model relaxes, see set_objective_floor
  struct t_Floor
  {
    bool set = false;
    double bound = 0.;
    double backoff = 0.;
  } _floor;

  //! @brief Whether the objective last set is minimized
  bool _objmin = true;

  //! @brief Bound and status of the last solve with safe bounds
  void _safeguard
    ( bool const retry );

  //! @brief Polyhedral image of the current model
  PolImg<T>* _POLenv;

  //! @brief Recorded variable of a model built term by term
  struct t_TermVar{
    double lb, ub;
    VAR_TYPE type;
    std::string name;
    bool hasstart;
    double start;
  };

  //! @brief Recorded constraint of a model built term by term: expr type 0
  struct t_TermCtr{
    Expr expr;
    t_CTR type;
  };

  //! @brief DAG and polyhedral image of a model built term by term. The DAG variables are kept in a
  //!        deque, since the polyhedral image refers to them by address
  struct t_TermImg{
    FFGraph DAG;
    std::deque<FFVar> X;
    PolImg<T> Env;
    std::vector<PolVar<T>> PX;
  };

  //! @brief Whether the current model is built term by term
  bool _terms = false;
  //! @brief Variables of a model built term by term
  std::vector<t_TermVar> _tvar;
  //! @brief Constraints of a model built term by term
  std::vector<t_TermCtr> _tctr;
  //! @brief Objective of a model built term by term
  Expr _tobj;
  //! @brief Objective sense of a model built term by term
  t_OBJ _tsense = BASE_OPT::MIN;
  //! @brief Image of a model built term by term -- declared before the solvers, which refer to
  //!        it, so destroyed after them
  std::unique_ptr<t_TermImg> _timg;

#ifdef CANON__USE_GUROBI
  std::unique_ptr< MIPSLV_GUROBI<T> > _gurobi;
#endif
#ifdef CANON__USE_CPLEX
  std::unique_ptr< MIPSLV_CPLEX<T> >  _cplex;
#endif
#ifdef CANON__USE_HIGHS
  std::unique_ptr< MIPSLV_HIGHS<T> >  _highs;
#endif

  //! @brief Number for a new model
  static unsigned long _new_model
    ()
    {
      static std::atomic<unsigned long> count{ 0 };
      return ++count;
    }

  //! @brief Release the current model and its solver
  void _release
    ();

  //! @brief Start an empty model in the solver
  void _reset
    ();

  //! @brief Clear a model built term by term
  void _clear_terms
    ();

  //! @brief Refuse a change of a model built term by term if the model was set with set_cuts, and
  //!        switch to a model built term by term after reset
  void _require_terms
    ();

  //! @brief Variable of a model built term by term, or VARIABLE
  t_TermVar& _term_var
    ( Var const& x );
  t_TermVar const& _term_var
    ( Var const& x )
    const;

  //! @brief Refuse a call with variables of type PolVar that changes a model built term by term
  void _require_image
    ()
    const;

  //! @brief Pass a model built term by term to the solver, through its DAG and polyhedral image
  void _pass_terms
    ();

  //! @brief Start a model with the solver options.SOLVER, releasing the model of another solver
  void _start
    ();

  //! @brief Refuse a call that builds or solves the model if the selected solver is not
  //!        compiled in, if no polyhedral image was set, or if another solver is now selected;
  //!        copy the options to the solver otherwise
  void _require_model
    ();

  //! @brief Refuse a query for the solution if there is none: no solve since the model was last
  //!        changed, infeasible or unbounded model, or -- with incumbent -- no feasible point
  void _require_solution
    ( bool const incumbent=true )
    const;

  //! @brief Refuse a constraint of another solver or model
  void _require_handle
    ( t_MIPCtr const& ctr )
    const;

  //! @brief Whether a number, or a bound of a range, is not a number
  static bool _nan
    ( double const& d )
    { return d != d; }
  static bool _nan
    ( T const& R )
    { return _nan( Op<T>::l( R ) ) || _nan( Op<T>::u( R ) ); }

  //! @brief Whether the range of a variable of the polyhedral image, as passed to the solvers,
  //!        or one of <a>n</a> coefficients, is not a number
  bool _nan
    ( PolImg<T> const* env, unsigned const n, PolVar<T> const* pVar, double const* pCoef=nullptr )
    const;

  //! @brief Whether a variable range of the polyhedral image is not a number, among those of its
  //!        auxiliary variables and of the variables of the cuts that are not in <a>drop</a>
  bool _nan
    ( PolImg<T> const* env, std::set<PolCut<T> const*> const& drop )
    const;

  //! @brief Cuts of the polyhedral image with a coefficient or a right-hand side that is not finite,
  //!        or of magnitude options.CUTCOEFMAX or options.CUTRHSMAX or more
  std::set<PolCut<T> const*> _nonfinite
    ( PolImg<T> const* env )
    const;

  //! @brief Refuse the polyhedral image of the current model: no model is left
  void _refuse
    ();

  //! @brief Copy the options to the current solver
  void _set_options
    ();

  //! @brief Copy the common options over the same fields of a solver's options
  template <typename OPT>
  void _set_common
    ( OPT& opt )
    const
    {
      // with SAFEALL the integer variables are relaxed, so that the model is an LP where possible
      opt.CONTRELAX  = options.CONTRELAX || options.SAFEBND == SAFEALL;
      opt.DUALRAY    = options.SAFEBND != NOSAFE;
      opt.FEASTOL    = options.FEASTOL;
      opt.INTFEASTOL = options.INTFEASTOL;
      opt.OPTIMTOL   = options.OPTIMTOL;
      opt.MIPRELGAP  = options.MIPRELGAP;
      opt.MIPABSGAP  = options.MIPABSGAP;
      opt.TIMELIMIT  = options.TIMELIMIT;
      opt.THREADS    = options.THREADS;
      opt.POOLSIZE   = options.POOLSIZE;
      opt.DISPLEVEL  = options.DISPLEVEL;
      opt.OUTPUTFILE = options.OUTPUTFILE;
    }

  //! @brief Status of a solver as STATUS -- the enumerations have the same values
  template <typename SLV>
  static STATUS _status
    ( SLV const& slv )
    {
      static_assert( (int)SLV::OPTIMAL    == (int)OPTIMAL    && (int)SLV::SUBOPTIMAL == (int)SUBOPTIMAL
                  && (int)SLV::INFEASIBLE == (int)INFEASIBLE && (int)SLV::INFORUNBND == (int)INFORUNBND
                  && (int)SLV::UNBOUNDED  == (int)UNBOUNDED  && (int)SLV::TIMELIMIT  == (int)TIMELIMIT
                  && (int)SLV::OTHER      == (int)OTHER, "MIPSLV::STATUS differs from the solver's STATUS" );
      return (STATUS)(int)slv.get_status();
    }

#ifdef CANON__USE_GUROBI
  //! @brief Constraint of a solver within a t_MIPCtr
  static typename MIPSLV_GUROBI<T>::t_MIPCtr& _handle
    ( t_MIPCtr& ctr, MIPSLV_GUROBI<T> const& )
    { return ctr.gurobi; }
#endif
#ifdef CANON__USE_CPLEX
  static typename MIPSLV_CPLEX<T>::t_MIPCtr& _handle
    ( t_MIPCtr& ctr, MIPSLV_CPLEX<T> const& )
    { return ctr.cplex; }
#endif
#ifdef CANON__USE_HIGHS
  static typename MIPSLV_HIGHS<T>::t_MIPCtr& _handle
    ( t_MIPCtr& ctr, MIPSLV_HIGHS<T> const& )
    { return ctr.highs; }
#endif

  //! @brief Add a constraint with add, called on the solver of the current model
  template <typename F>
  t_MIPCtr _add_constraint
    ( F&& add );

  //! @brief Rethrow an error of the underlying solver
  [[noreturn]] static void _failure
    ( SOLVER_TYPE const slv, std::string const& msg )
    { throw Exceptions( Exceptions::FAILURE, name( slv ) + ": " + msg ); }

  //! @brief Call f on the solver of the current model, f being called with a reference to
  //!        MIPSLV_GUROBI<T>, MIPSLV_CPLEX<T> or MIPSLV_HIGHS<T>, and return its result as R;
  //!        errors of the underlying solver are rethrown as Exceptions::FAILURE
  template <typename R, typename F>
  R _apply
    ( F&& f )
    const;
};

template <typename T>
template <typename R, typename F>
inline R
MIPSLV<T>::_apply
( F&& f )
const
{
  switch( _active ){
#ifdef CANON__USE_GUROBI
    case GUROBI:
      try{ return f( *_gurobi ); }
      catch( Exceptions const& ){ throw; }
      catch( GRBException const& e ){
        _failure( GUROBI, e.getMessage() + " (error code " + std::to_string( e.getErrorCode() ) + ")" );
      }
      catch( std::exception const& e ){ _failure( GUROBI, e.what() ); }
#endif
#ifdef CANON__USE_CPLEX
    case CPLEX:
      try{ return f( *_cplex ); }
      catch( Exceptions const& ){ throw; }
      catch( CPXException const& e ){
        _failure( CPLEX, e.getMessage() + " (error code " + std::to_string( e.getErrorCode() ) + ")" );
      }
      catch( std::exception const& e ){ _failure( CPLEX, e.what() ); }
#endif
#ifdef CANON__USE_HIGHS
    case HIGHS:
      try{ return f( *_highs ); }
      catch( Exceptions const& ){ throw; }
      catch( std::exception const& e ){ _failure( HIGHS, e.what() ); }
#endif
    default:
      throw Exceptions( Exceptions::MODEL, "call set_cuts() first" );
  }
}

template <typename T>
inline void
MIPSLV<T>::_release
()
{
  _active = -1;
  _model  = 0;
  _solved = false;
  _refused = false;
  _ndropped = 0;
  _POLenv = nullptr;
#ifdef CANON__USE_GUROBI
  _gurobi.reset();
#endif
#ifdef CANON__USE_CPLEX
  _cplex.reset();
#endif
#ifdef CANON__USE_HIGHS
  _highs.reset();
#endif
}

template <typename T>
inline void
MIPSLV<T>::_start
()
{
  // A solver that is not compiled in leaves no model behind
  if( !available( options.SOLVER ) ){
    _release();
    throw Exceptions( Exceptions::UNAVAILABLE, unavailable_reason( options.SOLVER ) );
  }

  // The solver of the previous model is kept if selected again (e.g. its licence stays checked out)
  if( _active != options.SOLVER ){
    _release();
    try{
      switch( options.SOLVER ){
#ifdef CANON__USE_GUROBI
        case GUROBI: _gurobi = std::make_unique< MIPSLV_GUROBI<T> >(); break;
#endif
#ifdef CANON__USE_CPLEX
        case CPLEX:  _cplex  = std::make_unique< MIPSLV_CPLEX<T> >();  break;
#endif
#ifdef CANON__USE_HIGHS
        case HIGHS:  _highs  = std::make_unique< MIPSLV_HIGHS<T> >();  break;
#endif
        default: throw Exceptions( Exceptions::INTERN );
      }
    }
    catch( Exceptions const& ){ throw; }
#ifdef CANON__USE_GUROBI
    catch( GRBException const& e ){ _failure( options.SOLVER, e.getMessage() ); }
#endif
#ifdef CANON__USE_CPLEX
    catch( CPXException const& e ){ _failure( options.SOLVER, e.getMessage() ); }
#endif
    catch( std::exception const& e ){ _failure( options.SOLVER, e.what() ); }
    _active = options.SOLVER;
  }

  _model  = _new_model();
  _solved = false;
  _refused = false;
  _ndropped = 0;
  _POLenv = nullptr;
  _set_options();
}

template <typename T>
inline bool
MIPSLV<T>::_nan
( PolImg<T> const* env, unsigned const n, PolVar<T> const* pVar, double const* pCoef )
const
{
  for( unsigned k=0; k<n; k++ ){
    if( pCoef && _nan( pCoef[k] ) ) return true;
    // a copy of a DAG variable stands for its entry in the image, whose range the solvers read
    PolVar<T> const* pV = pVar + k;
    if( env && ( pV->id().first == PolVar<T>::VARCONT || pV->id().first == PolVar<T>::VARINT ) ){
      auto itv = env->Vars().find( pV->var().id() );
      if( itv != env->Vars().end() ) pV = itv->second;
    }
    if( _nan( pV->range() ) ) return true;
  }
  return false;
}

template <typename T>
inline bool
MIPSLV<T>::_nan
( PolImg<T> const* env, std::set<PolCut<T> const*> const& drop )
const
{
  for( auto const* paux : env->Aux() )
    if( _nan( paux->range() ) ) return true;
  for( auto const* pcut : env->Cuts() ){
    if( drop.count( pcut ) ) continue;
    if( _nan( env, pcut->nvar(), pcut->var() ) || _nan( env, pcut->nqvar(), pcut->qvar1() )
     || _nan( env, pcut->nqvar(), pcut->qvar2() ) ) return true;
  }
  return false;
}

template <typename T>
inline std::set<PolCut<T> const*>
MIPSLV<T>::_nonfinite
( PolImg<T> const* env )
const
{
  // not finite, or too large for a solver: the comparison is false for a NaN
  double const coefmax = options.CUTCOEFMAX, rhsmax = options.CUTRHSMAX;
  auto const coefok = [=]( double const c ){ return std::fabs( c ) < coefmax; };
  std::set<PolCut<T> const*> drop;
  for( auto const* pcut : env->Cuts() ){
    bool finite = ( std::fabs( pcut->rhs() ) < rhsmax );
    // a nonlinear cut holds its variables without coefficients
    if( pcut->type() != PolCut<T>::NLIN )
      for( unsigned k=0; finite && k<pcut->nvar(); k++ ) finite = coefok( pcut->coef()[k] );
    for( unsigned k=0; finite && k<pcut->nqvar(); k++ ) finite = coefok( pcut->qcoef()[k] );
    if( !finite ) drop.insert( pcut );
  }
  return drop;
}

template <typename T>
inline void
MIPSLV<T>::_refuse
()
{
  _release();
  _refused = true;
}

template <typename T>
inline void
MIPSLV<T>::_require_model
()
{
  // A solver that is not compiled in is refused, with the current model left as it is
  if( !available( options.SOLVER ) )
    throw Exceptions( Exceptions::UNAVAILABLE, unavailable_reason( options.SOLVER ) );
  // The solvers need the polyhedral image to add variables to the model
  if( _active < 0 || !_POLenv )
    throw Exceptions( Exceptions::MODEL, "call set_cuts() first" );
  if( _active != options.SOLVER )
    throw Exceptions( Exceptions::SOLVER, "model started with " + name( (SOLVER_TYPE)_active )
                      + ", now " + name( options.SOLVER ) + " selected; call reset() or set_cuts()" );
  _set_options();
}

template <typename T>
inline void
MIPSLV<T>::_require_solution
( bool const incumbent )
const
{
  // a model built term by term is passed to the solver by solve
  if( _terms && !_solved )
    throw Exceptions( Exceptions::SOLUTION, "no solve since the model was last changed" );
  if( _refused )
    throw Exceptions( Exceptions::SOLUTION, "polyhedral image refused: range or coefficient that is not a number" );
  if( _active < 0 || !_POLenv )
    throw Exceptions( Exceptions::MODEL, "call set_cuts() first" );
  if( !_solved )
    throw Exceptions( Exceptions::SOLUTION, "no solve since the model was last changed" );
  switch( get_status() ){
    case INFEASIBLE: case INFORUNBND: case UNBOUNDED:
      throw Exceptions( Exceptions::SOLUTION, "infeasible or unbounded model" );
    default: break;
  }
  if( incumbent && !has_solution() )
    throw Exceptions( Exceptions::SOLUTION, "no feasible solution found" );
}

template <typename T>
inline void
MIPSLV<T>::_require_handle
( t_MIPCtr const& ctr )
const
{
  if( ctr.solver != _active || ctr.model != _model )
    throw Exceptions( Exceptions::HANDLE );
}

template <typename T>
inline void
MIPSLV<T>::_set_options
()
{
  switch( _active ){
#ifdef CANON__USE_GUROBI
    case GUROBI: _gurobi->options = options.GUROBI; _set_common( _gurobi->options ); break;
#endif
#ifdef CANON__USE_CPLEX
    case CPLEX:  _cplex->options  = options.CPLEX;  _set_common( _cplex->options );  break;
#endif
#ifdef CANON__USE_HIGHS
    case HIGHS:  _highs->options  = options.HIGHS;  _set_common( _highs->options );  break;
#endif
    default: break;
  }
}

template <typename T>
inline void
MIPSLV<T>::reset
()
{
  _clear_terms();
  try{ _reset(); }
  catch( ... ){ _timg.reset(); throw; }
  _timg.reset();   // after the solver has dropped it
}

template <typename T>
inline void
MIPSLV<T>::release
()
{
  _clear_terms();
  _release();
  _timg.reset();   // after the solver has dropped it
}

template <typename T>
inline void
MIPSLV<T>::_reset
()
{
  _floor = t_Floor();
  _start();
  try{
    _apply<void>( [&]( auto& slv ){ slv.reset(); } );
  }
  catch( ... ){
    // e.g. no licence: leave no half-built model behind
    _release();
    throw;
  }
}

template <typename T>
inline void
MIPSLV<T>::set_cuts
( PolImg<T>* env, bool const reset_ )
{
  if( !env )
    throw Exceptions( Exceptions::MODEL, "no polyhedral image" );
  // Without reset, the cuts are appended to the current model, started here if there is none
  // or if it is built term by term
  if( reset_ || _active < 0 || _terms ) reset();
  else{
    if( !available( options.SOLVER ) )
      throw Exceptions( Exceptions::UNAVAILABLE, unavailable_reason( options.SOLVER ) );
    if( _active != options.SOLVER )
      throw Exceptions( Exceptions::SOLVER, "model started with " + name( (SOLVER_TYPE)_active )
                        + ", now " + name( options.SOLVER ) + " selected; call reset() or set_cuts()" );
    _set_options();
  }
  _solved = false;
  // A cut with a coefficient or a right-hand side that is not finite, or too large, is left out: the image
  // without it is still a relaxation. An image with a variable range that is not a number is
  // refused: no model, and no exception
  auto const drop = _nonfinite( env );
  _ndropped = drop.size();
  if( _nan( env, drop ) ){ _refuse(); return; }
  _POLenv = env;
  try{
    // the model was reset above, where needed
    _apply<void>( [&]( auto& slv ){ slv.set_cuts( env, false, drop.empty()? nullptr: &drop ); } );
  }
  catch( ... ){
    // e.g. cuts that the solver does not support: leave no half-built model behind
    _release();
    throw;
  }
}

template <typename T>
inline void
MIPSLV<T>::set_objective
( PolVar<T> const& pObj, t_OBJ const& tObj, bool const appvar_ )
{
  if( _refused ) return;
  _require_image();
  _require_model();
  if( _nan( _POLenv, 1, &pObj ) ){ _refuse(); return; }
  _solved = false;
  _floor = t_Floor();
  _objmin = ( tObj == BASE_OPT::MIN );
  _apply<void>( [&]( auto& slv ){ slv.set_objective( pObj, tObj, appvar_ ); } );
}

template <typename T>
inline void
MIPSLV<T>::set_objective
( unsigned const nObj, PolVar<T> const* pObj, double const* cObj,
  t_OBJ const& tObj, bool const appvar_ )
{
  if( _refused ) return;
  _require_image();
  _require_model();
  if( _nan( _POLenv, nObj, pObj, cObj ) ){ _refuse(); return; }
  _solved = false;
  _floor = t_Floor();
  _objmin = ( tObj == BASE_OPT::MIN );
  _apply<void>( [&]( auto& slv ){ slv.set_objective( nObj, pObj, cObj, tObj, appvar_ ); } );
}

template <typename T>
inline void
MIPSLV<T>::update_objective
( PolVar<T> const& pObj, double const& cObj, bool const appvar_ )
{
  if( _refused ) return;
  _require_image();
  _require_model();
  if( _nan( _POLenv, 1, &pObj, &cObj ) ){ _refuse(); return; }
  _solved = false;
  _floor = t_Floor();
  _apply<void>( [&]( auto& slv ){ slv.update_objective( pObj, cObj, appvar_ ); } );
}

template <typename T>
inline void
MIPSLV<T>::update_objective
( unsigned const nObj, PolVar<T> const* pObj, double const* cObj,
  bool const appvar_ )
{
  if( _refused ) return;
  _require_image();
  _require_model();
  if( _nan( _POLenv, nObj, pObj, cObj ) ){ _refuse(); return; }
  _solved = false;
  _floor = t_Floor();
  _apply<void>( [&]( auto& slv ){ slv.update_objective( nObj, pObj, cObj, appvar_ ); } );
}

template <typename T>
template <typename F>
inline typename MIPSLV<T>::t_MIPCtr
MIPSLV<T>::_add_constraint
( F&& add )
{
  if( _refused ) return t_MIPCtr();
  _require_image();
  _require_model();
  _solved = false;
  t_MIPCtr ctr;
  _apply<void>( [&]( auto& slv ){ _handle( ctr, slv ) = add( slv ); } );
  ctr.solver = _active;
  ctr.model  = _model;
  return ctr;
}

template <typename T>
inline typename MIPSLV<T>::t_MIPCtr
MIPSLV<T>::add_constraint
( PolVar<T> const& pCtr, t_CTR const& tCtr, const double rhs,
  bool const appvar_ )
{
  // a constraint with a value that is not a number is refused with the model: dummy constraint
  if( !_refused && _POLenv && ( _nan( rhs ) || _nan( _POLenv, 1, &pCtr ) ) ) _refuse();
  return _add_constraint( [&]( auto& slv ){ return slv.add_constraint( pCtr, tCtr, rhs, appvar_ ); } );
}

template <typename T>
inline typename MIPSLV<T>::t_MIPCtr
MIPSLV<T>::add_constraint
( unsigned const nCtr, PolVar<T> const* pCtr, double const* cCtr,
  t_CTR const& tCtr, double const rhs, bool const appvar_ )
{
  if( !_refused && _POLenv && ( _nan( rhs ) || _nan( _POLenv, nCtr, pCtr, cCtr ) ) ) _refuse();
  return _add_constraint( [&]( auto& slv ){ return slv.add_constraint( nCtr, pCtr, cCtr, tCtr, rhs, appvar_ ); } );
}

template <typename T>
inline typename MIPSLV<T>::t_MIPCtr&
MIPSLV<T>::update_constraint
( t_MIPCtr& ctr, double const rhs )
{
  if( ctr.null() || _refused ) return ctr;
  _require_image();
  _require_handle( ctr );
  _require_model();
  if( _nan( rhs ) ){ _refuse(); return ctr; }
  _solved = false;
  _floor = t_Floor();
  _apply<void>( [&]( auto& slv ){ slv.update_constraint( _handle( ctr, slv ), rhs ); } );
  return ctr;
}

template <typename T>
inline void
MIPSLV<T>::remove_constraint
( t_MIPCtr& ctr )
{
  if( ctr.null() ) return;
  if( _refused ){ ctr = t_MIPCtr(); return; }
  _require_image();
  _require_handle( ctr );
  _require_model();
  _solved = false;
  _floor = t_Floor();
  _apply<void>( [&]( auto& slv ){ slv.remove_constraint( _handle( ctr, slv ) ); } );
  ctr = t_MIPCtr();
}

template <typename T>
inline void
MIPSLV<T>::solve
()
{
  // nothing to solve if the polyhedral image was refused: the status is OTHER
  if( _refused ) return;
  // a model built term by term is passed to the solver here, which keeps the objective floor
  if( _terms ){
    t_Floor const floor = _floor;
    _pass_terms();
    _floor = floor;
  }
  _require_model();
  _solved = false;
  _safe = t_Safe();
  _apply<void>( [&]( auto& slv ){ slv.solve(); } );
  _solved = true;
  if( options.SAFEBND != NOSAFE ) _safeguard( true );
}

template <typename T>
inline void
MIPSLV<T>::_safeguard
( bool const retry )
{
  double const INF = std::numeric_limits<double>::infinity();
  _safe = t_Safe();
  _safe.status = _apply<STATUS>( [&]( auto& slv ){ return _status( slv ); } );

  // The LP held by the solver is only read for a model without integer variables
  t_LP lp;
  bool const ismip = _apply<bool>( [&]( auto& slv ){ return slv.is_mip(); } );
  switch( _safe.status ){

    // Bound: recomputed from the row multipliers of an LP; otherwise the solver's with a back-off
    // (SAFELP), or none (SAFEALL)
    case OPTIMAL: case SUBOPTIMAL: case TIMELIMIT:{
      bool hasslv = true;
      double slvbnd = 0.;
      try{ slvbnd = _apply<double>( [&]( auto& slv ){ return slv.get_objective_bound(); } ); }
      catch( ... ){ hasslv = false; }
      bool const haslp = !ismip && _apply<bool>( [&]( auto& slv ){ return slv.get_lp( lp, false ); } );
      // sense as last set, which a solver may not hold for an objective without terms
      bool const minimize = ( _terms? _tsense == BASE_OPT::MIN: _objmin );
      lp.minimize = minimize;
      if( haslp ){
        _safe.bound    = lp.safe_bound();
        _safe.hasbound = _safe.proven = true;
        // Polish: multipliers that are dual feasible within the optimality tolerance only can
        // leave the bound well short of the solver's value, by the dual infeasibility times the
        // width of a variable range. The LP is then solved again from its solution with the
        // tightest tolerances, for better multipliers; if this fails, the first solution is
        // restored by a third solve
        double const polishtol = 10. * options.SAFEBKOFF;
        if( retry && options.SAFEPOLISH && hasslv
         && !( std::fabs( slvbnd - _safe.bound ) <= polishtol * ( 1. + std::fabs( slvbnd ) ) ) ){
          double const bound0 = _safe.bound;
          _apply<void>( [&]( auto& slv ){ slv.options.FEASTOL = slv.options.OPTIMTOL = 1e-9; slv.solve(); } );
          STATUS const status1 = _apply<STATUS>( [&]( auto& slv ){ return _status( slv ); } );
          t_LP lp1;
          if( ( status1 == OPTIMAL || status1 == SUBOPTIMAL )
           && _apply<bool>( [&]( auto& slv ){ return slv.get_lp( lp1, false ); } ) ){
            lp1.minimize = minimize;
            double const bound1 = lp1.safe_bound();
            _safe.bound  = ( minimize? std::max( bound0, bound1 ): std::min( bound0, bound1 ) );
            _safe.status = status1;
            try{ slvbnd = _apply<double>( [&]( auto& slv ){ return slv.get_objective_bound(); } ); }
            catch( ... ){}
          }
          else{
            _set_options();
            _apply<void>( [&]( auto& slv ){ slv.solve(); } );
          }
        }
      }
      else if( options.SAFEBND == SAFELP && hasslv ){
        double const backoff = std::max( options.SAFEBKOFF * ( 1. + std::fabs( slvbnd ) ), _floor.backoff );
        _safe.bound    = minimize? slvbnd - backoff: slvbnd + backoff;
        _safe.hasbound = true;
      }
      else{
        _safe.bound    = minimize? -INF: INF;
        _safe.hasbound = true;
      }
      // Bound known from elsewhere
      if( _floor.set ){
        double const floor = _floor.bound - ( _terms? _tobj._cst: 0. );
        if( minimize? floor > _safe.bound: floor < _safe.bound ){
          _safe.bound  = floor;
          _safe.proven = false; // as far as this model goes
        }
      }
      if( hasslv && std::isfinite( _safe.bound ) ) _safe.corr = std::fabs( slvbnd - _safe.bound );
      else if( hasslv )                            _safe.corr = INF;
      break;
    }

    // Infeasibility: checked with a ray for an LP, which is solved again without presolve if the
    // solver has none; undecided if it cannot be proven
    case INFEASIBLE:{
      if( ismip ){
        // no proof for a MIP: as the solver reports it (SAFELP), or undecided (SAFEALL)
        if( options.SAFEBND == SAFEALL ) _safe.status = INFORUNBND;
        break;
      }
      bool const hasray = _apply<bool>( [&]( auto& slv ){ return slv.get_lp( lp, true ); } );
      if( hasray && lp.safe_infeasible() ){
        _safe.proven = true;
        break;
      }
      if( retry ){
        _apply<void>( [&]( auto& slv ){ slv.options.PRESOLVE = 0; slv.options.DUALRAY = true; slv.solve(); } );
        _safeguard( false );
        return;
      }
      _safe.status = INFORUNBND;
      break;
    }

    // Infeasible or unbounded, as the presolve of a solver may report without telling which: the
    // model is solved once more without presolve for a definite status, checked as above
    case INFORUNBND:{
      if( retry ){
        _apply<void>( [&]( auto& slv ){ slv.options.PRESOLVE = 0; slv.options.DUALRAY = true; slv.solve(); } );
        _safeguard( false );
        return;
      }
      break;
    }

    default:
      break;
  }
  _safe.done = true;
}

template <typename T>
inline bool
MIPSLV<T>::set_variable
( PolVar<T> const& X, double const* pval, unsigned const priority,
  bool const appvar_ )
{
  if( _refused ) return false;
  _require_image();
  _require_model();
  return _apply<bool>( [&]( auto& slv ){ return slv.set_variable( X, pval, priority, appvar_ ); } );
}

template <typename T>
inline double
MIPSLV<T>::get_variable
( PolVar<T> const& X )
const
{
  _require_solution();
  // the solver interfaces report a variable that is not in the model with std::runtime_error
  return _apply<double>( [&]( auto& slv ){
    try{ return slv.get_variable( X ); }
    catch( std::runtime_error const& e ){ throw Exceptions( Exceptions::VARIABLE, e.what() ); }
  } );
}

template <typename T>
inline double
MIPSLV<T>::get_variable
( FFVar const& X )
const
{
  _require_solution();
  // the solver interfaces report a variable that is not in the model with std::runtime_error
  return _apply<double>( [&]( auto& slv ){
    try{ return slv.get_variable( X ); }
    catch( std::runtime_error const& e ){ throw Exceptions( Exceptions::VARIABLE, e.what() ); }
  } );
}

template <typename T>
inline size_t
MIPSLV<T>::solution_count
()
const
{
  if( !has_solution() ) return 0;
  size_t const n = _apply<size_t>( [&]( auto& slv ){ return slv.solution_count(); } );
  return std::max<size_t>( 1, std::min<size_t>( n, options.POOLSIZE ) );
}

template <typename T>
inline double
MIPSLV<T>::get_variable
( PolVar<T> const& X, size_t const k )
const
{
  if( !k ) return get_variable( X );
  if( k >= solution_count() ) throw Exceptions( Exceptions::SOLUTION );
  return _apply<double>( [&]( auto& slv ){
    try{ return slv.get_variable( X, k ); }
    catch( std::runtime_error const& e ){ throw Exceptions( Exceptions::VARIABLE, e.what() ); }
  } );
}

template <typename T>
inline double
MIPSLV<T>::get_variable
( FFVar const& X, size_t const k )
const
{
  if( !k ) return get_variable( X );
  if( k >= solution_count() ) throw Exceptions( Exceptions::SOLUTION );
  return _apply<double>( [&]( auto& slv ){
    try{ return slv.get_variable( X, k ); }
    catch( std::runtime_error const& e ){ throw Exceptions( Exceptions::VARIABLE, e.what() ); }
  } );
}

template <typename T>
inline double
MIPSLV<T>::get_objective
()
const
{
  _require_solution();
  return _apply<double>( [&]( auto& slv ){ return slv.get_objective(); } ) + ( _terms? _tobj._cst: 0. );
}

template <typename T>
inline double
MIPSLV<T>::get_objective_bound
()
const
{
  _require_solution( false );
  if( _safe.done && _safe.hasbound ) return _safe.bound + ( _terms? _tobj._cst: 0. );
  return _apply<double>( [&]( auto& slv ){ return slv.get_objective_bound(); } ) + ( _terms? _tobj._cst: 0. );
}

template <typename T>
inline typename MIPSLV<T>::STATUS
MIPSLV<T>::get_status
()
const
{
  if( _active < 0 ) return OTHER;
  if( _solved && _safe.done ) return _safe.status;
  return _apply<STATUS>( [&]( auto& slv ){ return _status( slv ); } );
}

template <typename T>
inline bool
MIPSLV<T>::has_solution
()
const
{
  if( _active < 0 || !_POLenv || !_solved ) return false;
  return _apply<bool>( [&]( auto& slv ){ return slv.has_solution(); } );
}

template <typename T>
inline void
MIPSLV<T>::terminate
()
{
  if( _active < 0 ) return;
  _apply<void>( [&]( auto& slv ){ slv.terminate(); } );
}

template <typename T>
inline void
MIPSLV<T>::_clear_terms
()
{
  _terms = false;
  _tvar.clear();
  _tctr.clear();
  _tobj   = Expr();
  _tsense = BASE_OPT::MIN;
}

template <typename T>
inline void
MIPSLV<T>::_require_terms
()
{
  if( _POLenv && !_terms )
    throw Exceptions( Exceptions::MODEL, "model set with set_cuts(); call reset() to build a model term by term" );
  _terms  = true;
  _solved = false;
}

template <typename T>
inline void
MIPSLV<T>::_require_image
()
const
{
  if( _terms )
    throw Exceptions( Exceptions::MODEL, "model built term by term; use the calls with variables of type MIPVar and expressions" );
}

template <typename T>
inline typename MIPSLV<T>::t_TermVar&
MIPSLV<T>::_term_var
( Var const& x )
{
  if( x.null() || x._ndx >= (long)_tvar.size() )
    throw Exceptions( Exceptions::VARIABLE, "not in the model built term by term" );
  return _tvar[ x._ndx ];
}

template <typename T>
inline typename MIPSLV<T>::t_TermVar const&
MIPSLV<T>::_term_var
( Var const& x )
const
{
  if( x.null() || x._ndx >= (long)_tvar.size() )
    throw Exceptions( Exceptions::VARIABLE, "not in the model built term by term" );
  return _tvar[ x._ndx ];
}

template <typename T>
inline typename MIPSLV<T>::Var
MIPSLV<T>::add_variable
( double const lb, double const ub, VAR_TYPE const type, std::string const& name )
{
  _require_terms();
  if( lb > ub ) throw Exceptions( Exceptions::BOUNDS );
  _tvar.push_back( { lb, ub, type, name, false, 0. } );
  return Var( _tvar.size()-1 );
}

template <typename T>
inline void
MIPSLV<T>::set_bounds
( Var const& x, double const lb, double const ub )
{
  auto& v = _term_var( x );
  v.lb = lb; v.ub = ub;
  _solved = false;
}

template <typename T>
inline void
MIPSLV<T>::set_lower
( Var const& x, double const lb )
{
  _term_var( x ).lb = lb;
  _solved = false;
}

template <typename T>
inline void
MIPSLV<T>::set_upper
( Var const& x, double const ub )
{
  _term_var( x ).ub = ub;
  _solved = false;
}

template <typename T>
inline void
MIPSLV<T>::set_start
( Var const& x, double const val )
{
  auto& v = _term_var( x );
  v.hasstart = true; v.start = val;
}

template <typename T>
inline void
MIPSLV<T>::clear_start
( Var const& x )
{
  _term_var( x ).hasstart = false;
}

template <typename T>
inline bool
MIPSLV<T>::has_start
( Var const& x )
const
{
  return _term_var( x ).hasstart;
}

template <typename T>
inline double
MIPSLV<T>::get_start
( Var const& x )
const
{
  auto const& v = _term_var( x );
  return v.hasstart? v.start: std::nan("");
}

template <typename T>
inline void
MIPSLV<T>::add_constraint
( Expr const& lhs, t_CTR const& tCtr, Expr const& rhs )
{
  _require_terms();
  for( auto const& [i,c] : lhs._lin )  _term_var( Var( i ) );
  for( auto const& [i,c] : rhs._lin )  _term_var( Var( i ) );
  for( auto const& [p,c] : lhs._quad ){ _term_var( Var( p.first ) ); _term_var( Var( p.second ) ); }
  for( auto const& [p,c] : rhs._quad ){ _term_var( Var( p.first ) ); _term_var( Var( p.second ) ); }
  _tctr.push_back( { lhs - rhs, tCtr } );
}

template <typename T>
inline void
MIPSLV<T>::set_objective
( Expr const& obj, t_OBJ const& tObj )
{
  _require_terms();
  if( obj.quadratic() ) throw Exceptions( Exceptions::OBJECTIVE );
  for( auto const& [i,c] : obj._lin ) _term_var( Var( i ) );
  _tobj   = obj;
  _tsense = tObj;
  _floor  = t_Floor();
}

template <typename T>
inline double
MIPSLV<T>::get_variable
( Var const& x )
const
{
  _term_var( x );
  _require_solution();
  if( !_terms || !_timg || x._ndx >= (long)_timg->X.size() )
    throw Exceptions( Exceptions::VARIABLE, "not in the model passed to the solver" );
  return get_variable( _timg->X[ x._ndx ] );
}

template <typename T>
inline double
MIPSLV<T>::get_value
( Expr const& e )
const
{
  double v = e._cst;
  for( auto const& [i,c] : e._lin )  v += c * get_variable( Var( i ) );
  for( auto const& [p,c] : e._quad ) v += c * get_variable( Var( p.first ) ) * get_variable( Var( p.second ) );
  return v;
}

template <typename T>
inline void
MIPSLV<T>::_pass_terms
()
{
  for( auto const& v : _tvar )
    if( v.lb > v.ub ) throw Exceptions( Exceptions::BOUNDS );

  // DAG variables and their polyhedral image
  auto img = std::make_unique<t_TermImg>();
  img->PX.resize( _tvar.size() );
  std::vector<bool> used( _tvar.size(), false );
  for( size_t i=0; i<_tvar.size(); i++ ){
    auto const& v = _tvar[i];
    img->X.emplace_back( &img->DAG, v.name );
    img->PX[i].set( &img->Env, img->X.back(), T( v.lb, v.ub ), v.type == CONTINUOUS );
  }

  // Constraints as cuts: linear part, then bilinear and square terms
  std::vector<PolVar<T>> pv;
  std::vector<double> pc;
  for( auto const& [expr,type] : _tctr ){
    pv.clear(); pc.clear();
    for( auto const& [i,c] : expr._lin ){
      if( c == 0. ) continue;
      pv.push_back( img->PX[i] ); pc.push_back( c ); used[i] = true;
    }
    bool hasquad = false;
    for( auto const& [p,c] : expr._quad ) if( c != 0. ) hasquad = true;
    // A constraint without variables, e.g. an empty sum, is kept through a variable fixed at 0
    if( pv.empty() && !hasquad ){
      img->X.emplace_back( &img->DAG );
      img->PX.emplace_back( &img->Env, img->X.back(), T( 0., 0. ) );
      pv.push_back( img->PX.back() ); pc.push_back( 1. );
    }
    typename PolCut<T>::TYPE const tcut = ( type == BASE_OPT::EQ? PolCut<T>::EQ:
                                            type == BASE_OPT::LE? PolCut<T>::LE: PolCut<T>::GE );
    auto it = pv.empty()?
              img->Env.add_cut( nullptr, tcut, -expr._cst ):
              img->Env.add_cut( nullptr, tcut, -expr._cst, pv.size(), pv.data(), pc.data() );
    for( auto const& [p,c] : expr._quad ){
      if( c == 0. ) continue;
      (*it)->append( img->PX[p.first], img->PX[p.second], c );
      used[p.first] = used[p.second] = true;
    }
  }

  // New model in the solver, which is kept from a previous model with the same solver
  _reset();
  _POLenv = &img->Env;
  try{
    _apply<void>( [&]( auto& slv ){ slv.set_cuts( &img->Env, false ); } );
    _timg.swap( img );   // the previous image is released after the solver has dropped it
    img.reset();

    // Objective
    pv.clear(); pc.clear();
    for( auto const& [i,c] : _tobj._lin ){
      if( c == 0. ) continue;
      pv.push_back( _timg->PX[i] ); pc.push_back( c ); used[i] = true;
    }
    if( !pv.empty() )
      _apply<void>( [&]( auto& slv ){ slv.set_objective( pv.size(), pv.data(), pc.data(), _tsense, true ); } );

    // Start values, and the variables that take part in no constraint or objective
    for( size_t i=0; i<_tvar.size(); i++ ){
      if( _tvar[i].hasstart )
        _apply<bool>( [&]( auto& slv ){ return slv.set_variable( _timg->PX[i], &_tvar[i].start, 0, true ); } );
      else if( !used[i] )
        _apply<bool>( [&]( auto& slv ){ return slv.set_variable( _timg->PX[i], nullptr, 0, true ); } );
    }
  }
  catch( ... ){
    // e.g. cuts that the solver does not support: leave no half-built model behind; the model
    // built term by term is kept
    _release();
    img.reset();
    _timg.reset();
    throw;
  }
}

////////////////////////////////////////////////////////////////////////
// Safe bounds of the linear program held by the solver

template <typename T>
inline double
MIPSLV<T>::t_LP::_lower
( std::vector<double> const& obj, double const sgn, bool const repair )
const
{
  double const INF = std::numeric_limits<double>::infinity();
  size_t const ncol = collb.size(), nrow = row.size();

  // Multipliers, the multiplier of a row whose bound on the side it weighs is infinite being
  // taken as zero
  std::vector<double> y( nrow, 0. ), yrad;
  std::vector<char> exact;
  for( size_t i=0; i<nrow && i<rowmul.size(); ++i ){
    double const yi = sgn * rowmul[i];
    if( !( yi != 0. ) || std::isinf( yi ) ) continue; // zero or NaN or infinite
    if( !( std::fabs( yi > 0.? rowlb[i]: rowub[i] ) < inf ) ) continue;
    y[i] = yi;
  }
  if( repair && !_repair( obj, y, yrad, exact ) ) return -INF;
  bool const enclosed = !yrad.empty();

  // Residuals r = obj - A'y and row term. An enclosed multiplier is only known within yrad: the
  // terms are then bounded over the enclosure, the row term y+ bl - y- bu being concave in y
  std::vector<T> res( ncol );
  for( size_t j=0; j<ncol; ++j ) res[j] = obj[j];
  T sum( 0. );
  for( size_t i=0; i<nrow; ++i ){
    T yi( y[i] );
    if( enclosed && yrad[i] > 0. ){
      yi += T( -yrad[i], yrad[i] );
      double const yl = Op<T>::l( yi ), yu = Op<T>::u( yi );
      bool const lfin = ( std::fabs( rowlb[i] ) < inf ), ufin = ( std::fabs( rowub[i] ) < inf );
      if( !( yl <= yu ) || ( yu > 0. && !lfin ) || ( yl < 0. && !ufin ) ) return -INF;
      if( yl >= 0. )      sum += yi * T( rowlb[i] );
      else if( yu <= 0. ) sum += yi * T( rowub[i] );
      else sum += T( std::min( Op<T>::l( T( yl ) * T( rowub[i] ) ), Op<T>::l( T( yu ) * T( rowlb[i] ) ) ) );
    }
    else if( y[i] == 0. ) continue;
    else sum += yi * T( y[i] > 0.? rowlb[i]: rowub[i] );
    for( auto const& [j,a] : row[i] ) res[j] -= T( a ) * yi;
  }

  // Variable terms: minimum of r_j x_j over the range of x_j
  for( size_t j=0; j<ncol; ++j ){
    if( enclosed && exact[j] ) continue; // r_j = 0 for multipliers in the enclosure
    double const rl = Op<T>::l( res[j] ), ru = Op<T>::u( res[j] );
    if( rl == 0. && ru == 0. ) continue;
    if( std::isnan( rl ) || std::isnan( ru ) ) return -INF;
    double xl = collb[j], xu = colub[j];
    if( std::isnan( xl ) || std::isnan( xu ) || xl > xu ) return -INF;
    bool const linf = !( xl > -inf ), uinf = !( xu < inf );
    // an infinite end is harmless when the minimum is at the other end
    if( linf && ru > 0. ) return -INF;
    if( uinf && rl < 0. ) return -INF;
    if( linf && uinf ) continue; // then rl = ru = 0
    if( linf ) xl = xu;
    if( uinf ) xu = xl;
    sum += T( Op<T>::l( T( rl, ru ) * T( xl, xu ) ) );
  }

  double const low = Op<T>::l( sum );
  return std::isnan( low )? -INF: low;
}

template <typename T>
inline bool
MIPSLV<T>::t_LP::_repair
( std::vector<double> const& obj, std::vector<double>& y, std::vector<double>& yrad,
  std::vector<char>& exact )
const
{
  // The multipliers of a solver are dual feasible within a tolerance only: the residual
  // r_j = obj_j - a_j'y of a variable that is not at a bound, which vanishes at an exact optimum,
  // can be of the order of that tolerance, or of the rounding errors at best. The bound then
  // loses |r_j| times the width of the range of the variable, which is large for a wide range,
  // and there is no bound at all for an unbounded variable unless the residual points to a
  // finite end of its range. The repair makes the residuals of such variables vanish by changing
  // one multiplier each, the multipliers being free to choose: any multipliers give a valid
  // bound.
  double const INF = std::numeric_limits<double>::infinity();
  size_t const ncol = collb.size(), nrow = row.size();
  size_t const MAXREPAIR = 100;
  yrad.clear(); exact.clear();

  // Residuals with their magnitude, and scale of the bound
  std::vector<double> r( obj ), mag( ncol );
  for( size_t j=0; j<ncol; ++j ) mag[j] = std::fabs( obj[j] );
  double scale = 1.;
  for( size_t i=0; i<nrow; ++i ){
    if( y[i] == 0. ) continue;
    scale += std::fabs( y[i] * ( y[i] > 0.? rowlb[i]: rowub[i] ) );
    for( auto const& [j,a] : row[i] ){ r[j] -= a * y[i]; mag[j] += std::fabs( a * y[i] ); }
  }

  // Variables to repair, the costliest first:
  // - those unbounded on both sides, and those unbounded on the side that their residual picks:
  //   there is no bound without them (infinite cost);
  // - those unbounded on the other side whose residual is of the order of the rounding errors:
  //   it may change sign with the multipliers;
  // - those whose residual costs more than a small fraction of the bound. The term of variable j
  //   in the bound is r_j times the end of its range that the sign of r_j picks, against r_j
  //   times its value x_j at the solution in the optimum: the cost is |r_j| times the distance
  //   of x_j to that end, zero for a variable at the bound that its residual points to. Without
  //   the solution, the cost is taken over the whole range for the small residuals.
  bool const hasval = ( colval.size() == ncol );
  double rmax = 0.;
  for( size_t j=0; j<ncol; ++j ) rmax = std::max( rmax, std::fabs( r[j] ) );
  std::vector<std::pair<double,size_t>> cand;
  size_t nmust = 0;
  for( size_t j=0; j<ncol; ++j ){
    if( std::isnan( r[j] ) ) return false;
    if( !( mag[j] > 0. ) ) continue; // r_j = 0 exactly
    bool const linf = !( collb[j] > -inf ), uinf = !( colub[j] < inf );
    if( ( linf && uinf ) || ( linf && r[j] > 0. ) || ( uinf && r[j] < 0. ) ){
      cand.push_back( { INF, j } ); ++nmust;
      continue;
    }
    if( ( linf || uinf ) && std::fabs( r[j] ) < 1e-10 * mag[j] ){
      cand.push_back( { std::numeric_limits<double>::max(), j } );
      continue;
    }
    if( r[j] == 0. ) continue;
    double const end = ( r[j] > 0.? collb[j]: colub[j] ); // end picked by the residual, finite
    double cost = 0.;
    if( hasval )
      cost = std::fabs( r[j] * ( colval[j] - end ) );
    else if( std::fabs( r[j] ) <= 1e-4 * rmax ){
      double const other = ( r[j] > 0.? colub[j]: collb[j] );
      if( std::fabs( other ) < inf ) cost = std::fabs( r[j] * ( other - end ) );
    }
    if( !( cost > 1e-9 * scale ) ) continue;
    cand.push_back( { cost, j } );
  }
  if( cand.empty() || nmust > MAXREPAIR ) return false;
  std::stable_sort( cand.begin(), cand.end(), []( auto const& a, auto const& b ){ return a.first > b.first; } );
  if( cand.size() > MAXREPAIR ) cand.resize( MAXREPAIR );

  // One row per variable to repair, whose multiplier is changed: an equality or a row with both
  // bounds finite, where either sign of the multiplier will do, or else a row with a nonzero
  // multiplier; among these, the row where the variable has the largest share of the entries
  std::vector<std::vector<std::pair<size_t,double>>> col( ncol );
  for( size_t i=0; i<nrow; ++i )
    for( auto const& [j,a] : row[i] ) if( a != 0. ) col[j].push_back( { i, a } );
  std::vector<char> used( nrow, 0 );
  std::vector<size_t> vcol, vrow;
  bool enclose = false;
  for( auto const& [cost,j] : cand ){
    double best = 0.; size_t ibest = nrow;
    for( auto const& [i,a] : col[j] ){
      if( used[i] ) continue;
      bool const twosided = ( std::fabs( rowlb[i] ) < inf && std::fabs( rowub[i] ) < inf );
      if( !twosided && y[i] == 0. ) continue;
      double tot = 0.;
      for( auto const& [k,ak] : row[i] ) tot += std::fabs( ak );
      double const share = std::fabs( a ) / tot * ( twosided? 1.: 0.5 );
      if( share > best ){ best = share; ibest = i; }
    }
    if( ibest == nrow ){
      if( cost == INF ) return false; // no bound without this one
      continue;
    }
    used[ibest] = 1;
    vcol.push_back( j ); vrow.push_back( ibest );
    if( !( collb[j] > -inf ) || !( colub[j] < inf ) ) enclose = true;
  }
  size_t const nrep = vcol.size();
  if( !nrep ) return false;

  // Changes d of the multipliers of these rows: sum_k a(row k, col l) d_k = r_l for each variable
  // l, by Gauss-Jordan elimination with partial pivoting, which also gives the inverse R of the
  // matrix M of this system
  std::vector<std::vector<double>> M( nrep, std::vector<double>( nrep, 0. ) );
  for( size_t l=0; l<nrep; ++l )
    for( auto const& [i,a] : col[vcol[l]] )
      for( size_t k=0; k<nrep; ++k ) if( vrow[k] == i ) M[l][k] += a;
  std::vector<std::vector<double>> W( nrep, std::vector<double>( 2*nrep, 0. ) );
  for( size_t l=0; l<nrep; ++l ){
    for( size_t k=0; k<nrep; ++k ) W[l][k] = M[l][k];
    W[l][nrep+l] = 1.;
  }
  for( size_t k=0; k<nrep; ++k ){
    size_t p = k;
    for( size_t l=k+1; l<nrep; ++l ) if( std::fabs( W[l][k] ) > std::fabs( W[p][k] ) ) p = l;
    if( !( std::fabs( W[p][k] ) > 0. ) ) return false; // singular
    std::swap( W[k], W[p] );
    double const piv = W[k][k];
    for( size_t q=k; q<2*nrep; ++q ) W[k][q] /= piv;
    for( size_t l=0; l<nrep; ++l ){
      double const f = W[l][k];
      if( l == k || f == 0. ) continue;
      for( size_t q=k; q<2*nrep; ++q ) W[l][q] -= f * W[k][q];
    }
  }
  std::vector<double> ynew( nrep );
  for( size_t k=0; k<nrep; ++k ){
    double d = 0.;
    for( size_t l=0; l<nrep; ++l ) d += W[k][nrep+l] * r[vcol[l]];
    ynew[k] = y[vrow[k]] + d;
    if( !std::isfinite( ynew[k] ) ) return false;
  }

  // New multipliers, none of which may weigh an infinite side of its row
  for( size_t k=0; k<nrep; ++k )
    if( ynew[k] != 0. && !( std::fabs( ynew[k] > 0.? rowlb[vrow[k]]: rowub[vrow[k]] ) < inf ) ) return false;
  for( size_t k=0; k<nrep; ++k ) y[vrow[k]] = ynew[k];
  if( !enclose ) return true;

  // Enclosure: a residual that is small is not enough for an unbounded variable, it has to
  // vanish, or to be of the right sign. The multipliers Y of the rows changed that solve
  // M Y = b exactly, where b holds the residuals without these rows, are within err of ynew in
  // every component, with rho the residuals at ynew:
  //   err = |R rho| / ( 1 - |I - R M| ) in the maximum norm, provided that |I - R M| < 1
  // (which also shows that M is regular). Both norms are bounded in the arithmetic T
  std::vector<T> rho( nrep ), z( nrep );
  for( size_t l=0; l<nrep; ++l ){
    rho[l] = obj[vcol[l]];
    for( auto const& [i,a] : col[vcol[l]] ) if( y[i] != 0. ) rho[l] -= T( a ) * T( y[i] );
  }
  auto const mig = []( T const& v ){ return std::max( std::fabs( Op<T>::l( v ) ), std::fabs( Op<T>::u( v ) ) ); };
  double alpha = 0., zmax = 0.;
  for( size_t p=0; p<nrep; ++p ){
    z[p] = 0.;
    for( size_t l=0; l<nrep; ++l ) z[p] += T( W[p][nrep+l] ) * rho[l];
    zmax = std::max( zmax, mig( z[p] ) );
    T rowsum( 0. );
    for( size_t q=0; q<nrep; ++q ){
      T c( p == q? 1.: 0. );
      for( size_t l=0; l<nrep; ++l ) c -= T( W[p][nrep+l] ) * T( M[l][q] );
      rowsum += T( mig( c ) );
    }
    alpha = std::max( alpha, Op<T>::u( rowsum ) );
  }
  if( !( alpha < 1. ) || !std::isfinite( zmax ) ) return false;
  double const err = Op<T>::u( T( zmax ) / ( T( 1. ) - T( alpha ) ) );
  if( !std::isfinite( err ) ) return false;
  yrad.assign( nrow, 0. );
  exact.assign( ncol, 0 );
  for( size_t k=0; k<nrep; ++k ){
    yrad[vrow[k]] = std::max( err, std::numeric_limits<double>::denorm_min() );
    exact[vcol[k]] = 1;
  }
  return true;
}

template <typename T>
inline double
MIPSLV<T>::t_LP::safe_bound
()
const
{
  double const INF = std::numeric_limits<double>::infinity();
  size_t const ncol = collb.size();
  if( colub.size() != ncol || colobj.size() != ncol
   || rowlb.size() != row.size() || rowub.size() != row.size() )
    return minimize? -INF: INF;

  // A maximum is bounded through the minimum of the opposite objective
  std::vector<double> obj( colobj );
  if( !minimize ) for( auto& c : obj ) c = -c;

  // The bound holds for any multipliers: both sign conventions are tried, and no multipliers
  double low = _lower( obj, 0. );
  if( rowmul.size() == row.size() ){
    double const lowp = _lower( obj,  1. ), lowm = _lower( obj, -1. );
    low = std::max( low, std::max( lowp, lowm ) );
    // and with the multipliers repaired, see _repair
    low = std::max( low, std::max( _lower( obj, 1., true ), _lower( obj, -1., true ) ) );
  }
  if( !( low > -INF ) ) return minimize? -INF: INF;
  return minimize? Op<T>::l( T( low ) + T( objcst ) ): Op<T>::u( T( objcst ) - T( low ) );
}

template <typename T>
inline bool
MIPSLV<T>::t_LP::safe_infeasible
()
const
{
  size_t const ncol = collb.size();
  if( colub.size() != ncol || rowlb.size() != row.size() || rowub.size() != row.size()
   || rowmul.size() != row.size() )
    return false;
  for( size_t j=0; j<ncol; ++j )
    if( collb[j] > colub[j] ) return true;

  // 0 >= (lower bound of 0'x over the rows and ranges) at any feasible point
  std::vector<double> const obj( ncol, 0. );
  return _lower( obj, 1. ) > 0. || _lower( obj, -1. ) > 0.
      || _lower( obj, 1., true ) > 0. || _lower( obj, -1., true ) > 0.;
}

} // end namespace mc

#endif
