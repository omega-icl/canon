// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

////////////////////////////////////////////////////////////////////////
// check_MIPSLV.cpp
//
// Tests for mc::MIPSLV, the MIP solver whose backend (GUROBI, CPLEX or
// HIGHS) is selected at run time through options.SOLVER:
//
//  - a solver that is not compiled in is refused cleanly (exception
//    UNAVAILABLE, no model left, nothing solved), and the object stays
//    usable;
//  - for every compiled-in solver: an LP and an integer program with known
//    optima; constraints added, updated and removed; start values; common
//    and solver-specific options; model file output; solution refused
//    before a solve, after a model change, for an infeasible model and for
//    a variable that is not in the model; errors of the solver rethrown as
//    MIPSLV::Exceptions;
//  - the piecewise-linear relaxation of problem 71 of Hock & Schittkowski,
//    with the same result as the solver's own class (mc::MIPSLV_GUROBI,
//    mc::MIPSLV_CPLEX, mc::MIPSLV_HIGHS) used directly;
//  - quadratic cuts, from the relaxation of a DAG or built in the polyhedral
//    image (binary times continuous variable): solved by GUROBI, refused by
//    CPLEX (quadratic equalities) and HIGHS;
//  - has_solution: after an optimal solve, and not before a solve, after a
//    model change or for an infeasible model;
//  - models built term by term: expressions, named variables in the model
//    file, bounds and start values changed between solves, constant and
//    empty constraints, variables in no constraint, objective constant,
//    bilinear constraints (GUROBI only), refusal of the calls of the
//    other form of model, copies, and the errors;
//  - a change of solver: refused on the current model, in effect at the
//    next reset()/set_cuts(), with one model solved by every solver in
//    turn on one object;
//  - options constructed and assigned from the options of mc::MIPSLV over
//    another interval type.
//
// Build flags (any subset):
//   -DCANON__USE_GUROBI  -DCANON__USE_CPLEX  -DCANON__USE_HIGHS
//
// Usage: check_MIPSLV [GUROBI] [CPLEX] [HIGHS]
// The arguments restrict the tests to these solvers (default: every solver
// compiled in). A solver that cannot start a model on this machine, e.g.
// for lack of a licence, is skipped with a message.
// Returns the number of failed checks, or 77 if no solver could be tested.
////////////////////////////////////////////////////////////////////////

#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <cstdio>
#include <string>
#include <vector>
#include <cmath>
#include <random>
#include <limits>

#ifdef MC__USE_PROFIL
 #include "mcprofil.hpp"
 typedef INTERVAL I;
#else
 #ifdef MC__USE_BOOST
  #include "mcboost.hpp"
  typedef boost::numeric::interval_lib::save_state<boost::numeric::interval_lib::rounded_transc_opp<double>> T_boost_round;
  typedef boost::numeric::interval_lib::checking_base<double> T_boost_check;
  typedef boost::numeric::interval_lib::policies<T_boost_round,T_boost_check> T_boost_policy;
  typedef boost::numeric::interval<double,T_boost_policy> I;
 #else
  #ifdef MC__USE_FILIB
   #include "mcfilib.hpp"
   typedef filib::interval<double> I;
  #else
   #include "interval.hpp"
   typedef mc::Interval I;
  #endif
 #endif
#endif

#include "interval.hpp"
#include "mipslv.hpp"

typedef mc::MIPSLV<I> MIP;
typedef MIP::Exceptions EXC;
typedef MIP::SOLVER_TYPE SLV;

static int nfail = 0;

static void check( bool ok, std::string const& what ){
  std::cout << ( ok? "  ok    ": "  FAIL  " ) << what << std::endl;
  nfail += !ok;
}
static bool near( double a, double b, double tol=1e-6 ){
  return std::fabs( a - b ) <= tol * ( 1. + std::fabs( b ) );
}
static std::string str( double v ){
  std::ostringstream o; o << std::setprecision(8) << v; return o.str();
}
static std::string str( MIP::STATUS s ){
  static const char* n[] = { "OPTIMAL", "SUBOPTIMAL", "INFEASIBLE", "INFORUNBND", "UNBOUNDED", "TIMELIMIT", "OTHER" };
  return n[s];
}

// Whether calling f throws MIPSLV::Exceptions of type t
template <typename F>
static bool throws( EXC::TYPE t, F&& f, bool disp=false ){
  try{ f(); }
  catch( EXC& e ){
    if( disp ) std::cout << "        " << e.what() << std::endl;
    return e.ierr() == t;
  }
  return false;
}

// Options for the tests, and the solver slv
static void configure( MIP& M, SLV slv ){
  M.options.reset();
  M.options.SOLVER    = slv;
  M.options.DISPLEVEL = 0;
}

// A DAG with its polyhedral image
struct IMAGE
{
  mc::FFGraph                 DAG;
  std::vector<mc::FFVar>      X, F;
  mc::PolImg<I>               Env;
  std::vector<mc::PolVar<I>>  PX, PF;

  void variables( std::vector<I> const& range, bool cont=true ){
    X = DAG.add_vars( range.size() );
    PX.resize( X.size() );
    for( size_t i=0; i<X.size(); i++ ) PX[i].set( &Env, X[i], range[i], cont );
  }
  void relax(){
    PF.resize( F.size() );
    DAG.eval( F, PF, X, PX );
    Env.generate_cuts( PF );
  }
};

// LP: x in [0,4], y in [0,6]; F0 = x+2y, F1 = x+y
static void image_lp( IMAGE& G ){
  G.variables( { I(0.,4.), I(0.,6.) } );
  G.F = { G.X[0]+2.*G.X[1], G.X[0]+G.X[1] };
  G.relax();
}

// IP: x, y integer in [0,3]; F0 = x+y, F1 = 2x+2y
static void image_ip( IMAGE& G ){
  G.variables( { I(0.,3.), I(0.,3.) }, false );
  G.F = { G.X[0]+G.X[1], 2.*G.X[0]+2.*G.X[1] };
  G.relax();
}

// Problem 71 of Hock & Schittkowski on [1,5]^4: F0 objective, F1 >= 25, F2 = 40.
// Without quadratic cuts, the bilinear terms get piecewise-linear cuts with binary
// variables at the breakpoints of x0 and x1, so that the model is a MILP
static void image_hs071( IMAGE& G, bool quad ){
  G.variables( std::vector<I>( 4, I(1.,5.) ) );
  auto const& X = G.X;
  G.F = { (X[0]*X[3])*(X[0]+X[1]+X[2])+X[2], X[0]*X[1]*X[2]*X[3], sqr(X[0])+sqr(X[1])+sqr(X[2])+sqr(X[3]) };
  G.Env.options.AGGREG_LQ       = 1;
  G.Env.options.ALLOW_QUAD      = quad;
  G.Env.options.SANDWICH_MAXCUT = 5;
  if( !quad )
    for( double b : { 2., 3., 4. } ){ G.PX[0].add_breakpt( b ); G.PX[1].add_breakpt( b ); }
  G.relax();
}

// Build and solve the relaxation of problem 71 with Model, which is a mc::MIPSLV or the class
// of one solver: the calls are the same
template <typename MODEL>
static void solve_hs071( MODEL& Model, IMAGE& G ){
  Model.set_cuts( &G.Env );
  Model.set_objective( G.PF[0], mc::BASE_OPT::MIN );
  Model.add_constraint( G.PF[1], mc::BASE_OPT::GE, 25. );
  Model.add_constraint( G.PF[2], mc::BASE_OPT::EQ, 40. );
  Model.solve();
}

////////////////////////////////////////////////////////////////////////
// A solver that is not compiled in
////////////////////////////////////////////////////////////////////////
static void test_unavailable( SLV slv, std::vector<SLV> const& usable )
{
  std::cout << MIP::name( slv ) << ": not available\n";
  IMAGE G; image_lp( G );
  MIP M;
  configure( M, slv );

  check( throws( EXC::UNAVAILABLE, [&]{ M.reset(); }, true ), "reset refused (UNAVAILABLE)" );
  check( throws( EXC::UNAVAILABLE, [&]{ M.set_cuts( &G.Env ); } ), "set_cuts refused" );
  check( throws( EXC::UNAVAILABLE, [&]{ M.set_objective( G.PF[0], mc::BASE_OPT::MAX ); } ), "set_objective refused" );
  check( throws( EXC::UNAVAILABLE, [&]{ M.add_constraint( G.PF[1], mc::BASE_OPT::LE, 5. ); } ), "add_constraint refused" );
  check( throws( EXC::UNAVAILABLE, [&]{ M.solve(); } ), "solve refused" );
  check( !M.has_model() && M.get_status() == MIP::OTHER && M.solver() == slv, "no model, status OTHER" );
  check( throws( EXC::MODEL, [&]{ M.get_objective(); } ) && throws( EXC::MODEL, [&]{ M.get_variable( G.PX[0] ); } ),
         "no solution to read (MODEL)" );
  M.terminate();

  if( usable.empty() ) return;
  SLV const other = usable.front();

  // The object is usable with another solver afterwards
  M.options.SOLVER = other;
  M.set_cuts( &G.Env );
  M.set_objective( G.PF[0], mc::BASE_OPT::MAX );
  M.solve();
  check( M.get_status() == MIP::OPTIMAL && near( M.get_objective(), 16. ),
         "then solved with " + MIP::name( other ) + " on the same object: " + str( M.get_objective() ) );

  // Selected over a model of another solver: the model is neither changed nor solved, and its
  // solution stays readable; no model is left by a reset
  M.options.SOLVER = slv;
  check( throws( EXC::UNAVAILABLE, [&]{ M.solve(); } ) && throws( EXC::UNAVAILABLE, [&]{ M.add_constraint( G.PF[1], mc::BASE_OPT::LE, 5. ); } ),
         "selected over a " + MIP::name( other ) + " model: solve and add_constraint refused" );
  check( M.has_model() && M.solver() == other && near( M.get_objective(), 16. ), "whose solution stays readable" );
  check( throws( EXC::UNAVAILABLE, [&]{ M.reset(); } ) && !M.has_model() && M.get_status() == MIP::OTHER
         && throws( EXC::UNAVAILABLE, [&]{ M.solve(); } ), "reset refused, no model left, solve refused" );
}

////////////////////////////////////////////////////////////////////////
// A compiled-in solver
////////////////////////////////////////////////////////////////////////
static void test_solver( SLV slv )
{
  std::cout << MIP::name( slv ) << std::endl;
  auto const MAX = mc::BASE_OPT::MAX;
  auto const MIN = mc::BASE_OPT::MIN;

  // LP with known optima
  {
    IMAGE G; image_lp( G );
    MIP M;
    configure( M, slv );
    check( !M.has_model() && M.get_status() == MIP::OTHER && throws( EXC::MODEL, [&]{ M.solve(); } )
           && throws( EXC::MODEL, [&]{ M.get_objective(); } ), "before a model: status OTHER, solve and solution refused (MODEL)" );

    M.set_cuts( &G.Env );
    M.set_objective( G.PF[0], MAX );
    check( M.has_model() && M.solver() == slv && throws( EXC::SOLUTION, [&]{ M.get_objective(); }, true ),
           "model set, before a solve: solution refused (SOLUTION)" );
    check( !M.has_solution(), "before a solve: has_solution false" );
    auto ctr = M.add_constraint( G.PF[1], mc::BASE_OPT::LE, 5. );
    M.solve();
    check( M.get_status() == MIP::OPTIMAL && near( M.get_objective(), 10. ) && near( M.get_objective_bound(), 10. ),
           "LP max x+2y s.t. x+y <= 5: optimum " + str( M.get_objective() ) + " (10)" );
    check( near( M.get_variable( G.PX[0] ), 0. ) && near( M.get_variable( G.PX[1] ), 5. )
           && near( M.get_variable( G.X[0] ), 0. ) && near( M.get_variable( G.X[1] ), 5. ) && near( M.get_variable( G.PF[1] ), 5. ),
           "at (0, 5), from the PolVar and the FFVar" );
    check( M.has_solution(), "after an optimal solve: has_solution true" );

    // A variable of the image that takes part in no cut, constraint or objective is not in the model
    mc::PolVar<I> PW( &G.Env, I(0.,1.) );
    check( throws( EXC::VARIABLE, [&]{ M.get_variable( PW ); }, true ), "value of a variable that is not in the model refused (VARIABLE)" );

    // Constraint updated and removed
    M.update_constraint( ctr, 3. );
    check( throws( EXC::SOLUTION, [&]{ M.get_variable( G.PX[1] ); } ), "constraint updated: solution refused until the next solve" );
    M.solve();
    check( M.get_status() == MIP::OPTIMAL && near( M.get_objective(), 6. ), "right-hand side 3: optimum " + str( M.get_objective() ) + " (6)" );
    M.remove_constraint( ctr );
    M.solve();
    check( ctr.null() && M.get_status() == MIP::OPTIMAL && near( M.get_objective(), 16. ), "constraint removed: optimum " + str( M.get_objective() ) + " (16)" );
    M.update_constraint( ctr, 1. );
    M.remove_constraint( ctr );
    auto dum = M.dummy_constraint();
    M.update_constraint( dum, 1. );
    M.remove_constraint( dum );
    check( !throws( EXC::SOLUTION, [&]{ M.get_objective(); } ) && near( M.get_objective(), 16. ),
           "removed and dummy constraints: update and remove without effect" );

    // Constraint and objective with several terms
    double const one[2] = { 1., 1. }, cost[2] = { 3., -1. };
    auto sum = M.add_constraint( 2, G.PX.data(), one, mc::BASE_OPT::LE, 4. );
    M.set_objective( 2, G.PX.data(), cost, MAX );
    M.solve();
    check( !sum.null() && near( M.get_objective(), 12. ) && near( M.get_variable( G.PX[0] ), 4. ),
           "max 3x-y s.t. x+y <= 4, as sums of terms: optimum " + str( M.get_objective() ) + " (12)" );
    M.update_objective( G.PX[1], 5. );
    M.solve();
    check( near( M.get_objective(), 20. ) && near( M.get_variable( G.PX[1] ), 4. ),
           "objective term updated to 3x+5y: optimum " + str( M.get_objective() ) + " (20)" );
    M.set_objective( G.PF[0], MIN );
    M.solve();
    check( near( M.get_objective(), 0. ), "min x+2y: optimum " + str( M.get_objective() ) + " (0)" );

    // Cuts appended to the current model: nothing reset
    M.set_cuts( &G.Env, false );
    M.set_objective( G.PF[0], MAX );
    M.solve();
    check( near( M.get_objective(), 8. ), "set_cuts without reset keeps x+y <= 4: optimum " + str( M.get_objective() ) + " (8)" );

    // A constraint is only accepted by the model it was added to
    MIP M2;
    configure( M2, slv );
    M2.set_cuts( &G.Env );
    check( throws( EXC::HANDLE, [&]{ M2.update_constraint( sum, 1. ); }, true ), "constraint of another object refused (HANDLE)" );
    M.set_cuts( &G.Env );
    check( throws( EXC::HANDLE, [&]{ M.remove_constraint( sum ); } ) && !sum.null(), "constraint of the model before set_cuts refused" );

    // Infeasible model
    M.set_objective( G.PF[0], MAX );
    M.add_constraint( G.PF[1], mc::BASE_OPT::GE, 11. );
    M.solve();
    check( ( M.get_status() == MIP::INFEASIBLE || M.get_status() == MIP::INFORUNBND )
           && throws( EXC::SOLUTION, [&]{ M.get_objective(); }, true ) && throws( EXC::SOLUTION, [&]{ M.get_variable( G.X[0] ); } ),
           "x+y >= 11: status " + str( M.get_status() ) + ", solution refused (SOLUTION)" );
    check( !M.has_solution(), "infeasible model: has_solution false" );

    // Error of the solver, here a variable that is not in the model
    mc::PolVar<I> PZ( &G.Env, I(0.,1.) );
    check( throws( EXC::FAILURE, [&]{ M.set_objective( PZ, MAX, false ); }, true ), "variable not in the model: solver error rethrown (FAILURE)" );
    M.terminate();
  }

  // Empty model: the other calls need the polyhedral image of set_cuts
  {
    IMAGE G; image_lp( G );
    MIP M;
    configure( M, slv );
    M.reset();
    check( M.has_model() && M.solver() == slv && throws( EXC::MODEL, [&]{ M.set_objective( G.PF[0], MAX ); }, true )
           && throws( EXC::MODEL, [&]{ M.add_constraint( G.PF[1], mc::BASE_OPT::LE, 5. ); } ) && throws( EXC::MODEL, [&]{ M.solve(); } ),
           "after reset, before set_cuts: model changes and solve refused (MODEL)" );
    check( throws( EXC::MODEL, [&]{ M.set_cuts( nullptr ); } ) && M.has_model(), "set_cuts refused for a null image" );
    M.set_cuts( &G.Env, false );
    M.set_objective( G.PF[0], MAX );
    M.solve();
    check( M.get_status() == MIP::OPTIMAL && near( M.get_objective(), 16. ), "set_cuts without reset on the empty model: optimum " + str( M.get_objective() ) + " (16)" );
  }

  // Integer program, common and solver-specific options
  {
    IMAGE G; image_ip( G );
    MIP M;
    configure( M, slv );
    auto build = [&]{
      M.set_cuts( &G.Env );
      M.set_objective( G.PF[0], MAX );
      M.add_constraint( G.PF[1], mc::BASE_OPT::LE, 5. );
    };
    build();
    double const x0 = 2., y0 = 0.;
    check( M.set_variable( G.PX[0], &x0, 0, false ) && M.set_variable( G.PX[1], &y0, 0, false ), "start values set" );
    M.solve();
    double const x = M.get_variable( G.PX[0] ), y = M.get_variable( G.PX[1] );
    check( M.get_status() == MIP::OPTIMAL && near( M.get_objective(), 2. ) && near( x, std::round( x ) ) && near( y, std::round( y ) ),
           "IP max x+y s.t. 2x+2y <= 5, x and y integer: optimum " + str( M.get_objective() ) + " (2) at (" + str( x ) + ", " + str( y ) + ")" );

    // The integer variables are relaxed, or not, when they are added to the model
    M.options.CONTRELAX = true;
    build();
    M.solve();
    check( M.get_status() == MIP::OPTIMAL && near( M.get_objective(), 2.5 ), "options.CONTRELAX: optimum " + str( M.get_objective() ) + " (2.5)" );
    M.options.CONTRELAX = false;
    build();

    // The model is written before the solve
    std::string const file = "check_MIPSLV_" + MIP::name( slv ) + ".lp";
    std::remove( file.c_str() );
    M.options.OUTPUTFILE = file;
    M.solve();
    check( std::ifstream( file ).good(), "options.OUTPUTFILE: " + file + " written" );
    std::remove( file.c_str() );
    M.options.OUTPUTFILE.clear();

    // The solver's own options default to the common ones
    {
      MIP::Options const o0;
      auto same = [&]( auto const& o ){
        return o.CONTRELAX == o0.CONTRELAX && o.FEASTOL == o0.FEASTOL && o.INTFEASTOL == o0.INTFEASTOL
            && o.OPTIMTOL == o0.OPTIMTOL && o.MIPRELGAP == o0.MIPRELGAP && o.MIPABSGAP == o0.MIPABSGAP
            && o.TIMELIMIT == o0.TIMELIMIT && o.THREADS == o0.THREADS && o.DISPLEVEL == o0.DISPLEVEL; };
      bool ok = false;
      switch( slv ){
#ifdef CANON__USE_GUROBI
        case MIP::GUROBI: ok = same( o0.GUROBI ); break;
#endif
#ifdef CANON__USE_CPLEX
        case MIP::CPLEX:  ok = same( o0.CPLEX );  break;
#endif
#ifdef CANON__USE_HIGHS
        case MIP::HIGHS:  ok = same( o0.HIGHS );  break;
#endif
        default: break;
      }
      check( ok, "default options of " + MIP::name( slv ) + " equal to the common ones" );
    }

    // Options set after the model reach the solver, the common options over the solver's own
    M.options.FEASTOL   = 3e-7;
    M.options.MIPRELGAP = 2e-3;
    M.options.TIMELIMIT = 50.;
    M.options.THREADS   = 1;
    bool passed = false;
    switch( slv ){
#ifdef CANON__USE_GUROBI
      case MIP::GUROBI: {
        M.options.GUROBI.FEASTOL  = 1e-3;
        M.options.GUROBI.MIPFOCUS = 2;
        M.solve();
        auto const& o = M.gurobi()->options;
        passed = o.FEASTOL == 3e-7 && o.MIPRELGAP == 2e-3 && o.TIMELIMIT == 50. && o.THREADS == 1 && o.DISPLEVEL == 0 && o.MIPFOCUS == 2;
        break; }
#endif
#ifdef CANON__USE_CPLEX
      case MIP::CPLEX: {
        M.options.CPLEX.FEASTOL  = 1e-3;
        M.options.CPLEX.MIPFOCUS = 2;
        M.solve();
        auto const& o = M.cplex()->options;
        passed = o.FEASTOL == 3e-7 && o.MIPRELGAP == 2e-3 && o.TIMELIMIT == 50. && o.THREADS == 1 && o.DISPLEVEL == 0 && o.MIPFOCUS == 2;
        break; }
#endif
#ifdef CANON__USE_HIGHS
      case MIP::HIGHS: {
        M.options.HIGHS.FEASTOL  = 1e-3;
        M.options.HIGHS.PRESOLVE = false;
        M.solve();
        auto const& o = M.highs()->options;
        passed = o.FEASTOL == 3e-7 && o.MIPRELGAP == 2e-3 && o.TIMELIMIT == 50. && o.THREADS == 1 && o.DISPLEVEL == 0 && !o.PRESOLVE;
        break; }
#endif
      default: break;
    }
    check( passed && M.get_status() == MIP::OPTIMAL && near( M.get_objective(), 2. ),
           "options." + MIP::name( slv ) + " passed to the solver, common options over the same fields" );
    bool others = true;
#ifdef CANON__USE_GUROBI
    if( slv != MIP::GUROBI ) others = others && !M.gurobi();
#endif
#ifdef CANON__USE_CPLEX
    if( slv != MIP::CPLEX )  others = others && !M.cplex();
#endif
#ifdef CANON__USE_HIGHS
    if( slv != MIP::HIGHS )  others = others && !M.highs();
#endif
    check( others, "no interface of another solver in use" );
  }

  // Relaxation of problem 71: same result as the solver's own class
  {
    IMAGE G; image_hs071( G, false );
    MIP M;
    configure( M, slv );
    solve_hs071( M, G );
    double direct = 0./0.;
    switch( slv ){
#ifdef CANON__USE_GUROBI
      case MIP::GUROBI: { mc::MIPSLV_GUROBI<I> D; D.options.DISPLEVEL = 0; solve_hs071( D, G ); direct = D.get_objective(); break; }
#endif
#ifdef CANON__USE_CPLEX
      case MIP::CPLEX:  { mc::MIPSLV_CPLEX<I>  D; D.options.DISPLEVEL = 0; solve_hs071( D, G ); direct = D.get_objective(); break; }
#endif
#ifdef CANON__USE_HIGHS
      case MIP::HIGHS:  { mc::MIPSLV_HIGHS<I>  D; D.options.DISPLEVEL = 0; solve_hs071( D, G ); direct = D.get_objective(); break; }
#endif
      default: break;
    }
    check( M.get_status() == MIP::OPTIMAL && near( M.get_objective(), direct, 1e-5 ) && near( M.get_objective(), 12.0161, 1e-4 ),
           "piecewise-linear relaxation of problem 71: " + str( M.get_objective() ) + ", " + str( direct ) + " with mc::MIPSLV_" + MIP::name( slv ) + " (12.0161)" );
    check( M.get_objective_bound() <= M.get_objective() + 1e-6 && M.get_objective_bound() >= M.get_objective() - 2e-4*( 1. + M.get_objective() ),
           "best bound " + str( M.get_objective_bound() ) + " within the relative gap" );
  }

  // Quadratic cuts: solved to global optimality by GUROBI, not supported by CPLEX (quadratic
  // equalities) or HIGHS
  {
    IMAGE G; image_hs071( G, true );
    MIP M;
    configure( M, slv );
    if( slv == MIP::GUROBI ){
      solve_hs071( M, G );
      check( M.get_status() == MIP::OPTIMAL && near( M.get_objective(), 17.0140173, 1e-3 ),
             "problem 71 with quadratic cuts: optimum " + str( M.get_objective() ) + " (17.0140)" );
    }
    else{
      check( throws( EXC::FAILURE, [&]{ solve_hs071( M, G ); }, true ), "quadratic cuts: solver error rethrown (FAILURE)" );
      check( !M.has_model() && throws( EXC::MODEL, [&]{ M.solve(); } ), "no model left, solve refused" );
    }
  }

  // Bilinear equality built in the polyhedral image, as in mc::SQuad: w = b*y with b binary and
  // y in [0,4]; max w - 2b s.t. y <= 3 gives b = 1, y = w = 3
  {
    mc::FFGraph DAG;
    mc::FFVar B( &DAG ), Y( &DAG ), W( &DAG );
    B.set( "b" ); Y.set( "y" ); W.set( "w" );
    mc::PolImg<I> Env;
    mc::PolVar<I> PB( &Env, B, I(0.,1.), false ), PY( &Env, Y, I(0.,4.) ), PW( &Env, W, I(0.,4.) );
    auto it = Env.add_cut( nullptr, mc::PolCut<I>::EQ, 0., PW, -1. );
    (*it)->append( PB, PY, 1. );
    Env.add_cut( nullptr, mc::PolCut<I>::LE, 3., PY, 1. );
    MIP M;
    configure( M, slv );
    if( slv == MIP::GUROBI ){
      M.set_cuts( &Env );
      std::vector<mc::PolVar<I>> V = { PW, PB };
      std::vector<double> C = { 1., -2. };
      M.set_objective( 2, V.data(), C.data(), MAX );
      M.solve();
      check( M.get_status() == MIP::OPTIMAL && M.has_solution() && near( M.get_objective(), 1. )
             && near( M.get_variable( B ), 1. ) && near( M.get_variable( Y ), 3. ) && near( M.get_variable( W ), 3. ),
             "bilinear equality in the image: optimum " + str( M.get_objective() ) + " (1) at b = 1, y = w = 3" );
    }
    else
      check( throws( EXC::FAILURE, [&]{ M.set_cuts( &Env ); }, true ) && !M.has_model(),
             "bilinear equality in the image: refused at set_cuts (FAILURE), no model left" );
  }

  // Nonlinear cut in the image, y = exp(x) kept as a function: min exp(x) - 2x over [0,2] is
  // 2 - 2 log(2) at x = log(2) with GUROBI; not supported by CPLEX or HIGHS. A nonlinear cut holds
  // its variables without coefficients, which the test for cuts that are not finite must not read
  {
    IMAGE G;
    G.Env.options.ALLOW_NLIN.insert( mc::FFOp::EXP );
    G.variables( { I(0.,2.) } );
    G.F = { exp( G.X[0] ) - 2.*G.X[0] };
    G.relax();
    unsigned nlin = 0;
    for( auto const* pcut : G.Env.Cuts() ) if( pcut->type() == mc::PolCut<I>::NLIN ) ++nlin;
    MIP M;
    configure( M, slv );
    if( slv == MIP::GUROBI ){
      M.set_cuts( &G.Env );
      M.set_objective( G.PF[0], MIN );
      M.solve();
      check( nlin == 1 && M.get_status() == MIP::OPTIMAL && near( M.get_objective(), 2.-2.*std::log(2.), 5e-3 ),
             "nonlinear cut in the image: optimum " + str( M.get_objective() ) + " (0.613706)" );
    }
    else
      check( nlin == 1 && throws( EXC::FAILURE, [&]{ M.set_cuts( &G.Env ); }, true ) && !M.has_model(),
             "nonlinear cut in the image: refused at set_cuts (FAILURE), no model left" );
  }

  // Polyhedral image with a variable range that is not a number: refused without an exception --
  // no model, status OTHER, and the calls that build or solve the model do nothing. A cut with a
  // coefficient or a right-hand side that is not finite is left out, and the rest is solved
  {
    double const NaN = std::numeric_limits<double>::quiet_NaN(), Inf = std::numeric_limits<double>::infinity();
    auto const LE = mc::BASE_OPT::LE;
    auto refused_image = [&]( IMAGE& G, std::string const& what ){
      MIP M;
      configure( M, slv );
      bool ok = !throws( EXC::FAILURE, [&]{ M.set_cuts( &G.Env ); } );
      ok = ok && M.refused() && !M.has_model() && M.get_status() == MIP::OTHER;
      mc::MIPSLV<I>::t_MIPCtr ctr;
      try{
        M.set_objective( G.PF[0], MAX );
        ctr = M.add_constraint( G.PF[1], LE, 5. );
        M.update_constraint( ctr, 4. );
        M.solve();
        M.remove_constraint( ctr );
      }
      catch( ... ){ ok = false; }
      ok = ok && ctr.null() && M.refused() && M.get_status() == MIP::OTHER && !M.has_solution()
        && throws( EXC::SOLUTION, [&]{ M.get_objective(); } ) && throws( EXC::SOLUTION, [&]{ M.get_objective_bound(); } );
      check( ok, what + ": image refused, status OTHER, no solve and no solution" );
      // the next image is accepted
      IMAGE H; image_lp( H );
      M.set_cuts( &H.Env );
      M.set_objective( H.PF[0], MAX );
      M.add_constraint( H.PF[1], LE, 5. );
      M.solve();
      check( !M.refused() && M.get_status() == MIP::OPTIMAL && near( M.get_objective(), 10. ),
             what + ": next image accepted, optimum " + str( M.get_objective() ) + " (10)" );
    };
    // the cut left out: the model is that of the image without it, optimum 10 as for the next image
    auto dropped_cut = [&]( IMAGE& G, std::string const& what ){
      MIP M;
      configure( M, slv );
      bool ok = !throws( EXC::FAILURE, [&]{ M.set_cuts( &G.Env ); } ) && !M.refused() && M.has_model() && M.dropped() == 1;
      try{
        M.set_objective( G.PF[0], MAX );
        M.add_constraint( G.PF[1], LE, 5. );
        M.solve();
      }
      catch( ... ){ ok = false; }
      check( ok && M.get_status() == MIP::OPTIMAL && near( M.get_objective(), 10. ),
             what + ": cut left out (" + std::to_string( M.dropped() ) + "), the others solved, optimum "
             + ( ok && M.has_solution()? str( M.get_objective() ): std::string( "-" ) ) + " (10)" );
      IMAGE H; image_lp( H );
      M.set_cuts( &H.Env );
      check( !M.refused() && M.dropped() == 0, what + ": next image, no cut left out" );
    };
    { IMAGE G; image_lp( G ); G.Env.add_cut( nullptr, mc::PolCut<I>::LE, 3., G.PX[0], NaN );
      dropped_cut( G, "cut coefficient that is not a number" ); }
    { IMAGE G; image_lp( G ); G.Env.add_cut( nullptr, mc::PolCut<I>::LE, NaN, G.PX[0], 1. );
      dropped_cut( G, "right-hand side that is not a number" ); }
    { IMAGE G; image_lp( G ); G.Env.add_cut( nullptr, mc::PolCut<I>::LE, 3., G.PX[0], -Inf );
      dropped_cut( G, "cut coefficient that is infinite" ); }
    { IMAGE G; image_lp( G );
      mc::FFVar Z( &G.DAG ); mc::PolVar<I> PZ( &G.Env, Z, I(NaN,NaN) );
      G.Env.add_cut( nullptr, mc::PolCut<I>::LE, 3., PZ, 1. );
      refused_image( G, "variable range that is not a number" ); }

    // on a valid model: a constraint or an objective with such a value refuses the model
    {
      IMAGE G; image_lp( G );
      MIP M;
      configure( M, slv );
      M.set_cuts( &G.Env );
      M.set_objective( G.PF[0], MAX );
      auto ctr = M.add_constraint( G.PF[1], LE, NaN );
      M.solve();
      check( ctr.null() && M.refused() && !M.has_model() && M.get_status() == MIP::OTHER,
             "constraint with a right-hand side that is not a number: model refused, status OTHER" );
      M.set_cuts( &G.Env );
      std::vector<double> C = { 1., NaN };
      M.set_objective( 2, G.PX.data(), C.data(), MAX );
      M.solve();
      check( M.refused() && M.get_status() == MIP::OTHER, "objective coefficient that is not a number: model refused, status OTHER" );
      M.set_cuts( &G.Env );
      M.set_objective( G.PF[0], MAX );
      ctr = M.add_constraint( G.PF[1], LE, 5. );
      M.solve();
      bool const solved = ( M.get_status() == MIP::OPTIMAL && near( M.get_objective(), 10. ) );
      M.update_constraint( ctr, NaN );
      M.solve();
      check( solved && M.refused() && M.get_status() == MIP::OTHER, "right-hand side updated to a value that is not a number: model refused" );
    }
  }

  // Cuts whose coefficients are all small are passed to the solver multiplied by a power of two:
  // a solver discards the coefficients under a threshold (1e-13 in GUROBI, 1e-9 in HIGHS), and
  // the row would lose its terms. With x in [0,2], y in [0,1] and the cut s*y - s*x/2 >= s/4, or
  // = s/4, min y is 1/4 and max x is 3/2 whatever the scale s
  {
    for( auto const type : { mc::PolCut<I>::GE, mc::PolCut<I>::EQ } )
      for( double const s : { 1., 1e-6, 1e-10, 1e-14, 1e-18 } ){
        IMAGE G; G.variables( { I(0.,2.), I(0.,1.) } );
        G.Env.add_cut( nullptr, type, 0.25*s, G.PX[1], s, G.PX[0], -0.5*s );
        bool ok = true;
        std::ostringstream res;
        for( auto const safe : { MIP::NOSAFE, MIP::SAFELP } ){
          MIP M;
          configure( M, slv );
          M.options.SAFEBND = safe;
          M.set_cuts( &G.Env );
          M.set_objective( G.PX[1], MIN );
          M.solve();
          bool const okmin = ( M.get_status() == MIP::OPTIMAL && near( M.get_objective(), 0.25 ) && near( M.get_objective_bound(), 0.25 ) );
          res << ( safe == MIP::NOSAFE? " ": ", with safe bounds " ) << ( M.get_status() == MIP::OPTIMAL? str( M.get_objective_bound() ): str( M.get_status() ) );
          M.set_objective( G.PX[0], MAX );
          M.solve();
          bool const okmax = ( M.get_status() == MIP::OPTIMAL && near( M.get_objective(), 1.5 ) && near( M.get_objective_bound(), 1.5 ) );
          res << " and " << ( M.get_status() == MIP::OPTIMAL? str( M.get_objective_bound() ): str( M.get_status() ) );
          ok = ok && okmin && okmax;
        }
        std::ostringstream scale; scale << s;
        check( ok, std::string( type == mc::PolCut<I>::EQ? "equality": "inequality" ) + " with coefficients of magnitude " + scale.str()
                   + ": min y and max x" + res.str() + " (0.25 and 1.5)" );
      }
  }

  // A cut with a coefficient under the threshold of the solver (1e-9 in HIGHS, 1e-13 in GUROBI)
  // among large ones: the solver would discard the term, and the row would no longer hold where the
  // cut does; the term is moved into the bounds of the row with the range of its variable. With x in
  // [0,2], y in [0,1e4] and the cut
  // x + e*y >= 1, or = 1, min x is 1 - 1e4*e: the bound must not exceed it, and max x is 1 for the
  // equality: the bound must not fall below it
  if( slv == MIP::HIGHS || slv == MIP::GUROBI ){
    for( auto const type : { mc::PolCut<I>::GE, mc::PolCut<I>::EQ } )
      for( double const e : { 1e-10, 2e-12, 5e-14 } ){
        IMAGE G; G.variables( { I(0.,2.), I(0.,1e4) } );
        G.Env.add_cut( nullptr, type, 1., G.PX[0], 1., G.PX[1], e );
        double const xmin = 1. - 1e4*e;
        bool ok = true;
        std::ostringstream res;
        for( auto const safe : { MIP::NOSAFE, MIP::SAFELP } ){
          MIP M;
          configure( M, slv );
          M.options.SAFEBND = safe;
          M.set_cuts( &G.Env );
          M.set_objective( G.PX[0], MIN );
          M.solve();
          bool const okmin = ( M.get_status() == MIP::OPTIMAL && M.get_objective_bound() <= xmin + 1e-12 && M.get_objective_bound() > xmin - 1e-9 );
          res << ( safe == MIP::NOSAFE? " ": ", with safe bounds " ) << ( M.get_status() == MIP::OPTIMAL? str( M.get_objective_bound() ): str( M.get_status() ) );
          bool okmax = true;
          if( type == mc::PolCut<I>::EQ ){
            M.set_objective( G.PX[0], MAX );
            M.solve();
            okmax = ( M.get_status() == MIP::OPTIMAL && M.get_objective_bound() >= 1. - 1e-12 && M.get_objective_bound() < 1. + 1e-9 );
            res << " and " << ( M.get_status() == MIP::OPTIMAL? str( M.get_objective_bound() ): str( M.get_status() ) );
          }
          ok = ok && okmin && okmax;
        }
        std::ostringstream scale; scale << e;
        check( ok, std::string( type == mc::PolCut<I>::EQ? "equality": "inequality" ) + " x + " + scale.str()
                   + "*y with y in [0,1e4]: min x" + ( type == mc::PolCut<I>::EQ? " and max x": "" ) + res.str()
                   + " (min x = 1 - 1e4*" + scale.str() + ( type == mc::PolCut<I>::EQ? ", max x = 1)": ")" ) );
      }
  }
}

////////////////////////////////////////////////////////////////////////
// Models built term by term, with solver slv
////////////////////////////////////////////////////////////////////////

static void test_terms( SLV slv )
{
  std::cout << MIP::name( slv ) << ", model built term by term" << std::endl;
  auto const MAX = mc::BASE_OPT::MAX, MIN = mc::BASE_OPT::MIN;
  auto const LE = mc::BASE_OPT::LE, EQ = mc::BASE_OPT::EQ;

  // Knapsack: max 5a + 4b + 3c - 1 s.t. 2a + 3b + c <= 5, a,b,c binary: optimum 8 at (1,1,0)
  {
    MIP M;
    configure( M, slv );
    M.reset();
    auto a = M.add_variable( 0., 1., MIP::BINARY, "a" ), b = M.add_variable( 0., 1., MIP::BINARY, "b" );
    auto c = M.add_variable( 0., 1., MIP::BINARY, "c" );
    auto z = M.add_variable( 0., 10., MIP::CONTINUOUS, "z" );      // in no constraint or objective
    M.add_constraint( 2.*a + 3.*b + c, LE, 5. );
    M.set_objective( 5.*a + 4.*b + 3.*c - 1., MAX );
    M.set_start( a, 1. );
    check( !M.has_solution() && throws( EXC::SOLUTION, [&]{ M.get_variable( a ); } ), "before a solve: no solution" );
    std::string const file = std::string( "terms_" ) + MIP::name( slv ) + ".lp";
    M.options.OUTPUTFILE = file;
    M.solve();
    M.options.OUTPUTFILE.clear();
    check( M.get_status() == MIP::OPTIMAL && M.has_solution() && near( M.get_objective(), 8. )
           && near( M.get_variable( a ), 1. ) && near( M.get_variable( b ), 1. ) && near( M.get_variable( c ), 0. ),
           "knapsack: optimum " + str( M.get_objective() ) + " (8, with the constant -1) at (1,1,0)" );
    check( near( M.get_value( 5.*a + 4.*b - 1. ), 8. ) && M.get_objective_bound() >= 8. - 1e-6,
           "value of an expression, objective bound with the constant" );
    double const vz = M.get_variable( z );
    check( vz >= -1e-9 && vz <= 10.+1e-9, "variable in no constraint: in the model, within its bounds" );
    std::ifstream f( file );
    std::stringstream buf; buf << f.rdbuf();
    check( buf.str().find( " a " ) != std::string::npos && buf.str().find( " b " ) != std::string::npos
           && buf.str().find( " c" ) != std::string::npos, "variable names in the model file" );
    std::remove( file.c_str() );
    check( throws( EXC::MODEL, [&]{ M.set_objective( mc::PolVar<I>(), MAX ); }, true )
           && throws( EXC::MODEL, [&]{ M.add_constraint( mc::PolVar<I>(), LE, 1. ); } ),
           "calls with variables of type PolVar refused (MODEL)" );
    // fix b at 0: optimum 5+3-1 = 7
    M.set_bounds( b, 0., 0. );
    check( !M.has_solution() && throws( EXC::SOLUTION, [&]{ M.get_variable( a ); } ), "bound changed: solution refused until the next solve" );
    M.solve();
    check( near( M.get_objective(), 7. ) && near( M.get_variable( c ), 1. ), "b fixed at 0: optimum 7 at (1,0,1)" );
    // copies: same options, no model; the original stays solvable
    MIP M2 = M;
    check( M2.num_variables() == 0 && !M2.has_model() && M2.options.SOLVER == slv && M.num_variables() == 4,
           "copy: same options, no model" );
    M2.reset();
    M2.add_variable( 0., 1. );
    M2 = M;
    check( M2.num_variables() == 0 && !M2.has_model(), "copy assignment: no model" );
    M.solve();
    check( near( M.get_objective(), 7. ), "original solved again after its copies" );
    // reset
    M.reset();
    check( M.num_variables() == 0 && throws( EXC::VARIABLE, [&]{ M.set_start( a, 0. ); } ),
           "reset: empty model, old variables refused (VARIABLE)" );
  }

  // Constant constraints, infeasible model, integer variable, objective bound
  {
    MIP M;
    configure( M, slv );
    auto x = M.add_variable( 0., 10., MIP::INTEGER, "x" );   // without reset: the model is started at solve
    M.add_constraint( 2.*x, LE, 7. );
    M.add_constraint( MIP::Expr( 1. ), LE, 2. );               // 1 <= 2: no variable, satisfied
    M.set_objective( x, MAX );
    M.solve();
    check( M.get_status() == MIP::OPTIMAL && near( M.get_variable( x ), 3. ) && near( M.get_objective_bound(), 3. ),
           "integer x, 2x <= 7 and 1 <= 2: x = 3, bound 3" );
    M.add_constraint( MIP::Expr( 3. ), LE, 2. );               // 3 <= 2: infeasible
    M.solve();
    check( ( M.get_status() == MIP::INFEASIBLE || M.get_status() == MIP::INFORUNBND ) && !M.has_solution()
           && throws( EXC::SOLUTION, [&]{ M.get_variable( x ); } ), "constant constraint 3 <= 2: infeasible, no solution" );
  }

  // Bilinear equality w = b*y, as in mc::SQuad: GUROBI only
  {
    MIP M;
    configure( M, slv );
    M.reset();
    auto b = M.add_variable( 0., 1., MIP::BINARY, "b" ), y = M.add_variable( 0., 4., MIP::CONTINUOUS, "y" );
    auto w = M.add_variable( 0., 4., MIP::CONTINUOUS, "w" );
    M.add_constraint( b*y, EQ, w );
    M.add_constraint( y, LE, 3. );
    M.set_objective( w - 2.*b, MAX );
    if( slv == MIP::GUROBI ){
      M.solve();
      check( M.get_status() == MIP::OPTIMAL && near( M.get_objective(), 1. ) && near( M.get_variable( w ), 3. ),
             "bilinear w = b*y: optimum 1 at b = 1, y = w = 3" );
    }
    else{
      check( throws( EXC::FAILURE, [&]{ M.solve(); }, true ) && !M.has_solution() && !M.has_model(),
             "bilinear w = b*y: refused (FAILURE), no model left" );
      check( M.num_variables() == 3, "the model built term by term is kept" );
    }
  }

  // The two forms of model, and the errors
  {
    IMAGE G; image_lp( G );
    MIP M;
    configure( M, slv );
    M.set_cuts( &G.Env );
    check( throws( EXC::MODEL, [&]{ M.add_variable( 0., 1. ); }, true ), "model set with set_cuts: term-by-term call refused (MODEL)" );
    M.reset();
    auto x = M.add_variable( 0., 1. );
    check( throws( EXC::BOUNDS, [&]{ M.add_variable( 2., 1. ); } ), "lower bound above upper bound refused (BOUNDS)" );
    check( throws( EXC::OBJECTIVE, [&]{ M.set_objective( x*x, MIN ); } ), "square term in the objective refused (OBJECTIVE)" );
    M.set_lower( x, 2. );
    check( throws( EXC::BOUNDS, [&]{ M.solve(); } ), "crossed bounds at solve refused (BOUNDS)" );
    bool nullvar = false;
    try{ M.add_constraint( MIP::Var(), LE, 1. ); } catch( std::invalid_argument const& ){ nullvar = true; }
    check( nullvar, "null variable in an expression refused" );
    M.set_cuts( &G.Env );
    M.set_objective( G.PF[0], MAX );
    M.add_constraint( G.PF[1], LE, 5. );
    M.solve();
    check( M.num_variables() == 0 && M.get_status() == MIP::OPTIMAL && near( M.get_objective(), 10. ),
           "set_cuts after a model built term by term: new model, optimum 10" );
  }
}

////////////////////////////////////////////////////////////////////////
// Change of solver
////////////////////////////////////////////////////////////////////////
static void test_change( std::vector<SLV> const& usable )
{
  // Another solver selected over the current model: any solver that is compiled in
  SLV const slv = usable.front();
  int other = -1;
  for( int s = MIP::GUROBI; s <= MIP::HIGHS; s++ )
    if( s != slv && MIP::available( (SLV)s ) ){ other = s; break; }
  if( other >= 0 ){
    std::cout << "Change of solver, " << MIP::name( slv ) << " to " << MIP::name( (SLV)other ) << std::endl;
    IMAGE G; image_lp( G );
    MIP M;
    configure( M, slv );
    M.set_cuts( &G.Env );
    M.set_objective( G.PF[0], mc::BASE_OPT::MAX );
    auto ctr = M.add_constraint( G.PF[1], mc::BASE_OPT::LE, 5. );
    M.solve();
    M.options.SOLVER = (SLV)other;
    check( throws( EXC::SOLVER, [&]{ M.solve(); }, true ) && throws( EXC::SOLVER, [&]{ M.update_constraint( ctr, 3. ); } )
           && throws( EXC::SOLVER, [&]{ M.set_objective( G.PF[0], mc::BASE_OPT::MIN ); } ) && throws( EXC::SOLVER, [&]{ M.set_cuts( &G.Env, false ); } ),
           "solver changed over the current model: solve and model changes refused (SOLVER)" );
    check( M.solver() == slv && M.get_status() == MIP::OPTIMAL && near( M.get_objective(), 10. ), "whose status and solution stay readable" );
    M.options.SOLVER = slv;
    M.update_constraint( ctr, 3. );
    M.solve();
    check( near( M.get_objective(), 6. ), "solver selected back: model updated and solved, optimum " + str( M.get_objective() ) + " (6)" );
  }

  // One model solved by every solver in turn on one object
  std::cout << "Relaxation of problem 71 with every solver on one object" << std::endl;
  IMAGE G; image_hs071( G, false );
  MIP M;
  bool same = true;
  MIP::t_MIPCtr prev;
  for( SLV s : usable ){
    configure( M, s );
    M.set_cuts( &G.Env );
    M.set_objective( G.PF[0], mc::BASE_OPT::MIN );
    auto ctr = M.add_constraint( G.PF[1], mc::BASE_OPT::GE, 25. );
    M.add_constraint( G.PF[2], mc::BASE_OPT::EQ, 40. );
    M.solve();
    std::cout << "  " << std::left << std::setw(8) << MIP::name( s ) << std::setw(10) << str( M.get_status() )
              << std::setprecision(8) << std::setw(14) << M.get_objective() << " at";
    for( auto const& x : G.PX ) std::cout << "  " << std::setprecision(5) << M.get_variable( x );
    std::cout << std::endl;
    same = same && M.solver() == s && M.get_status() == MIP::OPTIMAL && near( M.get_objective(), 12.0161, 1e-4 )
        && ( prev.null() || throws( EXC::HANDLE, [&]{ M.remove_constraint( prev ); } ) );
    prev = ctr;
  }
  check( same, "same optimum with " + std::to_string( usable.size() ) + " solver(s); constraints of the previous model refused" );
}

// Options of mc::MIPSLV over another interval type: mc::MIPSLV<T>::Options is a distinct type for
// each T, and a class holding a solver over mc::Interval (mc::SElimEnv, mc::SQuad, mc::SRed) is
// given the options of mc::MIPSLV<T> by converting construction or assignment
////////////////////////////////////////////////////////////////////////
// Terms that a solver would discard, moved into the bounds of the row (any solver)
////////////////////////////////////////////////////////////////////////

static void test_small_terms()
{
  std::cout << "Terms under the threshold of a solver, moved into the bounds of the row" << std::endl;
  double const INF = 1e20;   // the value from which the solvers take a side of a row as infinite
  std::vector<int> kv; std::vector<double> kc;
  auto R = []( std::vector<std::pair<double,double>> const& r ){ return [r]( unsigned k ){ return r[k]; }; };

  // No coefficient under the threshold: nothing changed
  { int const v[2] = { 0, 1 }; double const c[2] = { 1., 1e-12 }; double lo = 1., up = INF;
    bool const moved = mc::BASE_OPT::move_small_terms( 2, v, c, R( {{0.,2.},{0.,1e8}} ), 1e-13, false, lo, up, INF, kv, kc );
    check( !moved && lo == 1. && up == INF, "no coefficient under 1e-13: row left as it is" ); }

  // 1 <= x + 5e-14 y with y in [0,1e8]: 1 - 5e-6 <= x, rounded outward
  { int const v[2] = { 0, 1 }; double const c[2] = { 1., 5e-14 }; double lo = 1., up = INF;
    bool const moved = mc::BASE_OPT::move_small_terms( 2, v, c, R( {{0.,2.},{0.,1e8}} ), 1e-13, false, lo, up, INF, kv, kc );
    check( moved && kv.size() == 1 && kv[0] == 0 && kc[0] == 1. && lo < 1. - 5e-6 && lo > 1. - 5e-6 - 1e-15 && up == INF,
           "1 <= x + 5e-14 y, y in [0,1e8]: x >= 1 - 5e-6 (" + str( lo ) + ")" ); }

  // x - 5e-14 y = 1 with y in [-1e8,1e8]: 1 - 5e-6 <= x <= 1 + 5e-6
  { int const v[2] = { 0, 1 }; double const c[2] = { 1., -5e-14 }; double lo = 1., up = 1.;
    bool const moved = mc::BASE_OPT::move_small_terms( 2, v, c, R( {{0.,2.},{-1e8,1e8}} ), 1e-13, false, lo, up, INF, kv, kc );
    check( moved && kv.size() == 1 && lo < 1. - 5e-6 && lo > 1. - 5e-6 - 1e-15 && up > 1. + 5e-6 && up < 1. + 5e-6 + 1e-15,
           "x - 5e-14 y = 1, y in [-1e8,1e8]: 1 - 5e-6 <= x <= 1 + 5e-6 (" + str( lo ) + ", " + str( up ) + ")" ); }

  // y unbounded above: the side that the term can lower becomes infinite, the other one stays
  { int const v[2] = { 0, 1 }; double const c[2] = { 1., 5e-14 }; double lo = 1., up = 1.;
    bool const moved = mc::BASE_OPT::move_small_terms( 2, v, c, R( {{0.,2.},{0.,HUGE_VAL}} ), 1e-13, false, lo, up, INF, kv, kc );
    check( moved && lo == -INF && up >= 1. && up < 1. + 1e-15, "x + 5e-14 y = 1, y in [0,inf): x <= 1, no lower side" ); }

  // At the threshold: moved where the solver discards it too (inclusive, as HiGHS), kept otherwise
  { int const v[2] = { 0, 1 }; double const c[2] = { 1., 1e-9 }; double lo = 1., up = INF, lo2 = 1., up2 = INF;
    bool const in  = mc::BASE_OPT::move_small_terms( 2, v, c, R( {{0.,2.},{0.,1e4}} ), 1e-9, true,  lo,  up,  INF, kv, kc );
    bool const out = mc::BASE_OPT::move_small_terms( 2, v, c, R( {{0.,2.},{0.,1e4}} ), 1e-9, false, lo2, up2, INF, kv, kc );
    check( in && !out && lo < 1. - 1e-5 && lo2 == 1., "coefficient 1e-9 at the threshold: moved if inclusive only" ); }

  // Random rows of coefficients from 1e-16 to 1e2 and points of the box that satisfy them: the row
  // without its small terms holds at those points, within rounding of its own evaluation
  { std::mt19937 gen( 7 );
    std::uniform_real_distribution<double> U( 0., 1. );
    unsigned nbad = 0, nmoved = 0;
    for( unsigned t=0; t<2000; t++ ){
      unsigned const n = 2 + gen() % 6;
      std::vector<int> v( n ); std::vector<double> c( n ); std::vector<std::pair<double,double>> r( n ); std::vector<double> x( n );
      for( unsigned k=0; k<n; k++ ){
        v[k] = k;
        c[k] = ( U( gen ) < 0.5? -1.: 1. ) * std::pow( 10., -16. + 18. * U( gen ) );
        double const l = -std::pow( 10., 8. * U( gen ) ), u = std::pow( 10., 8. * U( gen ) );
        r[k] = { l, u };
        x[k] = l + ( u - l ) * U( gen );
      }
      long double act = 0.;
      for( unsigned k=0; k<n; k++ ) act += (long double)c[k] * x[k];
      double lo = (double)act - 1e-6 * U( gen ), up = (double)act + 1e-6 * U( gen );   // a row that x satisfies
      if( !mc::BASE_OPT::move_small_terms( n, v.data(), c.data(), R( r ), 1e-9, true, lo, up, INF, kv, kc ) ) continue;
      ++nmoved;
      long double rest = 0., mag = 0.;
      for( unsigned k=0; k<kv.size(); k++ ){ rest += (long double)kc[k] * x[kv[k]]; mag += std::fabs( kc[k] * x[kv[k]] ); }
      double const tol = 1e-15 * (double)mag;
      if( ( lo > -INF && rest < lo - tol ) || ( up < INF && rest > up + tol ) ) ++nbad;
    }
    check( nmoved > 1000 && !nbad, "random rows with small terms: the rows without them hold at the points of the rows ("
                                   + std::to_string( nbad ) + " of " + std::to_string( nmoved ) + " do not)" ); }
}

static void test_options()
{
  std::cout << "Options over another interval type" << std::endl;
  typedef mc::MIPSLV<mc::Interval> MIP2; // the same class as MIP if the interval type is mc::Interval
  auto const shown = []( auto const& opt ){
    std::ostringstream os; opt.display( os );
#ifdef CANON__USE_GUROBI
    opt.GUROBI.display( os ); os << opt.GUROBI.LOGFILE;
#endif
#ifdef CANON__USE_CPLEX
    opt.CPLEX.display( os ); os << opt.CPLEX.LOGFILE;
#endif
#ifdef CANON__USE_HIGHS
    opt.HIGHS.display( os );
#endif
    return os.str();
  };
  MIP::Options a;
  std::string const def = shown( a );
  a.SOLVER = MIP::HIGHS; a.CONTRELAX = true; a.FEASTOL = 3e-8; a.INTFEASTOL = 2e-6; a.OPTIMTOL = 4e-8;
  a.MIPRELGAP = 0.25; a.MIPABSGAP = 0.125; a.TIMELIMIT = 77.; a.THREADS = 3; a.DISPLEVEL = 2;
  a.SAFEBND = MIP::SAFEALL; a.SAFEBKOFF = 1e-4; a.SAFEPOLISH = false; a.OUTPUTFILE = "x.lp";
#ifdef CANON__USE_GUROBI
  a.GUROBI.HEURISTICS = 0.3; a.GUROBI.LOGFILE = "g.log"; a.GUROBI.PRESOLVE = 2; a.GUROBI.FUNCMAXVAL = 1e3; a.GUROBI.DUALRAY = true;
#endif
#ifdef CANON__USE_CPLEX
  a.CPLEX.MIPFOCUS = 3; a.CPLEX.LOGFILE = "c.log"; a.CPLEX.PRESOLVE = false; a.CPLEX.DUALRAY = true;
#endif
#ifdef CANON__USE_HIGHS
  a.HIGHS.ALGO = 1; a.HIGHS.PRESOLVE = false; a.HIGHS.OUTPUTFILE = "h.lp"; a.HIGHS.DUALRAY = true;
#endif
  MIP2::Options b( a ), b2;
  b2 = a;
  MIP::Options c( b ), c2;
  c2 = b2;
  check( shown( a ) != def && shown( b ) == shown( a ) && shown( b2 ) == shown( a ) && (int)b.SOLVER == (int)a.SOLVER
      && (int)b.SAFEBND == (int)a.SAFEBND && b.OUTPUTFILE == "x.lp" && !b.SAFEPOLISH,
         "options constructed and assigned from those over another interval type, solver options included" );
  check( shown( c ) == shown( a ) && shown( c2 ) == shown( a ), "and back" );
}

int main( int argc, char* argv[] )
{
  // Solvers to test: those on the command line, else every solver compiled in
  std::vector<bool> select( MIP::HIGHS+1, argc < 2 );
  for( int i=1; i<argc; i++ ){
    bool known = false;
    for( int s = MIP::GUROBI; s <= MIP::HIGHS; s++ )
      if( MIP::name( (SLV)s ) == argv[i] ) select[s] = known = true;
    if( !known ){
      std::cerr << "Unknown solver " << argv[i] << "; usage: " << argv[0] << " [GUROBI] [CPLEX] [HIGHS]\n";
      return 1;
    }
  }

  std::cout << "Solvers:";
  for( int s = MIP::GUROBI; s <= MIP::HIGHS; s++ )
    std::cout << "  " << MIP::name( (SLV)s ) << ( !MIP::available( (SLV)s )? " [off]": select[s]? " [on]": " [on, not tested]" );
  std::cout << std::endl;

  bool reasons = true;
  for( int s = MIP::GUROBI; s <= MIP::HIGHS; s++ )
    if( MIP::unavailable_reason( (SLV)s ).empty() != MIP::available( (SLV)s ) ) reasons = false;
  check( reasons, "unavailable_reason empty exactly for the available solvers" );

  SLV const dflt = MIP::Options().SOLVER;
  check( MIP::available( dflt ) || ( !MIP::available( MIP::GUROBI ) && !MIP::available( MIP::CPLEX ) && !MIP::available( MIP::HIGHS ) ),
         "default solver " + MIP::name( dflt ) + ( MIP::available( dflt )? " is compiled in": ": no solver is compiled in" ) );

  // A solver that cannot start a model here (e.g. no licence) is skipped
  std::vector<SLV> usable;
  for( int s = MIP::GUROBI; s <= MIP::HIGHS; s++ ){
    SLV const slv = (SLV)s;
    if( !MIP::available( slv ) || !select[s] ) continue;
    MIP M;
    configure( M, slv );
    try{
      M.reset();
      usable.push_back( slv );
    }
    catch( EXC& e ){
      std::cout << MIP::name( slv ) << ": SKIPPED, cannot start a model\n        " << e.what() << std::endl;
      check( e.ierr() == EXC::FAILURE && !M.has_model(), "reported as a solver error (FAILURE), no model left" );
    }
  }

  for( int s = MIP::GUROBI; s <= MIP::HIGHS; s++ )
    if( !MIP::available( (SLV)s ) ) test_unavailable( (SLV)s, usable );
  for( SLV slv : usable ) test_solver( slv );
  for( SLV slv : usable ) test_terms( slv );
  if( !usable.empty() ) test_change( usable );
  test_options();
  test_small_terms();

  if( usable.empty() ){
    std::cout << ( nfail? "FAILED: " + std::to_string( nfail ): std::string( "SKIPPED: no solver to test" ) ) << std::endl;
    return nfail? nfail: 77;
  }
  std::cout << ( nfail? "FAILED: " + std::to_string( nfail ): std::string( "PASSED" ) ) << std::endl;
  return nfail;
}
