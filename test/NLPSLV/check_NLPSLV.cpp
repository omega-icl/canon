// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

////////////////////////////////////////////////////////////////////////
// check_NLPSLV.cpp
//
// Tests for mc::NLPSLV, the local NLP solver whose backend (SNOPT, IPOPT,
// SLSQP or TORCH) is selected at run time through options.SOLVER:
//
//  - a solver that is not compiled in is refused cleanly (exception
//    UNAVAILABLE at setup, nothing solved), and the object stays usable;
//  - for every compiled-in solver: bound-constrained problems, parameters,
//    lazy objective and model restore, iteration limit, options changed
//    after setup, multistart, deep copy and setup in another DAG;
//  - for the solvers handling general constraints (SNOPT, IPOPT, SLSQP):
//    the documented example with its multipliers, HS071 with every
//    gradient method, a lazy constraint, an infeasible problem;
//  - for TORCH: general constraints and multiplier-based methods refused;
//  - solver-specific options passed through options.SNOPT/IPOPT/SLSQP/TORCH;
//  - a comparison of all the compiled-in solvers on Rosenbrock's function
//    and the six-hump camelback function, switching solver on one object.
//
// Build flags (any subset):
//   -DCANON__USE_SNOPT  -DCANON__USE_IPOPT  -DCANON__USE_SLSQP  (TORCH: always, -I<canon>/extern/torch)
//   -DCANON__USE_SOBOL  multistart tests (Boost.Random)
//
// Usage: check_NLPSLV [MA27|MA57|MA77|MA86|MA97|PARDISO|WSMP|MUMPS|PARDISOMKL|SPRAL]
// The argument sets IPOPT's linear solver (default: the class default, MA57).
// IPOPT is skipped if that linear solver is missing from the Ipopt build.
////////////////////////////////////////////////////////////////////////

#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <memory>
#include <cmath>
#include <cstring>

#include "nlpslv.hpp"
#include "interval.hpp"

typedef mc::Interval I;
typedef mc::NLPSLV NLP;
typedef mc::NLPSLV::Options OPT;
typedef mc::NLPSLV::Exceptions EXC;
typedef mc::NLPSLV::SOLVER_TYPE SLV;

static int nfail = 0;
[[maybe_unused]] static int ipopt_linmeth = -1;   // IPOPT linear solver from the command line (-1: class default)
static bool ipopt_usable = true; // false if IPOPT's linear solver is missing from the Ipopt build

static void check( bool ok, std::string const& what ){
  std::cout << ( ok? "  ok    ": "  FAIL  " ) << what << std::endl;
  nfail += !ok;
}
static bool near( double a, double b, double tol=1e-5 ){
  return std::fabs( a - b ) <= tol * ( 1. + std::fabs( b ) );
}
static std::string status( NLP const& P ){
  return "status " + std::to_string( P.solution().stat );
}

// Whether calling f throws NLPSLV::Exceptions of type t
template <typename F>
static bool throws( EXC::TYPE t, F&& f, bool disp=false ){
  try{ f(); }
  catch( EXC& e ){
    if( disp ) std::cout << "        " << e.what() << std::endl;
    return e.ierr() == t;
  }
  return false;
}

// Common options for the tests, and the solver slv
static void configure( NLP& P, SLV slv ){
  P.options.reset();
  P.options.SOLVER    = slv;
  P.options.DISPLEVEL = 0;
  P.options.FEASTOL   = 1e-8;
  // TORCH tests the norm of the projected gradient, which L-BFGS cannot always reduce
  // below ~1e-8 in double precision (it then runs to MAXITER): 1e-6 as its class default
  P.options.OPTIMTOL  = ( slv == NLP::TORCH? 1e-6: 1e-8 );
  P.options.MAXITER   = 500;
#ifdef CANON__USE_IPOPT
  if( ipopt_linmeth >= 0 ) P.options.IPOPT.LINMETH = (mc::NLPSLV_IPOPT::Options::LINEAR_SOLVER)ipopt_linmeth;
#endif
}

static mc::FFVar rosenbrock( std::vector<mc::FFVar> const& X ){
  return 100.*sqr(X[1]-sqr(X[0])) + sqr(1.-X[0]);
}
static mc::FFVar camelback( std::vector<mc::FFVar> const& X ){
  return (4.-2.1*sqr(X[0])+pow(X[0],4)/3.)*sqr(X[0]) + X[0]*X[1] + (-4.+4.*sqr(X[1]))*sqr(X[1]);
}
static bool camelback_optimum( std::vector<double> const& x, double tol=1e-3 ){
  return x.size() == 2 && ( ( std::fabs( x[0]-0.089842 ) < tol && std::fabs( x[1]+0.712656 ) < tol )
                         || ( std::fabs( x[0]+0.089842 ) < tol && std::fabs( x[1]-0.712656 ) < tol ) );
}

////////////////////////////////////////////////////////////////////////
// A solver that is not compiled in
////////////////////////////////////////////////////////////////////////
static void test_unavailable( SLV slv )
{
  std::cout << NLP::name( slv ) << ": not available in this build\n";
  mc::FFGraph DAG;
  std::vector<mc::FFVar> X = DAG.add_vars( 2 );
  NLP P;
  P.set_dag( &DAG );
  P.add_var( X[0], -2., 2. );
  P.add_var( X[1], -2., 2. );
  P.set_obj( mc::BASE_OPT::MIN, rosenbrock( X ) );
  configure( P, slv );
  double x0[2] = { -1.2, 1. };
  check( throws( EXC::UNAVAILABLE, [&](){ P.setup(); }, true ), "setup refused (UNAVAILABLE)" );
  check( throws( EXC::SETUP, [&](){ P.solve( x0 ); } ), "solve refused (SETUP)" );
  check( P.solution().x.empty() && P.get_status() == NLP::ABORTED, "no solution, status ABORTED" );

  // The object remains usable with a solver that is available
  for( int s = NLP::SNOPT; s <= NLP::TORCH; s++ ){
    if( !NLP::available( (SLV)s ) || ( s == NLP::IPOPT && !ipopt_usable ) ) continue;
    configure( P, (SLV)s );
    P.setup();
    P.solve( x0 );
    check( P.get_status() == NLP::SUCCESSFUL && near( P.solution().x[0], 1., 1e-4 ),
           "then solved with " + NLP::name( (SLV)s ) );
    break;
  }
}

////////////////////////////////////////////////////////////////////////
// Tests common to all the solvers: bound-constrained problems
////////////////////////////////////////////////////////////////////////
static void test_common( SLV slv )
{
  std::string const sname = NLP::name( slv );

  // Before setup: nothing to solve
  {
    std::cout << sname << ": before setup\n";
    NLP P;
    configure( P, slv );
    check( throws( EXC::SETUP, [&](){ P.solve(); } ) && P.solution().x.empty() && P.get_status() == NLP::ABORTED,
           "solve refused (SETUP), no solution, status ABORTED" );
  }

  // Rosenbrock on [-2,2]^2 from (-1.2,1): optimum (1,1); iteration limit; options changed after setup
  {
    std::cout << sname << ": Rosenbrock\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    NLP P;
    P.set_dag( &DAG );
    P.add_var( X[0], -2., 2. );
    P.add_var( X[1], -2., 2. );
    P.set_obj( mc::BASE_OPT::MIN, rosenbrock( X ) );
    configure( P, slv );
    P.setup();
    double x0[2] = { -1.2, 1. };
    P.solve( x0 );
    auto const& sol = P.solution();
    check( P.solver() == slv && P.get_status() == NLP::SUCCESSFUL && near( sol.x[0], 1., 1e-4 )
           && near( sol.x[1], 1., 1e-4 ) && near( sol.f[0], 0., 1e-6 ) && P.is_feasible( 1e-9 ),
           "optimum (1, 1): (" + std::to_string( sol.x[0] ) + ", " + std::to_string( sol.x[1] ) + "), " + status( P ) );

    // the common options are passed at each solve
    P.options.MAXITER = 2;
    P.solve( x0 );
    check( P.get_status() == NLP::INTERRUPTED, "MAXITER = 2 reported as INTERRUPTED: " + status( P ) );
    P.options.MAXITER = 500;

    // another solver or derivative method needs a new setup
    for( int s = NLP::SNOPT; s <= NLP::TORCH; s++ ){
      if( s == slv ) continue;
      P.options.SOLVER = (SLV)s;
      check( throws( EXC::SETUP, [&](){ P.solve( x0 ); } ), "solver changed to " + NLP::name( (SLV)s )
             + " without setup: solve refused (SETUP)" );
      break;
    }
    P.options.SOLVER   = slv;
    P.options.GRADMETH = OPT::BAD;
    check( throws( EXC::SETUP, [&](){ P.solve( x0 ); } ), "GRADMETH changed without setup: solve refused (SETUP)" );
    P.setup();
    P.solve( x0 );
    check( P.get_status() == NLP::SUCCESSFUL && near( P.solution().x[0], 1., 1e-4 ), "after a new setup with GRADMETH = BAD: optimum (1, 1)" );
  }

  // Maximisation with a parameter: max -(x0-p)^2 - (x1-2p)^2 on [-2,2]^2, optimum (p, 2p) clipped
  {
    std::cout << sname << ": maximisation with a parameter\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    mc::FFVar p( &DAG );
    NLP P;
    P.set_dag( &DAG );
    P.add_par( p );
    P.add_var( X[0], -2., 2. );
    P.add_var( X[1], -2., 2. );
    P.set_obj( mc::BASE_OPT::MAX, -sqr(X[0]-p) - sqr(X[1]-2.*p) );
    configure( P, slv );
    P.setup();
    for( double pv : { 0.5, 1.5 } ){
      double x0[2] = { 0., 0. };
      P.solve( x0, (double*)nullptr, (double*)nullptr, &pv );
      double const xs = std::min( pv, 2. ), ys = std::min( 2.*pv, 2. );
      auto const& sol = P.solution();
      check( P.get_status() == NLP::SUCCESSFUL && near( sol.x[0], xs, 1e-5 ) && near( sol.x[1], ys, 1e-5 )
             && near( sol.f[0], -(xs-pv)*(xs-pv)-(ys-2.*pv)*(ys-2.*pv), 1e-6 ),
             "p = " + std::to_string( pv ) + ": (" + std::to_string( sol.x[0] ) + ", " + std::to_string( sol.x[1] ) + "), " + status( P ) );
    }
    double x0[2] = { 0., 0. };
    check( throws( EXC::PARAM, [&](){ P.solve( x0 ); } ), "missing parameter values refused (PARAM)" );
    // tighter bounds passed to solve, as intervals
    double pv = 1.5;
    I Xbnd[2] = { I(-1.,1.), I(-1.,1.) };
    P.solve( x0, Xbnd, &pv );
    check( P.get_status() == NLP::SUCCESSFUL && near( P.solution().x[0], 1., 1e-5 ) && near( P.solution().x[1], 1., 1e-5 ),
           "bounds [-1,1]^2 passed to solve: (1, 1)" );
  }

  // Lazy objective and model restore
  {
    std::cout << sname << ": lazy objective\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    NLP P;
    P.set_dag( &DAG );
    P.add_var( X[0], -2., 2. );
    P.add_var( X[1], -2., 2. );
    P.set_obj( mc::BASE_OPT::MIN, sqr(X[0]-1.)+sqr(X[1]-1.) );
    configure( P, slv );
    P.setup();
    double x0[2] = { 0., 0. };
    P.solve( x0 );
    check( near( P.solution().x[0], 1. ) && near( P.solution().x[1], 1. ), "optimum (1, 1)" );
    P.set_obj_lazy( mc::BASE_OPT::MAX, X[0]-X[1] );
    P.solve( x0 );
    check( near( P.solution().x[0], 2. ) && near( P.solution().x[1], -2. ) && near( P.solution().f[0], 4. ),
           "max x-y: (2, -2), value 4" );
    P.restore_model();
    P.solve( x0 );
    check( near( P.solution().x[0], 1. ) && near( P.solution().x[1], 1. ), "restored model: (1, 1)" );
  }

  // Deep copy into another DAG outliving the source, and setup in another DAG
  {
    std::cout << sname << ": deep copy, setup in another DAG\n";
    NLP copy;
    mc::FFGraph DAG2, DAG3;
    double x0[2] = { 0.1, -0.5 };
    {
      auto DAG = std::make_unique<mc::FFGraph>();
      std::vector<mc::FFVar> X = DAG->add_vars( 2 );
      auto P = std::make_unique<NLP>();
      P->set_dag( DAG.get() );
      P->add_var( X[0], -3., 3. );
      P->add_var( X[1], -2., 2. );
      P->set_obj( mc::BASE_OPT::MIN, camelback( X ) );
      configure( *P, slv );
      P->setup();
      check( copy.deep_copy_from( *P, DAG2 ) && copy.solver() == slv, "deep copy" );

      NLP Q;
      Q.set( *P );
      configure( Q, slv );
      Q.setup( &DAG3 );
      Q.solve( x0 );
      check( Q.get_status() == NLP::SUCCESSFUL && near( Q.solution().f[0], -1.0316284535, 1e-6 ),
             "setup in another DAG: local minimum -1.0316" );
    }
    copy.solve( x0 );
    check( copy.get_status() == NLP::SUCCESSFUL && near( copy.solution().f[0], -1.0316284535, 1e-6 )
           && camelback_optimum( copy.solution().x ), "copy, source destroyed: local minimum -1.0316" );
  }

#ifdef CANON__USE_SOBOL
  // Multistart on a problem with several local minima
  {
    std::cout << sname << ": multistart\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    NLP P;
    P.set_dag( &DAG );
    P.add_var( X[0], -3., 3. );
    P.add_var( X[1], -2., 2. );
    P.set_obj( mc::BASE_OPT::MIN, camelback( X ) );
    configure( P, slv );
    P.options.MAXTHREAD = 4;
    P.setup();
    P.solve( 32 );
    check( near( P.solution().f[0], -1.0316284535, 1e-6 ) && camelback_optimum( P.solution().x ),
           "32 samples, model bounds: global minimum -1.0316: " + std::to_string( P.solution().f[0] ) );
    I Xbnd[2] = { I(-3.,3.), I(-2.,2.) };
    P.solve( 16, Xbnd );
    check( near( P.solution().f[0], -1.0316284535, 1e-6 ), "16 samples, interval bounds: global minimum -1.0316" );
  }
#else
  // Multistart is refused without CANON__USE_SOBOL
  {
    std::cout << sname << ": multistart\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    NLP P;
    P.set_dag( &DAG );
    P.add_var( X[0], -3., 3. );
    P.add_var( X[1], -2., 2. );
    P.set_obj( mc::BASE_OPT::MIN, camelback( X ) );
    configure( P, slv );
    P.setup();
    check( throws( EXC::UNSUPPORTED, [&](){ P.solve( 32 ); }, true ), "multistart refused without CANON__USE_SOBOL (UNSUPPORTED)" );
  }
#endif
}

////////////////////////////////////////////////////////////////////////
// Tests for the solvers handling general constraints (SNOPT, IPOPT, SLSQP)
////////////////////////////////////////////////////////////////////////
static void test_constrained( SLV slv )
{
  std::string const sname = NLP::name( slv );

  // Documented example: max p1+p2 s.t. p1*p2 <= 4, 0<=p1<=6, 0<=p2<=4
  {
    std::cout << sname << ": documented example\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    NLP P;
    P.set_dag( &DAG );
    P.add_var( X[0], 0., 6. );
    P.add_var( X[1], 0., 4. );
    P.set_obj( mc::BASE_OPT::MAX, X[0]+X[1] );
    P.add_ctr( mc::BASE_OPT::LE, X[0]*X[1]-4. );
    configure( P, slv );
    P.setup();
    double x0[2] = { 5., 1. };
    P.solve( x0 );
    std::cout << P.solution();
    auto const& sol = P.solution();
    check( P.get_status() == NLP::SUCCESSFUL && near( sol.x[0], 6. ) && near( sol.x[1], 2./3. ), "optimum (6, 2/3), " + status( P ) );
    check( near( sol.uf[1], 1./6., 1e-4 ) && near( sol.ux[0], 8./9., 1e-4 ) && near( sol.ux[1], 0., 1e-4 ),
           "multipliers ux0 = 8/9, uf1 = 1/6" );
    check( P.is_feasible( 1e-7 ) && P.is_stationary( 1e-6 ), "feasible and stationary" );
    check( near( P.cost_value( sol.x.data() ), 20./3. ) && std::fabs( P.cost_correction() ) < 1e-6,
           "cost value 20/3, no cost correction" );
  }

  // Initial point of the model: the documented example has a second local maximum, (1, 4)
  {
    std::cout << sname << ": initial point of the model\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    NLP P;
    P.set_dag( &DAG );
    P.add_var( X[0], 0., 6. );
    P.add_var( X[1], 0., 4. );
    P.set_obj( mc::BASE_OPT::MAX, X[0]+X[1] );
    P.add_ctr( mc::BASE_OPT::LE, X[0]*X[1]-4. );
    configure( P, slv );
    P.setup();
    auto const at = [&]( double x1, double x2 ){
      return P.get_status() == NLP::SUCCESSFUL && near( P.solution().x[0], x1 ) && near( P.solution().x[1], x2 );
    };
    bool const none = P.varini().empty();
    P.set_varini( { 5., 1. } );
    P.solve();
    bool const first = at( 6., 2./3. );
    P.set_varini( { 1., 3.5 } );
    P.solve();
    check( none && first && at( 1., 4. ) && P.varini() == std::vector<double>( { 1., 3.5 } ),
           "set_varini: (6, 2/3) from (5, 1), then (1, 4) from (1, 3.5), without a new setup" );
    double x0[2] = { 5., 1. };
    P.solve( x0 );
    check( at( 6., 2./3. ), "the initial point given to solve comes first" );
    P.solve( nullptr, nullptr, nullptr, nullptr, true );
    check( at( 6., 2./3. ), "warm start: from the previous solution rather than the initial point of the model" );
    P.solve();
    check( at( 1., 4. ), "no warm start: from the initial point of the model" );

    mc::FFGraph DAG2;
    NLP P2;
    P2.deep_copy_from( P, DAG2 );
    P2.solve();
    check( P2.varini() == P.varini() && P2.get_status() == NLP::SUCCESSFUL && near( P2.solution().x[0], 1. ) && near( P2.solution().x[1], 4. ),
           "copy of the solver: same initial point" );

    P.set_varini( { 1. } );
    check( throws( EXC::SETUP, [&](){ P.solve(); }, true ), "initial point of the wrong size refused" );
    P.set_varini( {} );
    P.solve();
    check( P.varini().empty() && P.get_status() == NLP::SUCCESSFUL, "initial point removed: that of the solver" );
  }

  // HS071 with every gradient method
  char const* gname[] = { "FSYM", "BSYM", "FAD", "BAD", "FD" };
  for( int gm = OPT::FSYM; gm <= OPT::FD; gm++ ){
    std::cout << sname << ": HS071 with GRADMETH = " << gname[gm] << "\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 4 );
    NLP P;
    P.set_dag( &DAG );
    for( auto const& x : X ) P.add_var( x, 1., 5. );
    P.set_obj( mc::BASE_OPT::MIN, X[0]*X[3]*(X[0]+X[1]+X[2])+X[2] );
    P.add_ctr( mc::BASE_OPT::GE, X[0]*X[1]*X[2]*X[3]-25. );
    P.add_ctr( mc::BASE_OPT::EQ, sqr(X[0])+sqr(X[1])+sqr(X[2])+sqr(X[3])-40. );
    configure( P, slv );
    P.options.GRADMETH = (OPT::GRADIENT_STRATEGY)gm;
    P.setup();
    double x0[4] = { 1., 5., 5., 1. };
    P.solve( x0 );
    check( P.get_status() == NLP::SUCCESSFUL && near( P.solution().f[0], 17.0140173, 1e-6 )
           && P.is_feasible( 1e-6 ) && P.is_stationary( gm == OPT::FD? 1e-4: 1e-5 ),
           "objective 17.0140173, feasible and stationary: " + std::to_string( P.solution().f[0] ) + ", " + status( P ) );
  }

  // Lazy constraint and objective; an infeasible problem
  {
    std::cout << sname << ": lazy constraint, infeasible problem\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    NLP P;
    P.set_dag( &DAG );
    P.add_var( X[0], -2., 2. );
    P.add_var( X[1], -2., 2. );
    P.set_obj( mc::BASE_OPT::MIN, sqr(X[0]-1.)+sqr(X[1]-1.) );
    configure( P, slv );
    P.setup();
    double x0[2] = { 0., 0. };
    P.add_ctr_lazy( mc::BASE_OPT::LE, X[0]+X[1]-1. );
    P.solve( x0 );
    check( near( P.solution().x[0], .5 ) && near( P.solution().x[1], .5 ) && P.is_stationary( 1e-6 ),
           "with the lazy x+y<=1: (0.5, 0.5), stationary" );
    P.restore_model();
    P.solve( x0 );
    check( near( P.solution().x[0], 1. ) && near( P.solution().x[1], 1. ), "restored model: (1, 1)" );

    NLP Q;
    Q.set_dag( &DAG );
    Q.add_var( X[0], -2., 2. );
    Q.add_var( X[1], -2., 2. );
    Q.set_obj( mc::BASE_OPT::MIN, X[0]+X[1] );
    Q.add_ctr( mc::BASE_OPT::GE, X[0]+X[1]-1. );
    Q.add_ctr( mc::BASE_OPT::LE, X[0]+X[1]+1. );
    configure( Q, slv );
    Q.setup();
    Q.solve( x0 );
    check( Q.get_status() != NLP::SUCCESSFUL && !Q.is_feasible( 1e-6 ), "infeasible problem not reported as solved: " + status( Q ) );
  }
}

////////////////////////////////////////////////////////////////////////
// Solver-specific behaviour and options
////////////////////////////////////////////////////////////////////////
static void test_specific( SLV slv )
{
  std::string const sname = NLP::name( slv );
  mc::FFGraph DAG;
  std::vector<mc::FFVar> X = DAG.add_vars( 2 );
  [[maybe_unused]] double x0[2] = { 1., 1. };

#if defined(CANON__USE_SNOPT) || defined(CANON__USE_SLSQP)
  // SNOPT, SLSQP: option FEASPB, a feasible point only
  if( slv == NLP::SNOPT || slv == NLP::SLSQP ){
    std::cout << sname << ": option " << sname << ".FEASPB\n";
    NLP P;
    P.set_dag( &DAG );
    P.add_var( X[0], -2., 2. );
    P.add_var( X[1], -2., 2. );
    P.set_obj( mc::BASE_OPT::MIN, sqr(X[0])*X[1] );
    P.add_ctr( mc::BASE_OPT::EQ, sqr(X[0])+sqr(X[1])-1. );
    P.add_ctr( mc::BASE_OPT::EQ, X[0]-X[1]-0.5 );
    configure( P, slv );
#ifdef CANON__USE_SNOPT
    P.options.SNOPT.FEASPB = true;
#endif
#ifdef CANON__USE_SLSQP
    P.options.SLSQP.FEASPB = true;
#endif
    P.setup();
    P.solve( x0 );
    // the two feasible points are ((1+-sqrt7)/4, (-1+-sqrt7)/4); the minimiser of x^2*y is the second
    check( P.get_status() == NLP::SUCCESSFUL && P.is_feasible( 1e-6 ) && near( P.solution().x[0], (1.+std::sqrt(7.))/4. ),
           "feasible point nearest to the start, not the minimiser: (" + std::to_string( P.solution().x[0] ) + ", "
           + std::to_string( P.solution().x[1] ) + "), " + status( P ) );
  }
#endif

#ifdef CANON__USE_IPOPT
  // IPOPT: options HESSMETH and GRADCHECK, exact Hessian with Ipopt's derivative test
  if( slv == NLP::IPOPT ){
    std::cout << sname << ": option IPOPT.HESSMETH\n";
    NLP P;
    P.set_dag( &DAG );
    P.add_var( X[0], -2., 2. );
    P.add_var( X[1], -2., 2. );
    P.set_obj( mc::BASE_OPT::MIN, rosenbrock( X ) );
    P.add_ctr( mc::BASE_OPT::LE, sqr(X[0])+sqr(X[1])-1. );
    for( int hm = mc::NLPSLV_IPOPT::Options::EXACT; hm <= mc::NLPSLV_IPOPT::Options::LBFGS; hm++ ){
      configure( P, slv );
      P.options.IPOPT.HESSMETH = (mc::NLPSLV_IPOPT::Options::HESSIAN_STRATEGY)hm;
      P.options.MAXITER = ( hm == mc::NLPSLV_IPOPT::Options::EXACT? 15: 500 ); // Newton iterations
      P.setup();
      double xs[2] = { 0., 0. };
      P.solve( xs );
      // optimum on the unit circle: 0.7864151, 0.6176983
      check( P.get_status() == NLP::SUCCESSFUL && near( P.solution().x[0], 0.7864151, 1e-5 ) && near( P.solution().x[1], 0.6176983, 1e-5 )
             && P.is_stationary( 1e-6 ), std::string( hm == mc::NLPSLV_IPOPT::Options::EXACT? "EXACT, 15 iterations": "LBFGS" )
             + ": optimum (0.78642, 0.61770), " + status( P ) );
    }

    // A run stopped at its time limit before Ipopt has evaluated the model: the values left with the point are
    // those of the model there, not the zeros that Ipopt passes (the point is feasible: zero is below the optimum).
    // Where the clock is too coarse for the limit to stop the run, the solve completes and the check holds too
    std::cout << sname << ": time limit reached at the starting point\n";
    configure( P, slv );
    P.options.TIMELIMIT = 1e-9;
    P.setup();
    double xf[2] = { 0.5, 0.5 };
    P.solve( xf );
    auto const& sol = P.solution();
    double fx[2] = { 0., 0. };
    if( !sol.x.empty() ){
      mc::FFVar F[2] = { rosenbrock( X ), sqr(X[0])+sqr(X[1])-1. };
      DAG.eval( 2, F, fx, 2, X.data(), sol.x.data() );
    }
    check( sol.x.empty() || ( sol.f.size() == 2 && near( sol.f[0], fx[0], 1e-9 ) && near( sol.f[1], fx[1], 1e-9 ) ),
           "values of the point left: " + ( sol.x.empty() || sol.f.size() < 2? std::string( "no point" ):
           "f " + std::to_string( sol.f[0] ) + " for " + std::to_string( fx[0] ) + ", g " + std::to_string( sol.f[1] )
           + " for " + std::to_string( fx[1] ) ) + ", " + status( P ) );
  }
#endif

  // TORCH: general constraints and multiplier-based methods refused; option TORCH.SOLVER
  if( slv == NLP::TORCH ){
    std::cout << sname << ": constraints refused, option TORCH.SOLVER\n";
    NLP P;
    P.set_dag( &DAG );
    P.add_var( X[0], -2., 2. );
    P.add_var( X[1], -2., 2. );
    P.set_obj( mc::BASE_OPT::MIN, sqr(X[0]-3.) + 2.*sqr(X[1]+1.) + X[0]*X[1]/2. );
    P.add_ctr( mc::BASE_OPT::LE, X[0]+X[1]-1. );
    configure( P, slv );
    check( throws( EXC::UNSUPPORTED, [&](){ P.setup(); }, true ), "general constraint: setup refused (UNSUPPORTED)" );
    check( throws( EXC::SETUP, [&](){ P.solve( x0 ); } ), "and solve refused (SETUP)" );
    P.reset_ctr();
    P.setup();
    P.solve( x0 );
    check( P.get_status() == NLP::SUCCESSFUL && near( P.solution().x[0], 2. ) && near( P.solution().x[1], -1.25 ),
           "without the constraint, L-BFGS: optimum (2, -1.25) with x0 on its bound" );
    check( throws( EXC::UNSUPPORTED, [&](){ P.is_stationary( 1e-6 ); } ) && throws( EXC::UNSUPPORTED, [&](){ P.cost_correction(); } ),
           "is_stationary and cost_correction refused (UNSUPPORTED)" );
    P.options.TORCH.SOLVER = mc::NLPSLV_TORCH::Options::ADAM;
    P.options.TORCH.LR     = 0.05;
    P.options.MAXITER      = 5000;
    P.options.OPTIMTOL     = 1e-3;
    P.solve( x0 );
    check( P.get_status() == NLP::SUCCESSFUL && near( P.solution().x[0], 2., 1e-3 ) && near( P.solution().x[1], -1.25, 1e-3 ),
           "Adam: optimum (2, -1.25) to 1e-3: (" + std::to_string( P.solution().x[0] ) + ", " + std::to_string( P.solution().x[1] ) + ")" );
  }
}

////////////////////////////////////////////////////////////////////////
// All the compiled-in solvers on one model, switching solver at run time
////////////////////////////////////////////////////////////////////////
static void test_comparison( std::string const& name, bool const camel, std::vector<SLV> const& solvers )
{
  std::cout << "\n" << name << ": every solver and gradient method on one mc::NLPSLV object\n";
  mc::FFGraph DAG;
  std::vector<mc::FFVar> X = DAG.add_vars( 2 );
  NLP P;
  P.set_dag( &DAG );
  P.add_var( X[0], camel? -3.: -2., camel? 3.: 2. );
  P.add_var( X[1], -2., 2. );
  P.set_obj( mc::BASE_OPT::MIN, camel? camelback( X ): rosenbrock( X ) );
  double const x0[2] = { camel? 0.5: -1., camel? 0.5: 0. };

  struct { OPT::GRADIENT_STRATEGY gm; char const* name; } const grad[] =
    { { OPT::FSYM, "FSYM" }, { OPT::BSYM, "BSYM" }, { OPT::FAD, "FAD" }, { OPT::BAD, "BAD" }, { OPT::FD, "FD" } };

  std::cout << std::left << std::setw(8) << "Solver" << std::setw(9) << "GradMeth" << std::setw(15) << "f*"
            << std::setw(12) << "x1*" << std::setw(12) << "x2*" << std::setw(13) << "Status" << "CPU (s)\n"
            << std::string( 76, '-' ) << "\n";
  char const* stname[] = { "SUCCESSFUL", "INFEASIBLE", "UNBOUNDED", "INTERRUPTED", "FAILURE", "ABORTED" };
  int nbad = 0;
  for( SLV slv : solvers ){
    for( auto const& g : grad ){
      configure( P, slv );
      P.options.GRADMETH = g.gm;
      // SNOPT computes its own finite differences ("Derivative option" 0), whose error is of the order of the
      // square root of the function precision: an optimality tolerance of 1e-8 is more than they can certify, and
      // SNOPT stops with a FAILURE status (current point cannot be improved) at the optimum to 1e-5.  1e-6 is
      // SNOPT's own default
      if( slv == NLP::SNOPT && g.gm == OPT::FD ) P.options.OPTIMTOL = 1e-6;
      P.setup();
      double const t0 = mc::wallclock();
      P.solve( x0 );
      double const cpu = mc::wallclock() - t0;
      auto const& sol = P.solution();
      bool const ok = P.get_status() == NLP::SUCCESSFUL
        && ( camel? near( sol.f[0], -1.0316284535, 1e-5 ) && camelback_optimum( sol.x )
                  : std::fabs( sol.f[0] ) < 1e-6 && near( sol.x[0], 1., 1e-3 ) && near( sol.x[1], 1., 1e-3 ) );
      nbad += !ok;
      std::cout << std::left << std::setw(8) << NLP::name( slv ) << std::setw(9) << g.name
                << std::setw(15) << std::scientific << std::setprecision(5) << sol.f[0]
                << std::setw(12) << std::fixed << std::setprecision(6) << sol.x[0]
                << std::setw(12) << sol.x[1] << std::setw(13) << stname[P.get_status()]
                << std::setprecision(4) << cpu << ( ok? "": "   <-- FAIL" ) << "\n";
    }
  }
  std::cout << std::defaultfloat << std::setprecision(6);
  check( !nbad, name + ": " + std::to_string( solvers.size()*5 - nbad ) + " of " + std::to_string( solvers.size()*5 )
         + " solver/gradient combinations at the optimum" );
}

////////////////////////////////////////////////////////////////////////

int main( int argc, char** argv )
{
#ifdef CANON__USE_IPOPT
  char const* lname[] = { "MA27", "MA57", "MA77", "MA86", "MA97", "PARDISO", "WSMP", "MUMPS", "PARDISOMKL", "SPRAL", "AUTO" };
  if( argc > 1 ){
    for( int l = 0; l < 10; l++ )
      if( !std::strcmp( argv[1], lname[l] ) ) ipopt_linmeth = l;
    if( ipopt_linmeth < 0 ){ std::cerr << "Unknown IPOPT linear solver " << argv[1] << "\n"; return 2; }
  }
#else
  if( argc > 1 ) std::cout << "IPOPT is not compiled in: argument " << argv[1] << " ignored\n";
#endif

  std::cout << "Solvers:";
  for( int s = NLP::SNOPT; s <= NLP::TORCH; s++ )
    std::cout << "  " << NLP::name( (SLV)s ) << ( NLP::available( (SLV)s )? " [on]": " [off]" );
  std::cout << "   Multistart"
#ifdef CANON__USE_SOBOL
            << " [on]\n";
#else
            << " [off]\n";
#endif

#ifdef CANON__USE_IPOPT
  // IPOPT's linear solver may be missing from the Ipopt build: every solve then fails
  // with Ipopt's Invalid_Option and an empty solution
  {
    mc::FFGraph DAG;
    mc::FFVar X( &DAG );
    NLP P;
    P.set_dag( &DAG );
    P.add_var( X, -1., 1. );
    P.set_obj( mc::BASE_OPT::MIN, sqr(X-0.5) );
    configure( P, NLP::IPOPT );
    P.setup();
    double x0 = 0.;
    P.solve( &x0 );
    ipopt_usable = !P.solution().x.empty();
    if( !ipopt_usable )
      std::cout << "IPOPT: SKIPPED, linear solver " << lname[P.options.IPOPT.LINMETH]
                << " not available in this Ipopt build (status " << P.solution().stat << ")\n";
  }

  // The default linear solver, AUTO, is the first that can be used among MA57, MA27 and MUMPS;
  // linear_solver_available agrees with what a solve with that solver does; a library of HSL
  // routines that does not exist leaves a usable default
  {
    typedef mc::NLPSLV_IPOPT::Options OPT;
    OPT const def;
    OPT::LINEAR_SOLVER const lin = mc::NLPSLV_IPOPT::default_linear_solver();
    std::cout << "IPOPT: linear solver AUTO = " << lname[lin] << "; available:";
    for( int l : { OPT::MA57, OPT::MA27, OPT::MUMPS } )
      if( mc::NLPSLV_IPOPT::linear_solver_available( (OPT::LINEAR_SOLVER)l ) ) std::cout << " " << lname[l];
    std::cout << "\n";
    check( def.LINMETH == OPT::AUTO && def.HSLLIB.empty(), "default options: LINMETH = AUTO, HSLLIB empty" );
    check( lin == OPT::MA57 || lin == OPT::MA27 || lin == OPT::MUMPS, "AUTO stands for MA57, MA27 or MUMPS" );
    check( mc::NLPSLV_IPOPT::linear_solver( def ) == lin && mc::NLPSLV_IPOPT::linear_solver_available( OPT::AUTO ),
           "linear_solver(options) gives the solver of AUTO" );
    OPT named; named.LINMETH = OPT::MUMPS;
    check( mc::NLPSLV_IPOPT::linear_solver( named ) == OPT::MUMPS, "linear_solver(options) gives a solver named explicitly" );
    bool agree = true, first = true;
    for( int l : { OPT::MA57, OPT::MA27, OPT::MUMPS } ){
      mc::FFGraph DAG;
      mc::FFVar X( &DAG );
      NLP P;
      P.set_dag( &DAG );
      P.add_var( X, -1., 1. );
      P.set_obj( mc::BASE_OPT::MIN, sqr(X-0.5) );
      configure( P, NLP::IPOPT );
      P.options.IPOPT.LINMETH = (OPT::LINEAR_SOLVER)l;
      P.setup();
      double x0 = 0.;
      P.solve( &x0 );
      bool const solved = !P.solution().x.empty() && std::fabs( P.solution().x[0] - 0.5 ) < 1e-5;
      bool const avail  = mc::NLPSLV_IPOPT::linear_solver_available( (OPT::LINEAR_SOLVER)l );
      if( solved != avail ) agree = false;
      // AUTO is the first of the three that can be used
      if( avail && first ){ first = false; if( lin != l ) agree = false; }
    }
    check( agree, "linear_solver_available agrees with a solve for MA57, MA27 and MUMPS, and AUTO is the first available" );
    if( ipopt_linmeth < 0 ){
      mc::FFGraph DAG;
      mc::FFVar X( &DAG );
      NLP P;
      P.set_dag( &DAG );
      P.add_var( X, -1., 1. );
      P.set_obj( mc::BASE_OPT::MIN, sqr(X-0.5) );
      configure( P, NLP::IPOPT );
      P.options.IPOPT.HSLLIB = "/nonexistent/libhsl_canon_check.so";
      P.setup();
      double x0 = 0.;
      P.solve( &x0 );
      OPT::LINEAR_SOLVER const lin2 = mc::NLPSLV_IPOPT::default_linear_solver( P.options.IPOPT.HSLLIB );
      check( mc::NLPSLV_IPOPT::linear_solver_available( lin2, P.options.IPOPT.HSLLIB ) == ipopt_usable
             && ( !ipopt_usable || ( !P.solution().x.empty() && std::fabs( P.solution().x[0] - 0.5 ) < 1e-5 ) ),
             std::string( "HSLLIB naming a library that does not exist: AUTO = " ) + lname[lin2] + ", solve succeeds" );
    }
  }

  // Ipopt stopping before finalize_solution (a linear solver that Ipopt accepts but cannot load,
  // as MA57 without HSL) leaves no solution: neither the point of the previous solve, nor a crash
  // in the multistart, which read the missing point (both fixed 19 Nov 2026)
  {
    std::cout << "IPOPT: linear solvers that cannot be loaded\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    NLP P;
    P.set_dag( &DAG );
    P.add_var( X[0], -3., 3. );
    P.add_var( X[1], -2., 2. );
    P.set_obj( mc::BASE_OPT::MIN, camelback( X ) );
    configure( P, NLP::IPOPT );
    P.setup();
    double x0[2] = { 1., 1. };
    int const lin0 = P.options.IPOPT.LINMETH;
    unsigned ntested = 0;
    // MA27, MA57, MA77, MA86, and MA97 with Ipopt 3.14 or later, where it is looked up in the library
    // before Ipopt gets it (Ipopt crashes on it when it cannot load it, and 3.11 aborts the program);
    // PARDISO, WSMP, PARDISOMKL and SPRAL are not accepted as options unless they are in the build
#if IPOPT_VERSION_MAJOR > 3 || ( IPOPT_VERSION_MAJOR == 3 && IPOPT_VERSION_MINOR >= 14 )
    int const nhsl = 5;
    std::string const nolib = "/nonexistent/libhsl_canon_check.so";
    check( mc::NLPSLV_IPOPT::linear_solver_available( mc::NLPSLV_IPOPT::Options::MA27, nolib )
           || !mc::NLPSLV_IPOPT::linear_solver_available( mc::NLPSLV_IPOPT::Options::MA97, nolib ),
           "MA97 from a library that does not exist: not available unless compiled in, no crash" );
#else
    int const nhsl = 4;
#endif
    for( int l = 0; l < nhsl; l++ ){
      // a point first, with the linear solver of the other tests if it can be used
      P.options.IPOPT.LINMETH = (mc::NLPSLV_IPOPT::Options::LINEAR_SOLVER)lin0;
      if( ipopt_usable ) P.solve( x0 );
      P.options.IPOPT.LINMETH = (mc::NLPSLV_IPOPT::Options::LINEAR_SOLVER)l;
      P.solve( x0 );
      if( !P.solution().x.empty() && P.get_status() == NLP::SUCCESSFUL ) continue;  // loaded
      ++ntested;
      check( P.solution().x.empty() && !P.is_feasible( 1e-6 ),
             std::string( lname[l] ) + " not loaded: no solution left, not the previous point (" + status( P ) + ")" );
#ifdef CANON__USE_SOBOL
      P.options.MAXTHREAD = 1;
      P.solve( 4 );
      check( P.solution().x.empty() || !P.is_feasible( 1e-6 ),
             std::string( lname[l] ) + " not loaded: multistart returns without a solution (" + status( P ) + ")" );
#endif
    }
    if( !ntested ) std::cout << "        SKIPPED: every linear solver could be used in this Ipopt build\n";
  }
#endif

  std::vector<SLV> solvers;
  for( int s = NLP::SNOPT; s <= NLP::TORCH; s++ ){
    SLV const slv = (SLV)s;
    if( slv == NLP::IPOPT && NLP::available( slv ) && !ipopt_usable ) continue;
    if( NLP::available( slv ) ) solvers.push_back( slv );
  }

  for( int s = NLP::SNOPT; s <= NLP::TORCH; s++ ){
    SLV const slv = (SLV)s;
    if( !NLP::available( slv ) ){ test_unavailable( slv ); continue; }
    if( slv == NLP::IPOPT && !ipopt_usable ) continue;
    test_common( slv );
    if( slv != NLP::TORCH ) test_constrained( slv );
    test_specific( slv );
  }

  if( !solvers.empty() ){
    test_comparison( "Rosenbrock", false, solvers );
    test_comparison( "Six-hump camelback", true, solvers );
  }

  if( solvers.empty() ){
    std::cout << ( nfail? "FAILED: " + std::to_string( nfail ): std::string( "SKIPPED: no solver to test" ) ) << std::endl;
    return nfail? nfail: 77;
  }
  std::cout << ( nfail? "FAILED: " + std::to_string( nfail ): std::string( "PASSED" ) ) << std::endl;
  return nfail;
}
