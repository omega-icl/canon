// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Tests for mc::NLPSLV_SNOPT: the documented example, HS071 with every gradient
// method (and a warm start), parameters and linear rows, lazy objective/constraint
// changes, feasibility problems (including a lazy objective on a model created
// without one), solver status, and multistart.  Each solution is checked for
// status, optimum, feasibility and stationarity (the multipliers).
// Needs SNOPT 7.7 or later (snoptProblem.hpp, libsnopt7_cpp).
#define CANON__USE_SOBOL
#include "nlpslv_snopt.hpp"
#include "interval.hpp"
#include <cmath>

typedef mc::Interval I;
static int nfail = 0;

static void check( bool ok, std::string const& what ){
  std::cout << ( ok? "  ok    ": "  FAIL  " ) << what << std::endl;
  nfail += !ok;
}
static bool near( double a, double b, double tol=1e-5 ){
  return std::fabs( a - b ) <= tol * ( 1. + std::fabs( b ) );
}

int main()
{
  // Documented example: max p1+p2 s.t. p1*p2 <= 4, 0<=p1<=6, 0<=p2<=4
  {
    std::cout << "Documented example\n";
    mc::FFGraph DAG;
    const unsigned NP = 2; mc::FFVar P[NP];
    for( unsigned i=0; i<NP; i++ ) P[i].set( &DAG );
    mc::NLPSLV_SNOPT NLP;
    NLP.set_dag( &DAG );
    NLP.add_var( P[0], 0, 6 );
    NLP.add_var( P[1], 0, 4 );
    NLP.set_obj( mc::BASE_OPT::MAX, P[0]+P[1] );
    NLP.add_ctr( mc::BASE_OPT::LE, P[0]*P[1]-4. );
    NLP.options.DISPLEVEL = 0;
    NLP.options.FEASTOL   = 1e-8;
    NLP.options.OPTIMTOL  = 1e-8;
    NLP.setup();
    double p0[NP] = { 5., 1. };
    int stat = NLP.solve( p0 );
    std::cout << NLP.solution();
    auto const& sol = NLP.solution();
    check( NLP.get_status() == mc::NLPSLV_SNOPT::SUCCESSFUL, "status " + std::to_string( stat ) );
    check( near( sol.x[0], 6. ) && near( sol.x[1], 2./3. ), "optimum (6, 2/3)" );
    check( near( sol.uf[1], 1./6. ) && near( sol.ux[0], 8./9. ) && near( sol.ux[1], 0. ),
           "multipliers as in the SNOPT documentation (ux0 = 8/9, uf1 = 1/6)" );
    check( NLP.is_feasible( 1e-7 ) && NLP.is_stationary( 1e-6 ), "feasible and stationary" );
  }

  // HS071 with every gradient method
  char const* gname[] = { "FSYM", "BSYM", "FAD", "BAD", "FD" };
  for( int gm = mc::NLPSLV_SNOPT::Options::FSYM; gm <= mc::NLPSLV_SNOPT::Options::FD; gm++ ){
    std::cout << "HS071 with GRADMETH = " << gname[gm] << "\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 4 );
    mc::NLPSLV_SNOPT NLP;
    NLP.set_dag( &DAG );
    for( auto const& x : X ) NLP.add_var( x, 1., 5. );
    NLP.set_obj( mc::BASE_OPT::MIN, X[0]*X[3]*(X[0]+X[1]+X[2])+X[2] );
    NLP.add_ctr( mc::BASE_OPT::GE, X[0]*X[1]*X[2]*X[3]-25. );
    NLP.add_ctr( mc::BASE_OPT::EQ, sqr(X[0])+sqr(X[1])+sqr(X[2])+sqr(X[3])-40. );
    NLP.options.DISPLEVEL = ( gm == 0? 2: 0 );
    NLP.options.GRADMETH  = (mc::NLPSLV_SNOPT::Options::GRADIENT_STRATEGY)gm;
    NLP.options.GRADCHECK = ( gm == 0 );
    NLP.options.OPTIMTOL  = 1e-9;
    NLP.setup();
    double x0[4] = { 1., 5., 5., 1. };
    NLP.solve( x0 );
    auto const& sol = NLP.solution();
    check( NLP.get_status() == mc::NLPSLV_SNOPT::SUCCESSFUL, "status " + std::to_string( sol.stat ) );
    check( near( sol.f[0], 17.0140173, 1e-6 ), "objective 17.0140173: " + std::to_string( sol.f[0] ) );
    check( NLP.is_feasible( 1e-6 ) && NLP.is_stationary( gm == 4? 1e-4: 1e-5 ), "feasible and stationary" );
    if( gm != mc::NLPSLV_SNOPT::Options::FSYM ) continue;
    // Warm start from the previous solution (states, multipliers): same optimum
    NLP.solve( (double*)nullptr, (double*)nullptr, (double*)nullptr, (double*)nullptr, true );
    check( NLP.get_status() == mc::NLPSLV_SNOPT::SUCCESSFUL && near( NLP.solution().f[0], 17.0140173, 1e-6 ),
           "warm start: status " + std::to_string( NLP.solution().stat ) );
    // Major iteration limit: not reported as solved
    NLP.options.MAXITER = 1;
    NLP.solve( x0 );
    check( NLP.get_status() == mc::NLPSLV_SNOPT::INTERRUPTED,
           "MAXITER = 1 reported as interrupted: status " + std::to_string( NLP.solution().stat ) );
  }

  // Parameters, linear objective and constraints, double-sided row via two constraints
  {
    std::cout << "Parameters and linear rows\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    mc::FFVar p( &DAG );
    mc::NLPSLV_SNOPT NLP;
    NLP.set_dag( &DAG );
    NLP.add_par( p );
    NLP.add_var( X[0], -10., 10. );
    NLP.add_var( X[1], -10., 10. );
    NLP.set_obj( mc::BASE_OPT::MIN, X[0]+2*X[1] );                // linear objective
    NLP.add_ctr( mc::BASE_OPT::GE, X[0]+X[1]-1. );                // linear
    NLP.add_ctr( mc::BASE_OPT::LE, sqr(X[0]-p)+sqr(X[1])-4. );    // nonlinear, parametric
    NLP.options.DISPLEVEL = 0;
    NLP.setup();
    for( double pv : { 0., 1. } ){
      double x0[2] = { pv, 0. };
      NLP.solve( x0, (double*)nullptr, (double*)nullptr, &pv );
      auto const& sol = NLP.solution();
      // min x+2y on the disc (x-p)^2+y^2<=4 with x+y>=1: active disc and line
      double const xs = ( 1. + pv + std::sqrt( 8. - (1.-pv)*(1.-pv) ) ) / 2., ys = 1. - xs;
      check( NLP.get_status() == mc::NLPSLV_SNOPT::SUCCESSFUL && near( sol.x[0], xs ) && near( sol.x[1], ys ),
             "p = " + std::to_string( pv ) + ": optimum (" + std::to_string( sol.x[0] ) + ", " + std::to_string( sol.x[1] ) + ")" );
      check( NLP.is_feasible( 1e-6 ) && NLP.is_stationary( 1e-5 ), "feasible and stationary" );
    }
  }

  // Lazy objective and constraint changes
  {
    std::cout << "Lazy objective and constraint\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    mc::NLPSLV_SNOPT NLP;
    NLP.set_dag( &DAG );
    NLP.add_var( X[0], -2., 2. );
    NLP.add_var( X[1], -2., 2. );
    NLP.set_obj( mc::BASE_OPT::MIN, sqr(X[0]-1.)+sqr(X[1]-1.) );
    NLP.options.DISPLEVEL = 0;
    NLP.setup();
    double x0[2] = { 0., 0. };
    NLP.solve( x0 );
    check( near( NLP.solution().x[0], 1. ) && near( NLP.solution().x[1], 1. ), "unconstrained optimum (1, 1)" );
    NLP.add_ctr_lazy( mc::BASE_OPT::LE, X[0]+X[1]-1. );
    NLP.solve( x0 );
    check( near( NLP.solution().x[0], .5 ) && near( NLP.solution().x[1], .5 ) && NLP.is_stationary( 1e-6 ),
           "with x+y<=1: (0.5, 0.5), stationary" );
    NLP.set_obj_lazy( mc::BASE_OPT::MAX, X[0]-X[1] );
    NLP.solve( x0 );
    check( near( NLP.solution().x[0], 2. ) && near( NLP.solution().x[1], -2. ) && NLP.is_stationary( 1e-6 ),
           "max x-y: (2, -2), stationary" );
    NLP.restore_model();
    NLP.solve( x0 );
    check( near( NLP.solution().x[0], 1. ) && near( NLP.solution().x[1], 1. ), "restored model: (1, 1)" );
  }

  // Feasibility problems: no objective, and FEASPB; an infeasible problem
  {
    std::cout << "Feasibility\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    for( int feaspb = 0; feaspb < 2; feaspb++ ){
      mc::NLPSLV_SNOPT NLP;
      NLP.set_dag( &DAG );
      NLP.add_var( X[0], -2., 2. );
      NLP.add_var( X[1], -2., 2. );
      if( feaspb ) NLP.set_obj( mc::BASE_OPT::MIN, sqr(X[0])*X[1] );
      NLP.add_ctr( mc::BASE_OPT::EQ, sqr(X[0])+sqr(X[1])-1. );
      NLP.add_ctr( mc::BASE_OPT::EQ, X[0]-X[1]-0.5 );
      NLP.options.DISPLEVEL = 0;
      NLP.options.FEASPB    = feaspb;
      NLP.setup();
      double x0[2] = { 1., 1. };
      NLP.solve( x0 );
      bool const succ = NLP.get_status() == mc::NLPSLV_SNOPT::SUCCESSFUL;
      bool const feas = NLP.is_feasible( 1e-6 ), stat = NLP.is_stationary( 1e-6 );
      check( succ && feas && stat, std::string( feaspb? "FEASPB": "no objective" ) + ": feasible point found, stationary"
             + " (status " + std::to_string( NLP.solution().stat ) + ( feas? "": ", NOT feasible" )
             + ( stat? "": ", NOT stationary" ) + ")" );
      if( feaspb ) continue;
      // Lazy objective on the model created without one: the two feasible points are
      // ((1+sqrt7)/4, (-1+sqrt7)/4) and ((1-sqrt7)/4, (-1-sqrt7)/4), the second minimises x+y
      // from (-1,-1): both feasible points are local minima, the nearest one is reached
      NLP.set_obj_lazy( mc::BASE_OPT::MIN, X[0]+X[1] );
      double x1[2] = { -1., -1. };
      NLP.solve( x1 );
      check( NLP.get_status() == mc::NLPSLV_SNOPT::SUCCESSFUL && near( NLP.solution().x[0], (1.-std::sqrt(7.))/4. )
             && near( NLP.solution().x[1], (-1.-std::sqrt(7.))/4. ) && NLP.is_stationary( 1e-6 ),
             "then a lazy objective min x+y: ((1-sqrt7)/4, (-1-sqrt7)/4), stationary" );
      NLP.restore_model();
      NLP.solve( x0 );
      check( NLP.get_status() == mc::NLPSLV_SNOPT::SUCCESSFUL && NLP.is_feasible( 1e-6 ), "restored model: feasible point" );
    }
    mc::NLPSLV_SNOPT NLP;
    NLP.set_dag( &DAG );
    NLP.add_var( X[0], -2., 2. );
    NLP.add_var( X[1], -2., 2. );
    NLP.set_obj( mc::BASE_OPT::MIN, X[0]+X[1] );
    NLP.add_ctr( mc::BASE_OPT::GE, X[0]+X[1]-1. );
    NLP.add_ctr( mc::BASE_OPT::LE, X[0]+X[1]+1. );
    NLP.options.DISPLEVEL = 0;
    NLP.setup();
    double x0[2] = { 0., 0. };
    int stat = NLP.solve( x0 );
    check( NLP.get_status() == mc::NLPSLV_SNOPT::INFEASIBLE && stat == NLP.solution().stat,
           "infeasible problem detected: status " + std::to_string( stat ) );
  }

  // Lazy nonlinear constraint on a model without objective, for every gradient method:
  // x = y with the lazy x*y >= 1 is feasible for |x| >= 1 only
  for( int gm = mc::NLPSLV_SNOPT::Options::FSYM; gm <= mc::NLPSLV_SNOPT::Options::FD; gm++ ){
    char const* gname[] = { "FSYM", "BSYM", "FAD", "BAD", "FD" };
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    mc::NLPSLV_SNOPT NLP;
    NLP.set_dag( &DAG );
    NLP.add_var( X[0], -2., 2. );
    NLP.add_var( X[1], -2., 2. );
    NLP.add_ctr( mc::BASE_OPT::EQ, X[0]-X[1] );
    NLP.options.DISPLEVEL = 0;
    NLP.options.GRADMETH  = (mc::NLPSLV_SNOPT::Options::GRADIENT_STRATEGY)gm;
    NLP.setup();
    NLP.add_ctr_lazy( mc::BASE_OPT::GE, X[0]*X[1]-1. );
    double x0[2] = { 0.2, 0.3 };
    NLP.solve( x0 );
    check( NLP.get_status() == mc::NLPSLV_SNOPT::SUCCESSFUL && NLP.is_feasible( 1e-6 ) && std::fabs( NLP.solution().x[0] ) >= 1.-1e-6,
           std::string( "lazy constraint x*y >= 1 without objective, GRADMETH = " ) + gname[gm] + ": feasible ("
           + std::to_string( NLP.solution().x[0] ) + ", " + std::to_string( NLP.solution().x[1] ) + ")" );
  }

  // Multistart on a problem with several local minima
  {
    std::cout << "Multistart\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    mc::NLPSLV_SNOPT NLP;
    NLP.set_dag( &DAG );
    NLP.add_var( X[0], -3., 3. );
    NLP.add_var( X[1], -3., 3. );
    // Six-hump camel: global minima -1.0316 at (0.0898,-0.7126) and (-0.0898,0.7126)
    NLP.set_obj( mc::BASE_OPT::MIN, (4.-2.1*sqr(X[0])+pow(X[0],4)/3.)*sqr(X[0])+X[0]*X[1]+(-4.+4.*sqr(X[1]))*sqr(X[1]) );
    NLP.options.DISPLEVEL = 0;
    NLP.options.MAXTHREAD = 4;
    NLP.setup();
    I Xbnd[2] = { I(-3.,3.), I(-3.,3.) };
    NLP.solve( 32, Xbnd, (double*)nullptr, (bool*)nullptr, true );
    check( near( NLP.solution().f[0], -1.0316284535, 1e-6 ), "global minimum -1.0316: " + std::to_string( NLP.solution().f[0] ) );
  }

  std::cout << ( nfail? "FAILED: ": "PASSED" ) << ( nfail? std::to_string( nfail ): "" ) << std::endl;
  return nfail;
}
