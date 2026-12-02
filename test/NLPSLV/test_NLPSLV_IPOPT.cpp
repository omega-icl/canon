// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Tests for mc::NLPSLV_IPOPT: the documented example, HS071 with every gradient
// method and both Hessian strategies, exact-Hessian cases (a variable absent from
// every function, variables in reverse order with a parameter, a lazy objective on
// a model without one), parameters and linear rows, lazy objective/constraint
// changes, feasibility, and multistart.  Each solution is checked for status,
// optimum, feasibility and stationarity (the multipliers).
//
// Usage: test_NLPSLV_IPOPT [MA27|MA57|MA77|MA86|MA97|PARDISO|WSMP|MUMPS|PARDISOMKL|SPRAL]
// The linear solver is the class default (MA57) unless one is given.  Multistart
// runs on 4 threads (NLPSLV_IPOPT reduces this to one thread with MUMPS in Ipopt
// versions before 3.14, where concurrent MUMPS solves are not thread-safe).
#define CANON__USE_SOBOL
#include "nlpslv_ipopt.hpp"
#include "interval.hpp"
#include <cmath>
#include <cstring>

typedef mc::Interval I;
typedef mc::NLPSLV_IPOPT::Options OPT;
static int nfail = 0;
static OPT::LINEAR_SOLVER linmeth = mc::NLPSLV_IPOPT::Options().LINMETH;

static void check( bool ok, std::string const& what ){
  std::cout << ( ok? "  ok    ": "  FAIL  " ) << what << std::endl;
  nfail += !ok;
}
static bool near( double a, double b, double tol=1e-5 ){
  return std::fabs( a - b ) <= tol * ( 1. + std::fabs( b ) );
}
static void set_options( mc::NLPSLV_IPOPT& NLP, OPT::HESSIAN_STRATEGY hm=OPT::EXACT ){
  NLP.options.DISPLEVEL = 0;
  NLP.options.LINMETH   = linmeth;
  NLP.options.HESSMETH  = hm;
  NLP.options.FEASTOL   = 1e-9;
  NLP.options.OPTIMTOL  = 1e-9;
}
static std::string status( mc::NLPSLV_IPOPT const& NLP ){
  return "status " + std::to_string( NLP.solution().stat );
}

int main( int argc, char** argv )
{
  char const* lname[] = { "MA27", "MA57", "MA77", "MA86", "MA97", "PARDISO", "WSMP", "MUMPS", "PARDISOMKL", "SPRAL" };
  bool known = ( argc < 2 );
  for( int l = OPT::MA27; argc > 1 && l <= OPT::SPRAL; l++ )
    if( !std::strcmp( argv[1], lname[l] ) ){ linmeth = (OPT::LINEAR_SOLVER)l; known = true; }
  if( !known ){ std::cerr << "Unknown linear solver " << argv[1] << "\n"; return 2; }
  std::cout << "Linear solver: " << lname[linmeth] << "\n";

  // A linear solver missing from the Ipopt build makes every solve fail with
  // Invalid_Option and an empty solution: skip the tests (exit code 77)
  {
    mc::FFGraph DAG;
    mc::FFVar X( &DAG );
    mc::NLPSLV_IPOPT NLP;
    NLP.set_dag( &DAG );
    NLP.add_var( X, -1., 1. );
    NLP.set_obj( mc::BASE_OPT::MIN, sqr(X-0.5) );
    set_options( NLP );
    NLP.setup();
    double x0 = 0.;
    if( NLP.solve( &x0 ) == Ipopt::Invalid_Option || NLP.solution().x.empty() ){
      std::cout << "SKIPPED: linear solver " << lname[linmeth] << " not available in this Ipopt build"
                << " (status " << NLP.solution().stat << ")" << std::endl;
      return 77;
    }
  }
  char const* gname[] = { "FSYM", "BSYM", "FAD", "BAD", "FD" };
  char const* hname[] = { "EXACT", "LBFGS" };

  // Documented example: max p1+p2 s.t. p1*p2 <= 4, 0<=p1<=6, 0<=p2<=4
  for( int hm = OPT::EXACT; hm <= OPT::LBFGS; hm++ ){
    std::cout << "Documented example with HESSMETH = " << hname[hm] << "\n";
    mc::FFGraph DAG;
    const unsigned NP = 2; mc::FFVar P[NP];
    for( unsigned i=0; i<NP; i++ ) P[i].set( &DAG );
    mc::NLPSLV_IPOPT NLP;
    NLP.set_dag( &DAG );
    NLP.add_var( P[0], 0, 6 );
    NLP.add_var( P[1], 0, 4 );
    NLP.set_obj( mc::BASE_OPT::MAX, P[0]+P[1] );
    NLP.add_ctr( mc::BASE_OPT::LE, P[0]*P[1]-4. );
    set_options( NLP, (OPT::HESSIAN_STRATEGY)hm );
    NLP.setup();
    double p0[NP] = { 5., 1. };
    NLP.solve( p0 );
    if( hm == OPT::EXACT ) std::cout << NLP.solution();
    auto const& sol = NLP.solution();
    check( NLP.get_status() == mc::NLPSLV_IPOPT::SUCCESSFUL, status( NLP ) );
    check( near( sol.x[0], 6. ) && near( sol.x[1], 2./3. ), "optimum (6, 2/3)" );
    check( near( sol.uf[1], 1./6., 1e-4 ) && near( sol.ux[0], 8./9., 1e-4 ) && near( sol.ux[1], 0., 1e-4 ),
           "multipliers as in the SNOPT documentation (ux0 = 8/9, uf1 = 1/6)" );
    check( NLP.is_feasible( 1e-7 ) && NLP.is_stationary( 1e-6 ), "feasible and stationary" );
  }

  // HS071 with every gradient method and both Hessian strategies
  for( int hm = OPT::EXACT; hm <= OPT::LBFGS; hm++ ){
    for( int gm = OPT::FSYM; gm <= OPT::FD; gm++ ){
      std::cout << "HS071 with GRADMETH = " << gname[gm] << ", HESSMETH = " << hname[hm] << "\n";
      mc::FFGraph DAG;
      std::vector<mc::FFVar> X = DAG.add_vars( 4 );
      mc::NLPSLV_IPOPT NLP;
      NLP.set_dag( &DAG );
      for( auto const& x : X ) NLP.add_var( x, 1., 5. );
      NLP.set_obj( mc::BASE_OPT::MIN, X[0]*X[3]*(X[0]+X[1]+X[2])+X[2] );
      NLP.add_ctr( mc::BASE_OPT::GE, X[0]*X[1]*X[2]*X[3]-25. );
      NLP.add_ctr( mc::BASE_OPT::EQ, sqr(X[0])+sqr(X[1])+sqr(X[2])+sqr(X[3])-40. );
      set_options( NLP, (OPT::HESSIAN_STRATEGY)hm );
      NLP.options.GRADMETH  = (OPT::GRADIENT_STRATEGY)gm;
      NLP.options.GRADCHECK = ( gm == OPT::FSYM && hm == OPT::EXACT ); // Ipopt's derivative checker
      NLP.options.DISPLEVEL = ( NLP.options.GRADCHECK? 4: 0 );
      NLP.setup();
      double x0[4] = { 1., 5., 5., 1. };
      NLP.solve( x0 );
      auto const& sol = NLP.solution();
      check( NLP.get_status() == mc::NLPSLV_IPOPT::SUCCESSFUL, status( NLP ) );
      check( near( sol.f[0], 17.0140173, 1e-6 ), "objective 17.0140173: " + std::to_string( sol.f[0] ) );
      check( NLP.is_feasible( 1e-6 ) && NLP.is_stationary( gm == OPT::FD? 1e-4: 1e-5 ), "feasible and stationary" );
    }
  }

  // Exact Hessian: the Newton iteration converges in a few iterations only if the
  // Lagrangian Hessian is right, so MAXITER is kept small.  These cases defeat a
  // Hessian built in the wrong index space (a variable absent from every function,
  // variables not in DAG order) or missing the objective (lazy objective set on a
  // model created without one).
  for( int gm = OPT::FSYM; gm <= OPT::FD; gm++ ){
    std::cout << "Exact Hessian with GRADMETH = " << gname[gm] << "\n";
    {
      // x0 absent from every function; max -(exp(x1-1)-x1+(x1*x2-2)^2+(x3-x2)^2)
      // s.t. x1*x2*x3 <= 5 (inactive): optimum (., 1, 2, 2), value 0
      mc::FFGraph DAG;
      std::vector<mc::FFVar> X = DAG.add_vars( 4 );
      mc::NLPSLV_IPOPT NLP;
      NLP.set_dag( &DAG );
      for( auto const& x : X ) NLP.add_var( x, 0.1, 3. );
      NLP.set_obj( mc::BASE_OPT::MAX, -( exp(X[1]-1.)-X[1]+sqr(X[1]*X[2]-2.)+sqr(X[3]-X[2]) ) );
      NLP.add_ctr( mc::BASE_OPT::LE, X[1]*X[2]*X[3]-5. );
      set_options( NLP );
      NLP.options.GRADMETH = (OPT::GRADIENT_STRATEGY)gm;
      NLP.options.MAXITER  = 25;
      NLP.setup();
      double x0[4] = { 1., 2.5, 0.5, 0.5 };
      NLP.solve( x0 );
      auto const& sol = NLP.solution();
      check( NLP.get_status() == mc::NLPSLV_IPOPT::SUCCESSFUL && near( sol.x[1], 1. ) && near( sol.x[2], 2. )
             && near( sol.x[3], 2. ) && near( sol.f[0], 0. ) && NLP.is_stationary( 1e-6 ),
             "x0 absent, max: (., 1, 2, 2) in " + std::to_string( NLP.options.MAXITER ) + " iterations, " + status( NLP ) );
    }
    {
      // variables added in reverse DAG order, parameter p:
      // min p*x0^2 + x0*x1 + (x1-2)^2 + exp(x2) - 2*x2 s.t. x0 + x1 + x2 = 3
      mc::FFGraph DAG;
      std::vector<mc::FFVar> X = DAG.add_vars( 3 );
      mc::FFVar p( &DAG );
      mc::NLPSLV_IPOPT NLP;
      NLP.set_dag( &DAG );
      NLP.add_par( p );
      for( int i=2; i>=0; i-- ) NLP.add_var( X[i], -5., 5. );
      NLP.set_obj( mc::BASE_OPT::MIN, p*sqr(X[0])+X[0]*X[1]+sqr(X[1]-2.)+exp(X[2])-2.*X[2] );
      NLP.add_ctr( mc::BASE_OPT::EQ, X[0]+X[1]+X[2]-3. );
      set_options( NLP );
      NLP.options.GRADMETH = (OPT::GRADIENT_STRATEGY)gm;
      NLP.options.MAXITER  = 25;
      NLP.setup();
      double pv = 1.5, x0[3] = { 0., 0., 0. };
      NLP.solve( x0, (double*)nullptr, (double*)nullptr, &pv );
      auto const& sol = NLP.solution();
      // stationarity: 2p x0 + x1 = l, x0 + 2(x1-2) = l, exp(x2) - 2 = l, sum = 3
      // with the variables listed as (x2, x1, x0)
      double const x2 = sol.x[0], x1 = sol.x[1], xa = sol.x[2], l = std::exp( x2 ) - 2.;
      check( NLP.get_status() == mc::NLPSLV_IPOPT::SUCCESSFUL && near( 2.*pv*xa+x1, l, 1e-6 )
             && near( xa+2.*(x1-2.), l, 1e-6 ) && near( xa+x1+x2, 3., 1e-6 ) && NLP.is_stationary( 1e-6 ),
             "reversed variables, parameter: KKT point (" + std::to_string( xa ) + ", " + std::to_string( x1 )
             + ", " + std::to_string( x2 ) + "), " + status( NLP ) );
    }
    {
      // no objective at setup, then a lazy objective and a lazy constraint:
      // min (x0-.5)^2 + (x1-.5)^2 + exp(x2) - 2*x2 s.t. x0^2 + x1*x2 <= 2 (inactive)
      mc::FFGraph DAG;
      std::vector<mc::FFVar> X = DAG.add_vars( 3 );
      mc::NLPSLV_IPOPT NLP;
      NLP.set_dag( &DAG );
      for( auto const& x : X ) NLP.add_var( x, -2., 2. );
      NLP.add_ctr( mc::BASE_OPT::LE, sqr(X[0])+X[1]*X[2]-2. );
      set_options( NLP );
      NLP.options.GRADMETH = (OPT::GRADIENT_STRATEGY)gm;
      NLP.options.MAXITER  = 25;
      NLP.setup();
      NLP.set_obj_lazy( mc::BASE_OPT::MIN, sqr(X[0]-.5)+sqr(X[1]-.5)+exp(X[2])-2.*X[2] );
      double x0[3] = { -1.5, 1.5, -1.5 };
      NLP.solve( x0 );
      auto const& sol = NLP.solution();
      check( NLP.get_status() == mc::NLPSLV_IPOPT::SUCCESSFUL && near( sol.x[0], .5 ) && near( sol.x[1], .5 )
             && near( sol.x[2], std::log( 2. ) ) && NLP.is_stationary( 1e-6 ),
             "lazy objective on a model without one: (0.5, 0.5, ln 2), " + status( NLP ) );
      // x0+x1+x2 >= 2 is active: x0 = x1 = .5+l/2, x2 = ln(2+l), with l + ln(2+l) = 1
      NLP.add_ctr_lazy( mc::BASE_OPT::GE, X[0]+X[1]+X[2]-2. );
      NLP.solve( x0 );
      double l = 0.;
      for( int it=0; it<50; it++ ) l -= ( l + std::log( 2.+l ) - 1. ) / ( 1. + 1./( 2.+l ) );
      check( NLP.get_status() == mc::NLPSLV_IPOPT::SUCCESSFUL && near( sol.x[0], .5+l/2. ) && near( sol.x[1], .5+l/2. )
             && near( sol.x[2], std::log( 2.+l ) ) && near( sol.uf[2], l, 1e-5 ) && NLP.is_stationary( 1e-6 ),
             "and a lazy constraint x0+x1+x2 >= 2: multiplier " + std::to_string( sol.uf[2] ) + ", " + status( NLP ) );
    }
  }

  // Finite differences next to a bound beyond which the objective is undefined:
  // min x^1.5 + x + (y-.5)^2 on [0,2]x[-1,1], optimum (0, 0.5) with x on its bound;
  // the differences must not step below x = 0.  The multiplier of the bound is
  // 1 + 1.5 sqrt(x), with x slightly positive at an interior-point solution
  for( int hm = OPT::EXACT; hm <= OPT::LBFGS; hm++ ){
    std::cout << "Finite differences next to a bound with HESSMETH = " << hname[hm] << "\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    mc::NLPSLV_IPOPT NLP;
    NLP.set_dag( &DAG );
    NLP.add_var( X[0], 0., 2. );
    NLP.add_var( X[1], -1., 1. );
    NLP.set_obj( mc::BASE_OPT::MIN, X[0]*sqrt(X[0]) + X[0] + sqr(X[1]-.5) );
    NLP.add_ctr( mc::BASE_OPT::LE, X[0]*sqrt(X[0]) + X[1] - 1.5 );
    set_options( NLP, (OPT::HESSIAN_STRATEGY)hm );
    NLP.options.GRADMETH = OPT::FD;
    NLP.setup();
    double x0[2] = { 1., 0. };
    NLP.solve( x0 );
    auto const& sol = NLP.solution();
    check( NLP.get_status() == mc::NLPSLV_IPOPT::SUCCESSFUL && std::fabs( sol.x[0] ) < 1e-7 && near( sol.x[1], .5 )
           && near( sol.ux[0], 1., 1e-3 ) && NLP.is_stationary( 1e-5 ),
           "optimum (0, 0.5), bound multiplier 1: " + std::to_string( sol.ux[0] ) + ", " + status( NLP ) );
  }

  // Parameters, linear objective and constraints
  {
    std::cout << "Parameters and linear rows\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    mc::FFVar p( &DAG );
    mc::NLPSLV_IPOPT NLP;
    NLP.set_dag( &DAG );
    NLP.add_par( p );
    NLP.add_var( X[0], -10., 10. );
    NLP.add_var( X[1], -10., 10. );
    NLP.set_obj( mc::BASE_OPT::MIN, X[0]+2*X[1] );                // linear objective
    NLP.add_ctr( mc::BASE_OPT::GE, X[0]+X[1]-1. );                // linear
    NLP.add_ctr( mc::BASE_OPT::LE, sqr(X[0]-p)+sqr(X[1])-4. );    // nonlinear, parametric
    set_options( NLP );
    NLP.setup();
    for( double pv : { 0., 1. } ){
      double x0[2] = { pv, 0. };
      NLP.solve( x0, (double*)nullptr, (double*)nullptr, &pv );
      auto const& sol = NLP.solution();
      // min x+2y on the disc (x-p)^2+y^2<=4 with x+y>=1: active disc and line
      double const xs = ( 1. + pv + std::sqrt( 8. - (1.-pv)*(1.-pv) ) ) / 2., ys = 1. - xs;
      check( NLP.get_status() == mc::NLPSLV_IPOPT::SUCCESSFUL && near( sol.x[0], xs ) && near( sol.x[1], ys ),
             "p = " + std::to_string( pv ) + ": optimum (" + std::to_string( sol.x[0] ) + ", " + std::to_string( sol.x[1] ) + ")" );
      check( NLP.is_feasible( 1e-6 ) && NLP.is_stationary( 1e-5 ), "feasible and stationary" );
    }
    bool thrown = false;
    try{ double x0[2] = { 0., 0. }; NLP.solve( x0 ); }
    catch( mc::NLPSLV_IPOPT::Exceptions const& ){ thrown = true; }
    check( thrown, "missing parameter values throw" );
  }

  // Lazy objective and constraint changes
  {
    std::cout << "Lazy objective and constraint\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    mc::NLPSLV_IPOPT NLP;
    NLP.set_dag( &DAG );
    NLP.add_var( X[0], -2., 2. );
    NLP.add_var( X[1], -2., 2. );
    NLP.set_obj( mc::BASE_OPT::MIN, sqr(X[0]-1.)+sqr(X[1]-1.) );
    set_options( NLP );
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

  // Feasibility problems: no objective; an infeasible problem
  {
    std::cout << "Feasibility\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    {
      mc::NLPSLV_IPOPT NLP;
      NLP.set_dag( &DAG );
      NLP.add_var( X[0], -2., 2. );
      NLP.add_var( X[1], -2., 2. );
      NLP.add_ctr( mc::BASE_OPT::EQ, sqr(X[0])+sqr(X[1])-1. );
      NLP.add_ctr( mc::BASE_OPT::EQ, X[0]-X[1]-0.5 );
      set_options( NLP );
      NLP.setup();
      double x0[2] = { 1., 1. };
      NLP.solve( x0 );
      check( NLP.get_status() == mc::NLPSLV_IPOPT::SUCCESSFUL && NLP.is_feasible( 1e-6 ) && NLP.is_stationary( 1e-6 ),
             "no objective: feasible point found, stationary" );
    }
    mc::NLPSLV_IPOPT NLP;
    NLP.set_dag( &DAG );
    NLP.add_var( X[0], -2., 2. );
    NLP.add_var( X[1], -2., 2. );
    NLP.set_obj( mc::BASE_OPT::MIN, X[0]+X[1] );
    NLP.add_ctr( mc::BASE_OPT::GE, X[0]+X[1]-1. );
    NLP.add_ctr( mc::BASE_OPT::LE, X[0]+X[1]+1. );
    set_options( NLP );
    NLP.setup();
    double x0[2] = { 0., 0. };
    int stat = NLP.solve( x0 );
    check( NLP.get_status() == mc::NLPSLV_IPOPT::INFEASIBLE && stat == NLP.solution().stat,
           "infeasible problem detected: " + status( NLP ) );
  }

  // Status after an iteration limit: not reported as solved
  {
    std::cout << "Iteration limit\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 4 );
    mc::NLPSLV_IPOPT NLP;
    NLP.set_dag( &DAG );
    for( auto const& x : X ) NLP.add_var( x, 1., 5. );
    NLP.set_obj( mc::BASE_OPT::MIN, X[0]*X[3]*(X[0]+X[1]+X[2])+X[2] );
    NLP.add_ctr( mc::BASE_OPT::GE, X[0]*X[1]*X[2]*X[3]-25. );
    NLP.add_ctr( mc::BASE_OPT::EQ, sqr(X[0])+sqr(X[1])+sqr(X[2])+sqr(X[3])-40. );
    set_options( NLP );
    NLP.options.MAXITER = 2;
    NLP.setup();
    double x0[4] = { 1., 5., 5., 1. };
    int stat = NLP.solve( x0 );
    check( NLP.get_status() == mc::NLPSLV_IPOPT::INTERRUPTED && stat == NLP.solution().stat,
           "MAXITER = 2 reported as interrupted: " + status( NLP ) );
  }

  // Multistart on a problem with several local minima
  {
    std::cout << "Multistart\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    mc::NLPSLV_IPOPT NLP;
    NLP.set_dag( &DAG );
    NLP.add_var( X[0], -3., 3. );
    NLP.add_var( X[1], -3., 3. );
    // Six-hump camel: global minima -1.0316 at (0.0898,-0.7126) and (-0.0898,0.7126)
    NLP.set_obj( mc::BASE_OPT::MIN, (4.-2.1*sqr(X[0])+pow(X[0],4)/3.)*sqr(X[0])+X[0]*X[1]+(-4.+4.*sqr(X[1]))*sqr(X[1]) );
    set_options( NLP );
    NLP.options.MAXTHREAD = 4;
    NLP.setup();
    I Xbnd[2] = { I(-3.,3.), I(-3.,3.) };
    NLP.solve( 32, Xbnd, (double*)nullptr, (bool*)nullptr, true );
    check( near( NLP.solution().f[0], -1.0316284535, 1e-6 ), "global minimum -1.0316: " + std::to_string( NLP.solution().f[0] ) );
  }

  std::cout << ( nfail? "FAILED: ": "PASSED" ) << ( nfail? std::to_string( nfail ): "" ) << std::endl;
  return nfail;
}
