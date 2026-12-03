// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Tests for mc::NLPSLV_TORCH: the documented example, a bound-constrained quadratic
// with every optimizer and every gradient method, maximisation with parameters,
// Rosenbrock, a start point outside the bounds, lazy objective changes, exceptions,
// feasibility problems, solver status, the gradient check and log file, multistart,
// and a deep copy into another DAG.  Each
// solution is checked for status, optimum and bound feasibility (first-order
// methods return no multipliers).
#define CANON__USE_SOBOL
#include "nlpslv_torch.hpp"
#include "interval.hpp"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <memory>

typedef mc::Interval I;
typedef mc::NLPSLV_TORCH::Options OPT;
static int nfail = 0;

static void check( bool ok, std::string const& what ){
  std::cout << ( ok? "  ok    ": "  FAIL  " ) << what << std::endl;
  nfail += !ok;
}
static bool near( double a, double b, double tol=1e-5 ){
  return std::fabs( a - b ) <= tol * ( 1. + std::fabs( b ) );
}
static std::string status( mc::NLPSLV_TORCH const& NLP ){
  return "status " + std::to_string( NLP.solution().stat );
}

// Step size, iteration budget and accuracy for each optimizer on the test quadratic
// (Hessian eigenvalues 1.94 and 4.06).  The adaptive methods (Adam, AdamW, Adagrad,
// RMSprop) take steps of size ~LR whatever the gradient, so they hover around the
// optimum: their projected-gradient tolerance and accuracy are looser.
struct SETTING { OPT::SOLVER_TYPE solver; char const* name; double lr; int maxiter; double optimtol, tol; };
static SETTING const settings[] = {
  { OPT::SGD,     "SGD",     0.2,   2000, 1e-8, 1e-6 },
  { OPT::ADAM,    "ADAM",    0.05,  5000, 1e-3, 1e-3 },
  { OPT::ADAMW,   "ADAMW",   0.05,  5000, 1e-3, 1e-3 },
  { OPT::ADAGRAD, "ADAGRAD", 0.5,   5000, 1e-3, 1e-3 },
  { OPT::RMSPROP, "RMSPROP", 0.01,  5000, 1e-3, 1e-3 },
  { OPT::LBFGS,   "LBFGS",   1.,     200, 1e-8, 1e-6 },
};

int main()
{
  char const* gname[] = { "FSYM", "BSYM", "FAD", "BAD", "FD" };

  // Documented example: min (x0-3)^2 + (x1+1)^2 on [-10,10]^2
  {
    std::cout << "Documented example\n";
    mc::FFGraph DAG;
    const unsigned NX = 2; mc::FFVar X[NX];
    for( unsigned i=0; i<NX; i++ ) X[i].set( &DAG );
    mc::NLPSLV_TORCH NLP;
    NLP.set_dag( &DAG );
    NLP.add_var( X[0], -10., 10. );
    NLP.add_var( X[1], -10., 10. );
    NLP.set_obj( mc::BASE_OPT::MIN, pow(X[0]-3.,2) + pow(X[1]+1.,2) );
    NLP.options.SOLVER    = OPT::LBFGS;
    NLP.options.GRADMETH  = OPT::BSYM;
    NLP.options.MAXITER   = 200;
    NLP.options.OPTIMTOL  = 1e-8;
    NLP.options.DISPLEVEL = 0;
    NLP.setup();
    double x0[NX] = { 8., -7. };
    NLP.solve( x0 );
    std::cout << NLP.solution();
    check( NLP.get_status() == mc::NLPSLV_TORCH::SUCCESSFUL, status( NLP ) );
    check( near( NLP.solution().x[0], 3. ) && near( NLP.solution().x[1], -1. ) && near( NLP.solution().f[0], 0. ),
           "optimum (3, -1), value 0" );
    check( NLP.is_feasible( 1e-9 ), "within bounds" );

    // L-BFGS without line search (LBFGS_LSRCH empty): fixed steps of length LR
    std::cout << "Documented example, L-BFGS without line search\n";
    NLP.options.LBFGS_LSRCH = "";
    NLP.solve( x0 );
    check( NLP.get_status() == mc::NLPSLV_TORCH::SUCCESSFUL, status( NLP ) );
    check( near( NLP.solution().x[0], 3. ) && near( NLP.solution().x[1], -1. ), "optimum (3, -1)" );
  }

  // Bound-constrained quadratic with every optimizer and gradient method:
  // min (x0-3)^2 + 2(x1+1)^2 + x0*x1/2 on [-2,2]^2; the bound x0 <= 2 is active
  // and the optimum is (2, -1.25), value -0.125
  for( auto const& set : settings ){
    for( int gm = OPT::FSYM; gm <= OPT::FD; gm++ ){
      std::cout << "Quadratic with SOLVER = " << set.name << ", GRADMETH = " << gname[gm] << "\n";
      mc::FFGraph DAG;
      std::vector<mc::FFVar> X = DAG.add_vars( 2 );
      mc::NLPSLV_TORCH NLP;
      NLP.set_dag( &DAG );
      NLP.add_var( X[0], -2., 2. );
      NLP.add_var( X[1], -2., 2. );
      NLP.set_obj( mc::BASE_OPT::MIN, sqr(X[0]-3.) + 2.*sqr(X[1]+1.) + X[0]*X[1]/2. );
      NLP.options.SOLVER    = set.solver;
      NLP.options.GRADMETH  = (OPT::GRADIENT_STRATEGY)gm;
      NLP.options.LR        = set.lr;
      NLP.options.MAXITER   = set.maxiter;
      NLP.options.OPTIMTOL  = ( gm == OPT::FD? std::max( set.optimtol, 1e-6 ): set.optimtol );
      NLP.options.DISPLEVEL = 0;
      NLP.setup();
      double x0[2] = { -1., 1. };
      NLP.solve( x0 );
      auto const& sol = NLP.solution();
      check( NLP.get_status() == mc::NLPSLV_TORCH::SUCCESSFUL && near( sol.x[0], 2., set.tol )
             && near( sol.x[1], -1.25, set.tol ) && near( sol.f[0], -0.125, set.tol ) && NLP.is_feasible( 1e-12 ),
             "optimum (2, -1.25): (" + std::to_string( sol.x[0] ) + ", " + std::to_string( sol.x[1] ) + "), " + status( NLP ) );
    }
  }

  // Maximisation with a parameter: max -(x0-p)^2 - (x1-2p)^2 on [-2,2]^2,
  // optimum (p, 2p) clipped to the bounds
  {
    std::cout << "Maximisation with a parameter\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    mc::FFVar p( &DAG );
    mc::NLPSLV_TORCH NLP;
    NLP.set_dag( &DAG );
    NLP.add_par( p );
    NLP.add_var( X[0], -2., 2. );
    NLP.add_var( X[1], -2., 2. );
    NLP.set_obj( mc::BASE_OPT::MAX, -sqr(X[0]-p) - sqr(X[1]-2.*p) );
    NLP.options.OPTIMTOL  = 1e-8;
    NLP.options.DISPLEVEL = 0;
    for( int gm = OPT::FSYM; gm <= OPT::FD; gm++ ){
      NLP.options.GRADMETH = (OPT::GRADIENT_STRATEGY)gm;
      NLP.setup();
      for( double pv : { 0.5, 1.5 } ){
        double x0[2] = { 0., 0. };
        NLP.solve( x0, (double*)nullptr, (double*)nullptr, &pv );
        double const xs = std::min( pv, 2. ), ys = std::min( 2.*pv, 2. );
        auto const& sol = NLP.solution();
        check( NLP.get_status() == mc::NLPSLV_TORCH::SUCCESSFUL && near( sol.x[0], xs, 1e-6 ) && near( sol.x[1], ys, 1e-6 )
               && near( sol.f[0], -(xs-pv)*(xs-pv)-(ys-2.*pv)*(ys-2.*pv), 1e-6 ),
               std::string( gname[gm] ) + ", p = " + std::to_string( pv ) + ": (" + std::to_string( sol.x[0] ) + ", "
               + std::to_string( sol.x[1] ) + "), " + status( NLP ) );
      }
    }
    bool thrown = false;
    try{ double x0[2] = { 0., 0. }; NLP.solve( x0 ); }
    catch( mc::NLPSLV_TORCH::Exceptions const& ){ thrown = true; }
    check( thrown, "missing parameter values throw" );
  }

  // Rosenbrock from (-1.2, 1) with L-BFGS
  {
    std::cout << "Rosenbrock\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    mc::NLPSLV_TORCH NLP;
    NLP.set_dag( &DAG );
    NLP.add_var( X[0], -2., 2. );
    NLP.add_var( X[1], -2., 2. );
    NLP.set_obj( mc::BASE_OPT::MIN, 100.*sqr(X[1]-sqr(X[0])) + sqr(1.-X[0]) );
    NLP.options.OPTIMTOL  = 1e-8;
    NLP.options.MAXITER   = 500;
    NLP.options.DISPLEVEL = 0;
    NLP.setup();
    double x0[2] = { -1.2, 1. };
    NLP.solve( x0 );
    check( NLP.get_status() == mc::NLPSLV_TORCH::SUCCESSFUL && near( NLP.solution().x[0], 1., 1e-6 )
           && near( NLP.solution().x[1], 1., 1e-6 ), "optimum (1, 1), " + status( NLP ) );
  }

  // Start point outside the bounds, where the objective is undefined:
  // min x - log(x) on [0.5, 3], from x = -1; optimum x = 1
  for( auto const& set : settings ){
    std::cout << "Start point outside the bounds with SOLVER = " << set.name << "\n";
    mc::FFGraph DAG;
    mc::FFVar X( &DAG );
    mc::NLPSLV_TORCH NLP;
    NLP.set_dag( &DAG );
    NLP.add_var( X, 0.5, 3. );
    NLP.set_obj( mc::BASE_OPT::MIN, X - log(X) );
    NLP.options.SOLVER    = set.solver;
    NLP.options.LR        = ( set.solver == OPT::SGD? 0.5: set.lr );
    NLP.options.MAXITER   = set.maxiter;
    NLP.options.OPTIMTOL  = set.optimtol;
    NLP.options.DISPLEVEL = 0;
    NLP.setup();
    double x0 = -1.;
    NLP.solve( &x0 );
    check( NLP.get_status() == mc::NLPSLV_TORCH::SUCCESSFUL && near( NLP.solution().x[0], 1., set.tol )
           && NLP.is_feasible( 1e-12 ), "optimum x = 1: " + std::to_string( NLP.solution().x[0] ) + ", " + status( NLP ) );
  }

  // Lazy objective changes and model restore
  {
    std::cout << "Lazy objective\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    mc::NLPSLV_TORCH NLP;
    NLP.set_dag( &DAG );
    NLP.add_var( X[0], -2., 2. );
    NLP.add_var( X[1], -2., 2. );
    NLP.set_obj( mc::BASE_OPT::MIN, sqr(X[0]-1.)+sqr(X[1]-1.) );
    NLP.options.OPTIMTOL  = 1e-8;
    NLP.options.DISPLEVEL = 0;
    NLP.setup();
    double x0[2] = { 0., 0. };
    NLP.solve( x0 );
    check( near( NLP.solution().x[0], 1. ) && near( NLP.solution().x[1], 1. ), "optimum (1, 1)" );
    NLP.set_obj_lazy( mc::BASE_OPT::MAX, X[0]-X[1] );
    NLP.solve( x0 );
    check( near( NLP.solution().x[0], 2. ) && near( NLP.solution().x[1], -2. ) && near( NLP.solution().f[0], 4. ),
           "max x-y: (2, -2), value 4" );
    check( !NLP.add_ctr_lazy( mc::BASE_OPT::LE, X[0]+X[1]-1. ), "lazy constraint refused" );
    NLP.restore_model();
    NLP.solve( x0 );
    check( near( NLP.solution().x[0], 1. ) && near( NLP.solution().x[1], 1. ), "restored model: (1, 1)" );
  }

  // Exceptions: general constraints, solve before setup
  {
    std::cout << "Exceptions\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    mc::NLPSLV_TORCH NLP;
    NLP.set_dag( &DAG );
    NLP.add_var( X[0], -2., 2. );
    NLP.add_var( X[1], -2., 2. );
    NLP.set_obj( mc::BASE_OPT::MIN, sqr(X[0])+sqr(X[1]) );
    bool thrown = false;
    try{ double x0[2] = { 0., 0. }; NLP.solve( x0 ); }
    catch( mc::NLPSLV_TORCH::Exceptions& e ){ thrown = ( e.ierr() == mc::NLPSLV_TORCH::Exceptions::SETUP ); }
    check( thrown, "solve before setup throws SETUP" );
    NLP.add_ctr( mc::BASE_OPT::LE, X[0]+X[1]-1. );
    thrown = false;
    try{ NLP.setup(); }
    catch( mc::NLPSLV_TORCH::Exceptions& e ){ thrown = ( e.ierr() == mc::NLPSLV_TORCH::Exceptions::CONSTRAINED ); }
    check( thrown, "general constraint throws CONSTRAINED" );
  }

  // Feasibility problems: no objective, and FEASPB; a lazy objective on the model
  // without one.  With bounds only, the projection of the start point is feasible.
  {
    std::cout << "Feasibility\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    for( int feaspb = 0; feaspb < 2; feaspb++ ){
      mc::NLPSLV_TORCH NLP;
      NLP.set_dag( &DAG );
      NLP.add_var( X[0], -1., 1. );
      NLP.add_var( X[1],  0., 2. );
      if( feaspb ) NLP.set_obj( mc::BASE_OPT::MIN, sqr(X[0])+X[1] );
      NLP.options.FEASPB    = feaspb;
      NLP.options.DISPLEVEL = 0;
      NLP.setup();
      double x0[2] = { 3., -1. };
      NLP.solve( x0 );
      auto const& sol = NLP.solution();
      check( NLP.get_status() == mc::NLPSLV_TORCH::SUCCESSFUL && sol.x.size() == 2 && near( sol.x[0], 1. )
             && near( sol.x[1], 0. ) && ( !feaspb || near( sol.f[0], 1. ) ),
             std::string( feaspb? "FEASPB": "no objective" ) + ": start point projected onto the bounds, " + status( NLP ) );
      I Xbnd[2] = { I(-1.,1.), I(0.,2.) };
      NLP.options.MAXTHREAD = 4;
      NLP.solve( 8, Xbnd );
      check( NLP.get_status() == mc::NLPSLV_TORCH::SUCCESSFUL && NLP.is_feasible( 0. ),
             std::string( feaspb? "FEASPB": "no objective" ) + ", multistart on 4 threads: feasible point" );
      if( feaspb ) continue;
      NLP.set_obj_lazy( mc::BASE_OPT::MIN, sqr(X[0]-.5)+sqr(X[1]-3.) );
      NLP.solve( x0 );
      check( NLP.get_status() == mc::NLPSLV_TORCH::SUCCESSFUL && near( sol.x[0], .5 ) && near( sol.x[1], 2. )
             && near( sol.f[0], 1. ), "then a lazy objective: optimum (0.5, 2), " + status( NLP ) );
    }
  }

  // Iteration limit: reported as interrupted
  {
    std::cout << "Iteration limit\n";
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    mc::NLPSLV_TORCH NLP;
    NLP.set_dag( &DAG );
    NLP.add_var( X[0], -2., 2. );
    NLP.add_var( X[1], -2., 2. );
    NLP.set_obj( mc::BASE_OPT::MIN, 100.*sqr(X[1]-sqr(X[0])) + sqr(1.-X[0]) );
    NLP.options.MAXITER   = 2;
    NLP.options.DISPLEVEL = 0;
    NLP.setup();
    double x0[2] = { -1.2, 1. };
    int stat = NLP.solve( x0 );
    check( NLP.get_status() == mc::NLPSLV_TORCH::INTERRUPTED && stat == NLP.solution().stat,
           "MAXITER = 2 reported as interrupted: " + status( NLP ) );
  }

  // Gradient check and log file: GRADCHECK at a start point inside the bounds and on
  // a bound (one-sided differences), with the display appended to LOGFILE
  {
    std::cout << "Gradient check and log file\n";
    char const* LOG = "test_NLPSLV_TORCH.log";
    std::remove( LOG );
    mc::FFGraph DAG;
    std::vector<mc::FFVar> X = DAG.add_vars( 2 );
    mc::NLPSLV_TORCH NLP;
    NLP.set_dag( &DAG );
    NLP.add_var( X[0], 0.5, 3. );
    NLP.add_var( X[1], -2., 2. );
    NLP.set_obj( mc::BASE_OPT::MIN, X[0] - log(X[0]) + exp(X[0]*X[1]) + sqr(X[1]) );
    NLP.options.GRADCHECK = true;
    NLP.options.LOGFILE   = LOG;
    NLP.options.DISPLEVEL = 2;
    NLP.options.OPTIMTOL  = 1e-8;
    for( int gm = OPT::FSYM; gm <= OPT::FD; gm++ ){
      NLP.options.GRADMETH = (OPT::GRADIENT_STRATEGY)gm;
      NLP.setup();
      double x0[2] = { 0.5, 1. };  // x0 on its lower bound
      NLP.solve( x0 );
    }
    std::ifstream ifs( LOG );
    std::stringstream log; log << ifs.rdbuf();
    std::string const txt = log.str();
    auto count = [&]( std::string const& key ){
      size_t n = 0;
      for( size_t pos = txt.find( key ); pos != std::string::npos; pos = txt.find( key, pos+1 ) ) ++n;
      return n;
    };
    check( count( "GRADCHECK: OK" ) == 4 && count( "GRADCHECK: skipped" ) == 1 && count( "<-- CHECK" ) == 0,
           "GRADCHECK: 4 methods agree with finite differences, FD skipped" );
    check( count( "[LBFGS] iter" ) > 0 && count( "NLPSLV_TORCH: stat=0" ) == 5,
           "iterations and summaries written to " + std::string( LOG ) );
    std::remove( LOG );
  }

  // Multistart on a problem with several local minima, then a deep copy into
  // another DAG that outlives the source solver and its DAG
  {
    std::cout << "Multistart and deep copy\n";
    mc::NLPSLV_TORCH copy;
    mc::FFGraph DAG2;
    {
      auto DAG = std::make_unique<mc::FFGraph>();
      std::vector<mc::FFVar> X = DAG->add_vars( 2 );
      auto NLP = std::make_unique<mc::NLPSLV_TORCH>();
      NLP->set_dag( DAG.get() );
      NLP->add_var( X[0], -3., 3. );
      NLP->add_var( X[1], -3., 3. );
      // Six-hump camel: global minima -1.0316 at (0.0898,-0.7126) and (-0.0898,0.7126)
      NLP->set_obj( mc::BASE_OPT::MIN, (4.-2.1*sqr(X[0])+pow(X[0],4)/3.)*sqr(X[0])+X[0]*X[1]+(-4.+4.*sqr(X[1]))*sqr(X[1]) );
      NLP->options.OPTIMTOL  = 1e-8;
      NLP->options.DISPLEVEL = 0;
      NLP->options.MAXTHREAD = 4;
      NLP->setup();
      I Xbnd[2] = { I(-3.,3.), I(-3.,3.) };
      NLP->solve( 32, Xbnd, (double*)nullptr, (bool*)nullptr, true );
      check( NLP->get_status() == mc::NLPSLV_TORCH::SUCCESSFUL && near( NLP->solution().f[0], -1.0316284535, 1e-6 ),
             "global minimum -1.0316: " + std::to_string( NLP->solution().f[0] ) );
      // set_obj_lazy before the copy: the copy carries the recorded model too
      NLP->set_obj_lazy( mc::BASE_OPT::MAX, X[0]-X[1] );
      check( copy.deep_copy_from( *NLP, DAG2 ), "deep copy into another DAG" );
    }
    double x0[2] = { 0., 0. };
    copy.solve( x0 );
    check( copy.get_status() == mc::NLPSLV_TORCH::SUCCESSFUL && near( copy.solution().x[0], 3. )
           && near( copy.solution().x[1], -3. ), "copy, source destroyed: max x-y at (3, -3)" );
    copy.restore_model();
    double x1[2] = { 0.1, -0.5 };
    copy.solve( x1 );
    check( copy.get_status() == mc::NLPSLV_TORCH::SUCCESSFUL && near( copy.solution().f[0], -1.0316284535, 1e-6 ),
           "copy, restored model: local minimum -1.0316 from (0.1, -0.5)" );
    I Xbnd[2] = { I(-3.,3.), I(-3.,3.) };
    copy.solve( 16, Xbnd );
    check( near( copy.solution().f[0], -1.0316284535, 1e-6 ), "copy, multistart: global minimum -1.0316" );
  }

  std::cout << ( nfail? "FAILED: ": "PASSED" ) << ( nfail? std::to_string( nfail ): "" ) << std::endl;
  return nfail;
}
