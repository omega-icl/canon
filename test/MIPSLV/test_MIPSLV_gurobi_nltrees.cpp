// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Checks every nonlinear cut MIPSLV_GUROBI passes to Gurobi, against the real
// solver: the DAG inputs are fixed at a point, so each nonlinear constraint
// y = f(x) determines its output, and Gurobi's value of y must match the DAG's
// value of f(x).  Each function must be a single DAG operation kept as a
// nonlinear cut -- not pow(x,-1.5), say, which MC++ builds as 1/pow(x,1.5) and
// whose division PolImg relaxes with linear cuts.  Covers the expression trees of both Gurobi 13
// (addGenConstrNL) and Gurobi 14+ (addNLConstr), whichever is installed.
// Gurobi-specific: without CANON__USE_GUROBI (e.g. a HiGHS or CPLEX build),
// it compiles to an empty program that exits successfully.
#ifndef CANON__USE_GUROBI

int main()
{
  return 0;
}

#else

#include "mcboost.hpp"
typedef boost::numeric::interval_lib::save_state<boost::numeric::interval_lib::rounded_transc_opp<double>> T_boost_round;
typedef boost::numeric::interval_lib::checking_base<double> T_boost_check;
typedef boost::numeric::interval_lib::policies<T_boost_round,T_boost_check> T_boost_policy;
typedef boost::numeric::interval<double,T_boost_policy> I;
#include "mipslv_gurobi.hpp"
typedef mc::MIPSLV_GUROBI<I> MIP;
#include <cmath>
#include <set>

int main()
{
  mc::FFGraph DAG;
  std::vector<mc::FFVar> X = DAG.add_vars( 4 );
  std::vector<double> const x  = { 1.2, 0.3, 1.7, 0.9 };
  std::vector<I> const      IX = { I(1.,1.4), I(-.5,.5), I(1.,2.), I(.5,1.5) };
  mc::FFVar X023[3] = { X[0], X[2], X[3] };
  std::vector<mc::FFVar> F = { sqr(X[0]), sqrt(X[0]), exp(X[0]), log(X[0]), cos(X[0]), sin(X[0]),
    tan(X[0]), tanh(X[0]), pow(X[0],3), pow(X[0],2.5), pow(X[0],0.75), acos(X[1]), asin(X[1]),
    atan(X[2]), prod(3,X023) };
  char const* name[] = { "sqr", "sqrt", "exp", "log", "cos", "sin", "tan", "tanh", "ipow 3",
    "dpow 2.5", "dpow 0.75", "acos", "asin", "atan", "prod" };

  // Reference values f(x) from the DAG
  std::vector<double> f;
  DAG.eval( F, f, X, x );

  // Polyhedral image keeping every operation as a nonlinear cut
  mc::PolImg<I> Env;
  Env.options.ALLOW_NLIN = { mc::FFOp::SQR, mc::FFOp::SQRT, mc::FFOp::EXP, mc::FFOp::LOG, mc::FFOp::COS,
    mc::FFOp::SIN, mc::FFOp::TAN, mc::FFOp::TANH, mc::FFOp::IPOW, mc::FFOp::DPOW, mc::FFOp::ACOS,
    mc::FFOp::ASIN, mc::FFOp::ATAN, mc::FFOp::PROD };
  std::vector<mc::PolVar<I>> PX( X.size() ), PF( F.size() );
  for( unsigned i=0; i<X.size(); i++ ) PX[i].set( &Env, X[i], IX[i] );
  DAG.eval( F, PF, X, PX );
  Env.generate_cuts( PF );
  // Each function must be the output of a nonlinear cut, else Gurobi only sees a relaxation
  std::set<mc::PolVar<I>::t_idVar> nlout;
  for( auto const& c : Env.Cuts() )
    if( c->type() == mc::PolCut<I>::NLIN ) nlout.insert( c->var()[0].id() );
  unsigned nnlin = 0;
  for( unsigned k=0; k<F.size(); k++ ){
    if( nlout.count( PF[k].id() ) ){ ++nnlin; continue; }
    std::cout << "  " << name[k] << " is not the output of a nonlinear cut" << std::endl;
  }
  std::cout << nnlin << " of " << F.size() << " functions are nonlinear cuts" << std::endl;

  int nfail = 0;
  try{
    std::cout << "Gurobi " << mc::grb::library().release() << " (" << mc::grb::library().path << ")" << std::endl;
    MIP Model;
    Model.options.DISPLEVEL = 0;
    Model.set_cuts( &Env );
    for( unsigned i=0; i<X.size(); i++ )            // fix the inputs at x
      Model.add_constraint( PX[i], MIP::EQ, x[i] );
    Model.set_objective( PF[0], MIP::MIN );         // any objective: the point is unique
    Model.solve();

    if( Model.get_status() != MIP::OPTIMAL ){
      std::cout << "FAIL  status " << Model.get_status() << std::endl;
      return 1;
    }
    for( unsigned k=0; k<F.size(); k++ ){
      double const y = Model.get_variable( PF[k] );
      bool const ok = std::fabs( y - f[k] ) <= 1e-5 * ( 1. + std::fabs( f[k] ) );
      nfail += !ok;
      std::cout << ( ok? "  ok    ": "  FAIL  " ) << std::left << std::setw(10) << name[k]
                << std::scientific << std::setprecision(8) << "  Gurobi " << std::setw(16) << y
                << "  DAG " << f[k] << std::endl;
    }
  }
  catch( mc::GRBException const& e ){
    std::cerr << "GRBException - Error code: " << e.getErrorCode() << std::endl
              << e.getMessage() << std::endl;
    return 1;
  }
  catch( std::exception const& e ){
    std::cerr << e.what() << std::endl;
    return 1;
  }

  std::cout << ( nfail? "FAILED: ": "PASSED: " ) << F.size()-nfail << "/" << F.size() << std::endl;
  return nfail || nnlin != F.size();
}

#endif // CANON__USE_GUROBI
