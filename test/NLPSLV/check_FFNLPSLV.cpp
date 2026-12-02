// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

////////////////////////////////////////////////////////////////////////
// check_FFNLPSLV.cpp
//
// Tests for the first-order sensitivity analysis of nonlinear programs
// (mc::NLPSENS), the solution map of a parametric NLP (mc::NLPMAP) and
// the external DAG operation mc::FFNLPSLV and its derivative operations, with the
// local NLP solver (mc::NLPSLV: SNOPT, IPOPT, SLSQP) selected at run time:
//
//  - without a solver: KKT points given by hand, for the statuses of the
//    analysis (strict optimizer, degenerate, singular, not strict, not a
//    KKT point), the refinement, redundant constraints, fixed variables,
//    bounds given with the point, a copy of the analysis, the modes of
//    differentiation and of linear solve, and sparse models with up to
//    20000 variables;
//  - for every usable solver: solutions with known derivatives, a
//    nonlinear model against central differences, the solution map (cache,
//    failures, options, copy policies), the operations in a DAG (double,
//    forward and backward AD, symbolic derivatives, copies of the DAG,
//    refusals) and their evaluation from several threads;
//  - for every pair of usable solvers: an outer NLP whose objective and
//    constraint are results of the operation, with each derivative method
//    of the outer solver, and by multistart on several threads.
//
// Build flags (any subset):
//   -DCANON__USE_SNOPT  -DCANON__USE_IPOPT  -DCANON__USE_SLSQP
//   -DCANON__USE_SOBOL  (needed for the multistart searches)
// Eigen is needed (include directory only).
//
// Usage: check_FFNLPSLV [MA27|MA57|MA77|MA86|MA97|PARDISO|WSMP|MUMPS|PARDISOMKL|SPRAL]
// The argument sets IPOPT's linear solver (default: the class default, MA57).
// A solver that cannot run on this machine is skipped with a message.
// Returns the number of failed checks.
////////////////////////////////////////////////////////////////////////

#include <iostream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>
#include <cmath>
#include <cstring>
#include <thread>
#include <atomic>
#include <random>
#include <set>

#include "mctime.hpp"

#include "interval.hpp"
#include "ffnlpslv.hpp"

#include <Eigen/LU>
#include <Eigen/QR>

typedef mc::NLPSLV       NLP;
typedef NLP::SOLVER_TYPE NLPS;
typedef mc::NLPSENS      SENS;
typedef mc::NLPMAP       MAP;
typedef mc::FFVar        FFVar;
typedef mc::FFGraph      FFGraph;

static int nfail = 0;
[[maybe_unused]] static int ipopt_linmeth = -1;   // IPOPT linear solver from the command line (-1: class default)

static void check( bool ok, std::string const& what ){
  std::cout << ( ok? "  ok    ": "  FAIL  " ) << what << std::endl;
  nfail += !ok;
}
static bool near( double a, double b, double tol=1e-7 ){
  return std::fabs( a - b ) <= tol * ( 1. + std::fabs( b ) );
}
template <typename V>
static bool nearv( V const& a, std::vector<double> const& b, double tol=1e-7 ){
  if( (size_t)a.size() != b.size() ) return false;
  for( size_t i=0; i<b.size(); i++ ) if( !near( a[i], b[i], tol ) ) return false;
  return true;
}
// Column j and row i of a matrix
static std::vector<double> mcol( Eigen::MatrixXd const& M, size_t j ){
  std::vector<double> v( M.rows() );
  for( Eigen::Index i=0; i<M.rows(); i++ ) v[i] = M( i, j );
  return v;
}
static std::vector<double> mrow( Eigen::MatrixXd const& M, size_t i ){
  std::vector<double> v( M.cols() );
  for( Eigen::Index j=0; j<M.cols(); j++ ) v[j] = M( i, j );
  return v;
}
// Row k of the derivatives of a solution map with np parameters
static std::vector<double> row( std::vector<double> const& jac, size_t k, size_t np ){
  return std::vector<double>( jac.begin()+k*np, jac.begin()+(k+1)*np );
}
static std::string str( double v ){
  std::ostringstream o; o << std::setprecision(10) << v; return o.str();
}

// Whether calling f throws an exception EXC with error flag t
template <typename EXC, typename F>
static bool throws( int t, F&& f, bool disp=false ){
  try{ f(); }
  catch( EXC& e ){
    if( disp ) std::cout << "        " << e.what() << std::endl;
    return e.ierr() == t;
  }
  catch(...){}
  return false;
}

// Solver slv with tight tolerances and no display
static void configure( NLP& N, NLPS slv ){
  N.options.reset();
  N.options.SOLVER    = slv;
  N.options.DISPLEVEL = 0;
  N.options.OPTIMTOL  = N.options.FEASTOL = 1e-9;
#ifdef CANON__USE_IPOPT
  if( ipopt_linmeth >= 0 ) N.options.IPOPT.LINMETH = (mc::NLPSLV_IPOPT::Options::LINEAR_SOLVER)ipopt_linmeth;
#endif
}

// Whether solver slv may run in several threads at once: Ipopt older than 3.14 cannot with MUMPS
static bool parallel( NLPS slv ){
#ifdef CANON__USE_IPOPT
  if( slv == NLP::IPOPT && ipopt_linmeth == mc::NLPSLV_IPOPT::Options::MUMPS ) return false;
#endif
  return true;
}

////////////////////////////////////////////////////////////////////////
// Models
////////////////////////////////////////////////////////////////////////

// max x1+x2  s.t.  x1 x2 <= c,  0 <= x1 <= 6,  0 <= x2 <= 4.   For 0 < c < 24 and from (5,1):
// x = (6, c/6),  f = 6+c/6,  uf = 1/6,  ux = (1-c/36, 0).   The point (sqrt(c),sqrt(c)) is a KKT
// point with uf = 1/(2 sqrt(c)) that is not a maximizer
static void model_prod( mc::BASE_NLP& N, FFGraph& DAG ){
  FFVar X1( &DAG ), X2( &DAG ), C( &DAG );
  N.set_dag( &DAG );
  N.add_par( C );
  N.add_var( X1, 0., 6. );
  N.add_var( X2, 0., 4. );
  N.set_obj( mc::BASE_OPT::MAX, X1+X2 );
  N.add_ctr( mc::BASE_OPT::LE, X1*X2-C );
}
static std::vector<double> const x0_prod = { 5., 1. };

// min (x-p)^2/2  s.t.  0 <= x <= 1:   x = p for 0 < p < 1 (dx/dp = 1), x = 1 with ux = 1-p for
// p > 1, x = 0 with ux = -p for p < 0; degenerate at p = 0 and p = 1
static void model_proj( mc::BASE_NLP& N, FFGraph& DAG ){
  FFVar X( &DAG ), P( &DAG );
  N.set_dag( &DAG );
  N.add_par( P );
  N.add_var( X, 0., 1. );
  N.set_obj( mc::BASE_OPT::MIN, 0.5*sqr( X-P ) );
}

// min x1^2+x2^2  s.t.  x1+x2 = p1,  x1 >= p2.   For p2 > p1/2: x = (p2, p1-p2), f = p2^2+(p1-p2)^2,
// uf = (2(p1-p2), 4p2-2p1); otherwise x = (p1/2, p1/2), f = p1^2/2, uf = (p1, 0)
static void model_eqge( mc::BASE_NLP& N, FFGraph& DAG ){
  FFVar X1( &DAG ), X2( &DAG ), P1( &DAG ), P2( &DAG );
  N.set_dag( &DAG );
  N.add_par( P1 );
  N.add_par( P2 );
  N.add_var( X1 );
  N.add_var( X2 );
  N.set_obj( mc::BASE_OPT::MIN, sqr( X1 )+sqr( X2 ) );
  N.add_ctr( mc::BASE_OPT::EQ, X1+X2-P1 );
  N.add_ctr( mc::BASE_OPT::GE, X1-P2 );
}

// Nonlinear model in three variables and two parameters, with an inequality constraint, an
// equality constraint and a bound that are active at p = (1.2, 0.5), and an inactive constraint
static void model_nonlin( mc::BASE_NLP& N, FFGraph& DAG ){
  std::vector<FFVar> X = DAG.add_vars( 3 ), P = DAG.add_vars( 2 );
  N.set_dag( &DAG );
  N.add_par( P[0] );
  N.add_par( P[1] );
  N.add_var( X[0], -2., 2. );
  N.add_var( X[1], -2., 2. );
  N.add_var( X[2], -2., 0.3 );
  N.set_obj( mc::BASE_OPT::MIN, sqr( X[0]-P[0] )+exp( X[1] )+pow( X[2]-1., 4 )+P[1]*X[0]*X[2]+sqr( X[1] ) );
  N.add_ctr( mc::BASE_OPT::LE, sqr( X[0] )+sqr( X[1] )+sqr( X[2] )-1.3 );
  N.add_ctr( mc::BASE_OPT::EQ, X[0]+X[1]+P[0]*X[2]-1. );
  N.add_ctr( mc::BASE_OPT::GE, X[0]-X[1]+3. );
}

// min (x1-p1)^2+(x2-p2)^2  s.t.  x1+x2 <= 1,  -5 <= x <= 5.   For p1+p2 > 1:
// x = p-(p1+p2-1)/2 (1,1),  f = (p1+p2-1)^2/2
static void model_halfspace( mc::BASE_NLP& N, FFGraph& DAG ){
  FFVar X1( &DAG ), X2( &DAG ), P1( &DAG ), P2( &DAG );
  N.set_dag( &DAG );
  N.add_par( P1 );
  N.add_par( P2 );
  N.add_var( X1, -5., 5. );
  N.add_var( X2, -5., 5. );
  N.set_obj( mc::BASE_OPT::MIN, sqr( X1-P1 )+sqr( X2-P2 ) );
  N.add_ctr( mc::BASE_OPT::LE, X1+X2-1. );
}

// min x^2  s.t.  x >= p,  0 <= x <= 1:   x = p for 0 < p <= 1, infeasible for p > 1
static void model_infeas( mc::BASE_NLP& N, FFGraph& DAG ){
  FFVar X( &DAG ), P( &DAG );
  N.set_dag( &DAG );
  N.add_par( P );
  N.add_var( X, 0., 1. );
  N.set_obj( mc::BASE_OPT::MIN, sqr( X ) );
  N.add_ctr( mc::BASE_OPT::GE, X-P );
}

////////////////////////////////////////////////////////////////////////
// Sensitivity analysis at KKT points given by hand: no solver
////////////////////////////////////////////////////////////////////////
static void test_given(){
  std::cout << "\nNLPSENS at given KKT points\n";

  {
    FFGraph DAG;
    mc::BASE_NLP N;
    model_prod( N, DAG );
    SENS S;
    check( S.status() == SENS::ABORTED && S.analyze( nullptr, nullptr, nullptr, nullptr ) == SENS::ABORTED,
           "no analysis before setup" );
    check( S.setup( N ) && S.nx() == 2 && S.np() == 1 && S.ng() == 1, "setup: 2 variables, 1 parameter, 1 constraint" );

    double c = 4.;
    double x[2] = { 6., 4./6. }, ux[2] = { 8./9., 0. }, uf = 1./6.;
    SENS::STATUS st = S.analyze( &c, x, ux, &uf );
    check( st == SENS::SUCCESSFUL && S.actvar()[0] == SENS::UPPER && S.actvar()[1] == SENS::FREE && S.actctr()[0],
           "maximizer on a bound and a constraint: " + S.message() );
    check( st == SENS::SUCCESSFUL && nearv( mcol( S.dxdp(), 0 ), { 0., 1./6. } ) && near( S.dfdp()(0), 1./6. )
           && near( S.dufdp()(0,0), 0. ) && nearv( mcol( S.duxdp(), 0 ), { -1./36., 0. } ),
           "derivatives of the point, value and multipliers" );

    // Point and multipliers off by 1e-6, as from a solver
    double xs[2] = { 6.-2e-7, 4./6.+1e-6 }, uxs[2] = { 8./9.+1e-6, -1e-9 }, ufs = 1./6.-1e-6;
    st = S.analyze( &c, xs, uxs, &ufs );
    check( st == SENS::SUCCESSFUL && S.nrefine() >= 1 && S.residual() <= 1e-12 && nearv( S.x(), { 6., 4./6. }, 1e-13 )
           && near( S.f(), 6.+4./6., 1e-13 ) && near( S.uf()[0], 1./6., 1e-13 ) && nearv( S.ux(), { 8./9., 0. }, 1e-13 ),
           "inaccurate point refined to machine precision in " + std::to_string( S.nrefine() ) + " iteration(s)" );
    S.options.MAXREFINE = 0;
    st = S.analyze( &c, xs, uxs, &ufs );
    check( st == SENS::SUCCESSFUL && S.nrefine() == 0 && near( S.x()[1], 4./6.+1e-6, 1e-13 ) && near( S.dxdp()(1,0), 1./6., 1e-5 ),
           "no refinement with MAXREFINE = 0" );
    S.options.reset();

    // Constraint violated, and solution too far from a KKT point
    double xv[2] = { 6., 0.7 };
    st = S.analyze( &c, xv, ux, &uf );
    check( st == SENS::NOTKKT, "violated constraint: " + S.message() );
    double xf[2] = { 6., 0.66 };
    st = S.analyze( &c, xf, ux, &uf );
    check( st == SENS::NOTKKT, "inaccurate point: " + S.message() );

    // KKT point that is not a maximizer
    double xn[2] = { 2., 2. }, uxn[2] = { 0., 0. }, ufn = 0.5;
    st = S.analyze( &c, xn, uxn, &ufn );
    check( st == SENS::NOTSTRICT, "KKT point that is not a maximizer: " + S.message() );
    S.options.SOSC = false;
    check( S.analyze( &c, xn, uxn, &ufn ) == SENS::SUCCESSFUL && nearv( mcol( S.dxdp(), 0 ), { 0.25, 0.25 } ),
           "accepted without the second-order test" );
    S.options.reset();

    // Bounds given with the point: x2 <= 0.5 makes the constraint inactive at (6, 0.5)
    double xlow[2] = { 0., 0. }, xupp[2] = { 6., 0.5 };
    double xb[2] = { 6., 0.5 }, uxb[2] = { 1., 1. }, ufb = 0.;
    st = S.analyze( &c, xb, uxb, &ufb, xlow, xupp );
    check( st == SENS::SUCCESSFUL && S.actvar()[1] == SENS::UPPER && !S.actctr()[0] && near( S.dfdp()(0), 0. ),
           "bounds given with the point" );
  }

  {
    FFGraph DAG;
    mc::BASE_NLP N;
    model_proj( N, DAG );
    SENS S;
    S.setup( N );
    double p = 1., x = 1., ux = 0.;
    SENS::STATUS st = S.analyze( &p, &x, &ux, nullptr );
    check( st == SENS::DEGENERATE, "degenerate point: " + S.message() );
    // interior-point signature of the same point: slack and multiplier both small
    x = 1.-2e-5; ux = -2e-5;
    check( S.analyze( &p, &x, &ux, nullptr ) == SENS::DEGENERATE, "degenerate point from an interior-point solver" );
    // lower bound with the multiplier of an upper bound: not a minimizer
    p = 1.7; x = 0.; ux = -1.7;
    st = S.analyze( &p, &x, &ux, nullptr );
    check( st == SENS::NOTKKT, "multiplier of the wrong sign: " + S.message() );
    // nearly degenerate, but strictly complementary
    p = 1.001; x = 1.; ux = -1e-3;
    check( S.analyze( &p, &x, &ux, nullptr ) == SENS::SUCCESSFUL && near( S.dxdp()(0,0), 0. ) && near( S.duxdp()(0,0), -1. ),
           "small multiplier above MULTOL accepted" );
  }

  { // singular: dependent equality constraints, and singular Hessian
    FFGraph DAG;
    mc::BASE_NLP N;
    FFVar X1( &DAG ), X2( &DAG ), P( &DAG );
    N.set_dag( &DAG );
    N.add_par( P );
    N.add_var( X1 );
    N.add_var( X2 );
    N.set_obj( mc::BASE_OPT::MIN, sqr( X1 )+sqr( X2 ) );
    N.add_ctr( mc::BASE_OPT::EQ, X1+X2-P );
    N.add_ctr( mc::BASE_OPT::EQ, 2*X1+2*X2-2*P );
    SENS S;
    S.setup( N );
    double p = 2., x[2] = { 1., 1. }, ux[2] = { 0., 0. }, uf[2] = { 2., 0. };
    SENS::STATUS st = S.analyze( &p, x, ux, uf );
    check( st == SENS::SINGULAR, "dependent active constraints: " + S.message() );

    mc::BASE_NLP N2;
    N2.set_dag( &DAG );
    N2.add_par( P );
    N2.add_var( X1 );
    N2.add_var( X2 );
    N2.set_obj( mc::BASE_OPT::MIN, sqr( X1+X2-P ) );
    S.setup( N2 );
    st = S.analyze( &p, x, ux, nullptr );
    check( S.ng() == 0 && st == SENS::SINGULAR, "new setup, solution that is not isolated: " + S.message() );
  }

  { // redundant constraint ignored, fixed variable, and copy of the analysis
    SENS S2;
    {
      FFGraph DAG;
      mc::BASE_NLP N;
      FFVar X1( &DAG ), X2( &DAG ), P( &DAG );
      N.set_dag( &DAG );
      N.add_par( P );
      N.add_var( X1, -5., 5. );
      N.add_var( X2, 0.5, 0.5 );
      N.set_obj( mc::BASE_OPT::MIN, sqr( X1-P )+X2*X1 );
      N.add_ctr( mc::BASE_OPT::LE, X1-10. );
      N.add_ctr( mc::BASE_OPT::LE, X1-20., true );
      SENS S;
      S.setup( N );
      // x1 = p-1/4, f = 1/16+(p-1/4)/2, ux2 = x1
      double p = 1., x[2] = { 0.75, 0.5 }, ux[2] = { 0., 0. }, uf = 0.;
      SENS::STATUS st = S.analyze( &p, x, ux, &uf );
      check( S.ng() == 1 && st == SENS::SUCCESSFUL && S.actvar()[1] == SENS::FIXED && !S.actctr()[0],
             "redundant constraint ignored, fixed variable" );
      check( st == SENS::SUCCESSFUL && nearv( mcol( S.dxdp(), 0 ), { 1., 0. } ) && near( S.dfdp()(0), 0.5 )
             && near( S.ux()[1], 0.75 ) && near( S.duxdp()(1,0), 1. ), "derivatives with a fixed variable" );
      S.options.KKTTOL = 1e-3;
      S2.setup( S );
    }
    // model, DAG and source are gone
    double p = 2., x[2] = { 1.75, 0.5 }, ux[2] = { 0., 0. }, uf = 0.;
    check( S2.analyze( &p, x, ux, &uf ) == SENS::SUCCESSFUL && S2.options.KKTTOL == 1e-3 && near( S2.f(), 0.0625+0.875 )
           && near( S2.dfdp()(0), 0.5 ) && near( S2.duxdp()(1,0), 1. ), "copy of the analysis outlives its source" );
  }

  { // forward and adjoint solves, forward and backward differentiation of the model: same derivatives
    FFGraph DAG;
    mc::BASE_NLP N;
    model_eqge( N, DAG );
    double p[2] = { 2., 1.5 }, x[2] = { 1.5, 0.5 }, ux[2] = { 0., 0. }, uf[2] = { 1., 2. };
    bool ok = true;
    for( auto diff : { SENS::Options::FSYM, SENS::Options::BSYM, SENS::Options::DAUTO } )
      for( auto sens : { SENS::Options::FORWARD, SENS::Options::ADJOINT, SENS::Options::AUTO } ){
        SENS S;
        S.options.DIFFMETH = diff;
        S.options.SENSMETH = sens;
        S.setup( N );
        SENS::STATUS st = S.analyze( p, x, ux, uf );
        ok = ok && st == SENS::SUCCESSFUL && S.adjoint() == ( sens == SENS::Options::ADJOINT )
                && nearv( mrow( S.dxdp(), 0 ), { 0., 1. }, 1e-12 ) && nearv( mrow( S.dxdp(), 1 ), { 1., -1. }, 1e-12 )
                && nearv( mrow( S.dufdp(), 0 ), { 2., -2. }, 1e-12 ) && nearv( mrow( S.dufdp(), 1 ), { -2., 4. }, 1e-12 )
                && nearv( mcol( S.dfdp(), 0 ), { 1., 2. }, 1e-12 ) && S.rcond() > 1e-3 && S.rcond() <= 1.;
      }
    check( ok, "forward and adjoint solves, forward and backward differentiation of the model: same derivatives" );

    // x = p1 p2 + p3: 1 unknown, 3 parameters
    FFGraph DAG1;
    mc::BASE_NLP N1;
    FFVar X( &DAG1 ), P1( &DAG1 ), P2( &DAG1 ), P3( &DAG1 );
    N1.set_dag( &DAG1 );
    N1.add_par( P1 ); N1.add_par( P2 ); N1.add_par( P3 );
    N1.add_var( X, -5., 5. );
    N1.set_obj( mc::BASE_OPT::MIN, 0.5*sqr( X-P1*P2-P3 ) );
    SENS S;
    S.setup( N1 );
    double p1[3] = { 0.5, 3., -1. }, x1 = 0.5, ux1 = 0.;
    SENS::STATUS st = S.analyze( p1, &x1, &ux1, nullptr );
    check( st == SENS::SUCCESSFUL && S.adjoint() && nearv( mrow( S.dxdp(), 0 ), { 3., 0.5, 1. } ),
           "1 unknown, 3 parameters: adjoint solves by default" );
  }

  { // Second-order test without the reduced Hessian, against its eigenvalues:
    //   min sum_i h_i x_i^2/2 + p sum_i x_i  s.t.  A x = 0,  with x = 0 a KKT point at p = 0
    size_t const n = 300, m = 3;
    std::mt19937 gen( 7 );
    std::uniform_real_distribution<double> U( 0., 1. );
    Eigen::MatrixXd A( m, n );
    for( size_t k=0; k<m; k++ )
      for( size_t i=0; i<n; i++ ) A( k, i ) = ( U( gen ) < 0.03? U( gen )-0.5: 0. );
    size_t j0 = 0; // a variable in no constraint: h_j0 is an eigenvalue of the reduced Hessian
    while( A.col( j0 ).cwiseAbs().maxCoeff() > 0. ) ++j0;
    Eigen::FullPivLU<Eigen::MatrixXd> lu( A );
    Eigen::MatrixXd const ker = lu.kernel();
    Eigen::HouseholderQR<Eigen::MatrixXd> hq( ker );
    Eigen::MatrixXd const Z = hq.householderQ() * Eigen::MatrixXd::Identity( n, ker.cols() );

    struct Case{ double lo, hi, hj0; };
    unsigned nagree = 0, ntest = 0, nstrict = 0;
    for( Case const& cs : { Case{ 1, 100, 50 }, Case{ 1, 100, -50 }, Case{ 1, 100, -1 }, Case{ 1, 100, -1e-4 },
                            Case{ 1, 100, 1e-7 }, Case{ 1, 100, 1e-3 }, Case{ 1, 1e4, -3 }, Case{ 1, 1e4, -3000 },
                            Case{ 1, 1e4, 1e-5 }, Case{ 1e-3, 1e3, -30 }, Case{ 1e-3, 1e3, 1 } } ){
      std::vector<double> h( n );
      for( double& hi : h ) hi = cs.lo + ( cs.hi-cs.lo )*U( gen );
      h[j0] = cs.hj0;
      Eigen::MatrixXd const R = Z.transpose() * Eigen::Map<Eigen::VectorXd const>( h.data(), n ).asDiagonal() * Z;
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> const es( R, Eigen::EigenvaluesOnly );
      double const evmin = es.eigenvalues().minCoeff(), evmax = es.eigenvalues().maxCoeff();
      bool const strict = evmin > 1e-8 * std::max( 1., std::max( std::fabs( evmin ), std::fabs( evmax ) ) );
      nstrict += strict;

      FFGraph DAG;
      mc::BASE_NLP N;
      std::vector<FFVar> X = DAG.add_vars( n );
      FFVar P( &DAG ), obj = 0.;
      N.set_dag( &DAG );
      N.add_par( P );
      for( size_t i=0; i<n; i++ ){ N.add_var( X[i] ); obj += 0.5*h[i]*sqr( X[i] ) + P*X[i]; }
      N.set_obj( mc::BASE_OPT::MIN, obj );
      for( size_t k=0; k<m; k++ ){
        FFVar g = 0.;
        for( size_t i=0; i<n; i++ ) if( A( k, i ) != 0. ) g += A( k, i )*X[i];
        N.add_ctr( mc::BASE_OPT::EQ, g );
      }
      SENS S;
      S.setup( N );
      std::vector<double> x( n, 0. ), ux( n, 0. ), uf( m, 0. );
      double p = 0.;
      // more iterations than dimensions (exact), then fewer
      for( unsigned maxit : { 1000u, 100u, 20u } ){
        S.options.SOSCMAXIT = maxit;
        SENS::STATUS const st = S.analyze( &p, x.data(), ux.data(), uf.data() );
        nagree += ( strict? st == SENS::SUCCESSFUL: st == SENS::NOTSTRICT );
        ++ntest;
      }
    }
    check( nagree == ntest && nstrict == 3, "second-order test by Lanczos iterations against the eigenvalues of the reduced Hessian: "
           + std::to_string( nagree ) + " of " + std::to_string( ntest ) + " agree, with 1000, 100 and 20 iterations in "
           + std::to_string( ker.cols() ) + " dimensions" );
  }

  // Sparse model: min sum_i (x_i-a_i p)^2/2  s.t.  sum_i x_i = q,  a_i = i/n:
  // x_i = a_i p+(q-p sum a)/n,  uf = (q-p sum a)/n
  for( size_t n : { 300, 20000 } ){
    FFGraph DAG;
    mc::BASE_NLP N;
    std::vector<FFVar> X = DAG.add_vars( n );
    FFVar P( &DAG ), Q( &DAG ), obj = 0., sum = 0.;
    N.set_dag( &DAG );
    N.add_par( P );
    N.add_par( Q );
    double suma = 0.;
    for( size_t i=0; i<n; i++ ){
      N.add_var( X[i] );
      obj += 0.5*sqr( X[i]-(double)i/n*P );
      sum += X[i];
      suma += (double)i/n;
    }
    N.set_obj( mc::BASE_OPT::MIN, obj );
    N.add_ctr( mc::BASE_OPT::EQ, sum-Q );
    double const p[2] = { 2., 3. }, uf = ( p[1]-p[0]*suma )/n;
    std::vector<double> x( n ), ux( n, 0. );
    for( size_t i=0; i<n; i++ ) x[i] = (double)i/n*p[0]+uf;

    SENS S;
    double t0 = mc::userclock();
    bool const ok = S.setup( N );
    double t1 = mc::userclock();
    SENS::STATUS st = S.analyze( p, x.data(), ux.data(), &uf );
    double t2 = mc::userclock();
    bool good = ok && st == SENS::SUCCESSFUL && near( S.dufdp()(0,0), -suma/n ) && near( S.dufdp()(0,1), 1./n );
    for( size_t i=0; good && i<n; i++ )
      good = near( S.dxdp()(i,0), (double)i/n-suma/n, 1e-9 ) && near( S.dxdp()(i,1), 1./n, 1e-9 );
    std::ostringstream os;
    os << std::fixed << std::setprecision(2) << "sparse model with " << n << " variables: setup " << t1-t0
       << " s, analysis with second-order test " << t2-t1 << " s " << S.message();
    check( good, os.str() );
  }

  { // model without objective or variable
    FFGraph DAG;
    mc::BASE_NLP N;
    FFVar X( &DAG );
    N.set_dag( &DAG );
    N.add_var( X );
    SENS S;
    check( !S.setup( N ) && !S.issetup(), "model without objective refused" );
  }
}

////////////////////////////////////////////////////////////////////////
// Sensitivity analysis of the solutions of solver slv
////////////////////////////////////////////////////////////////////////
static void test_engine( NLPS slv ){
  std::cout << "\nNLPSENS with " << NLP::name( slv ) << "\n";

  {
    FFGraph DAG;
    NLP N;
    model_prod( N, DAG );
    configure( N, slv );
    N.setup();
    double c = 4.;
    N.solve( x0_prod.data(), nullptr, nullptr, &c );
    SENS S;
    S.setup( N );
    SENS::STATUS st = S.analyze( N.solution() );
    check( N.get_status() == NLP::SUCCESSFUL && st == SENS::SUCCESSFUL && nearv( S.x(), { 6., 4./6. }, 1e-12 )
           && near( S.f(), 6.+4./6., 1e-12 ) && near( S.uf()[0], 1./6., 1e-12 ) && nearv( S.ux(), { 8./9., 0. }, 1e-12 ),
           "max x1+x2 s.t. x1 x2 <= c: solution " + S.message() );
    check( st == SENS::SUCCESSFUL && nearv( mcol( S.dxdp(), 0 ), { 0., 1./6. } ) && near( S.dfdp()(0), 1./6. )
           && near( S.dufdp()(0,0), 0. ) && nearv( mcol( S.duxdp(), 0 ), { -1./36., 0. } ),
           "max x1+x2 s.t. x1 x2 <= c: derivatives" );
  }

  {
    FFGraph DAG;
    NLP N;
    model_proj( N, DAG );
    configure( N, slv );
    N.setup();
    SENS S;
    S.setup( N );
    double x0 = 0.5;
    bool ok = true;
    for( double p : { 0.4, 1.7, -0.3 } ){
      N.solve( &x0, nullptr, nullptr, &p );
      SENS::STATUS st = S.analyze( N.solution() );
      double const xs = std::min( std::max( p, 0. ), 1. ), dx = ( p > 0. && p < 1.? 1.: 0. );
      ok = ok && st == SENS::SUCCESSFUL && near( S.x()[0], xs, 1e-12 ) && near( S.dxdp()(0,0), dx )
              && near( S.ux()[0], xs-p, 1e-12 ) && near( S.duxdp()(0,0), dx-1. ) && near( S.dfdp()(0), p-xs );
    }
    check( ok, "projection on [0,1]: free, at the upper bound, at the lower bound" );
    double p = 1.;
    N.solve( &x0, nullptr, nullptr, &p );
    check( S.analyze( N.solution() ) == SENS::DEGENERATE, "projection on [0,1]: degenerate at p = 1" );

    // bounds given with the solve
    double xlow = 0.5, xupp = 1.; p = 0.4;
    N.solve( &xupp, &xlow, &xupp, &p );
    check( S.analyze( N.solution(), &xlow, &xupp ) == SENS::SUCCESSFUL && near( S.x()[0], 0.5 ) && near( S.ux()[0], 0.1 )
           && near( S.dxdp()(0,0), 0. ), "projection on [0.5,1], bounds given with the solve" );
  }

  {
    FFGraph DAG;
    NLP N;
    model_eqge( N, DAG );
    configure( N, slv );
    N.setup();
    SENS S;
    S.setup( N );
    double x0[2] = { 0., 0. }, p[2] = { 2., 1.5 };
    N.solve( x0, nullptr, nullptr, p );
    SENS::STATUS st = S.analyze( N.solution() );
    check( st == SENS::SUCCESSFUL && nearv( S.x(), { 1.5, 0.5 } ) && nearv( S.uf(), { 1., 2. } )
           && nearv( mrow( S.dxdp(), 0 ), { 0., 1. } ) && nearv( mrow( S.dxdp(), 1 ), { 1., -1. } ) && nearv( mcol( S.dfdp(), 0 ), { 1., 2. } )
           && nearv( mrow( S.dufdp(), 0 ), { 2., -2. } ) && nearv( mrow( S.dufdp(), 1 ), { -2., 4. } ),
           "equality and active inequality: solution and derivatives" );
    p[1] = 0.5;
    N.solve( x0, nullptr, nullptr, p );
    st = S.analyze( N.solution() );
    check( st == SENS::SUCCESSFUL && nearv( S.x(), { 1., 1. } ) && nearv( S.uf(), { 2., 0. } ) && !S.actctr()[1]
           && nearv( mrow( S.dxdp(), 0 ), { 0.5, 0. } ) && nearv( mcol( S.dfdp(), 0 ), { 2., 0. } ) && nearv( mrow( S.dufdp(), 0 ), { 1., 0. } )
           && nearv( mrow( S.dufdp(), 1 ), { 0., 0. } ), "equality and inactive inequality: solution and derivatives" );
  }
}

////////////////////////////////////////////////////////////////////////
// Solution map with solver slv
////////////////////////////////////////////////////////////////////////
static void test_map( NLPS slv ){
  std::cout << "\nNLPMAP with " << NLP::name( slv ) << "\n";

  { // values, derivatives and cache, with the solver and its DAG gone
    std::unique_ptr<MAP> M;
    {
      FFGraph DAG;
      NLP N;
      model_prod( N, DAG );
      configure( N, slv );
      N.setup();
      N.set_varini( x0_prod );
      M = std::make_unique<MAP>( &N, MAP::COPY );
    }
    check( M->np() == 1 && M->nx() == 2 && M->ng() == 1 && M->nout() == 6 && M->pos_x() == 1 && M->pos_uf() == 3
           && M->pos_ux( 1 ) == 5, "sizes and positions of the results" );
    double c = 4.;
    std::vector<double> val( 6 ), jac( 6 );
    M->eval( &c, val.data() );
    M->grad( &c, jac.data() );
    check( nearv( val, { 6.+4./6., 6., 4./6., 1./6., 8./9., 0. }, 1e-12 ), "values with a copy of the solver" );
    check( nearv( jac, { 1./6., 0., 1./6., 0., -1./36., 0. } ), "derivatives" );
    MAP::Stats st = M->stats();
    check( st.nsolve == 1 && st.nhit == 1 && st.ncopy == 1, "one solve for the values and the derivatives" );
    check( M->last() && M->last()->p[0] == 4. && M->last()->stat == NLP::SUCCESSFUL && M->last()->sens == SENS::SUCCESSFUL,
           "latest solution" );

    // central differences over c
    double const h = 1e-5;
    double cp = c+h, cm = c-h, err = 0.;
    std::vector<double> vp( 6 ), vm( 6 );
    M->eval( &cp, vp.data() );
    M->eval( &cm, vm.data() );
    for( size_t k=0; k<6; k++ ) err = std::max( err, std::fabs( ( vp[k]-vm[k] )/( 2*h )-jac[k] ) );
    check( err < 1e-8, "derivatives against central differences: largest difference " + str( err ) );

    M->model().options.CACHESIZE = 0;
    M->reset();
    M->eval( &c, val.data() );
    M->grad( &c, jac.data() );
    st = M->stats();
    check( st.nsolve == 2 && st.nhit == 0, "no cache: one solve each" );
    M->model().options.CACHESIZE = 2;
    M->reset();
    for( double ck : { 1., 2., 3., 1. } ) M->eval( &ck, val.data() );
    st = M->stats();
    check( st.nsolve == 4 && st.nhit == 0 && near( val[0], 6.+1./6. ), "cache of 2 solutions: oldest dropped" );

    // initial point given with the parameter values: the other local solution (c/4, 4)
    M->model().options.CACHESIZE = 16;
    M->reset();
    c = 5.;
    double const x0b[2] = { 1., 3.5 };
    M->eval( &c, val.data(), x0b );
    M->grad( &c, jac.data(), x0b );
    bool const other = nearv( val, { 4.+5./4., 5./4., 4., 1./4., 0., 1.-5./16. }, 1e-12 )
                    && nearv( jac, { 1./4., 1./4., 0., 0., 0., -1./16. } );
    M->eval( &c, val.data() );
    M->eval( &c, val.data(), x0b );
    st = M->stats();
    check( other && near( val[0], 4.+5./4. ) && st.nsolve == 2 && st.nhit == 2 && M->last()->x0.empty(),
           "initial point given with the parameter values: other local solution, kept apart in the cache" );
    check( throws<MAP::Exceptions>( MAP::Exceptions::UNDEF, [&](){ M->der( &c, 2, jac.data() ); }, true )
           && MAP::MAXORDER == 1 && M->nder( 0 ) == 6 && M->nder( 1 ) == 6 && M->nder( 2 ) == 6,
           "derivatives of order 2 refused" );
  }

  { // nonlinear model against central differences
    FFGraph DAG;
    NLP N;
    model_nonlin( N, DAG );
    configure( N, slv );
    N.setup();
    MAP M( &N );
    double p[2] = { 1.2, 0.5 };
    std::shared_ptr<MAP::Result const> r = M.solve( p );
    bool const ok = r->stat == NLP::SUCCESSFUL && r->sens == SENS::SUCCESSFUL;
    check( ok && r->val[M.pos_uf(0)] < -1e-3 && r->val[M.pos_uf(1)] != 0. && r->val[M.pos_uf(2)] == 0.
           && r->val[M.pos_ux(2)] < -1e-3 && near( r->val[M.pos_x(2)], 0.3, 1e-13 ),
           "nonlinear model: active inequality, equality and bound " + r->msg );
    double const h = 1e-5;
    double err = 0.;
    for( size_t i=0; ok && i<2; i++ ){
      double pp[2] = { p[0], p[1] }, pm[2] = { p[0], p[1] };
      pp[i] += h; pm[i] -= h;
      std::shared_ptr<MAP::Result const> rp = M.solve( pp ), rm = M.solve( pm );
      if( rp->val.empty() || rm->val.empty() ){ err = 1.; break; }
      for( size_t k=0; k<M.nout(); k++ )
        err = std::max( err, std::fabs( ( rp->val[k]-rm->val[k] )/( 2*h )-r->jac()[k*2+i] ) );
    }
    check( ok && err < 1e-8, "nonlinear model: derivatives of the " + std::to_string( M.nout() )
           + " results against central differences, largest difference " + str( err ) );
  }

  { // solver without solution, and solution without derivative
    FFGraph DAG;
    NLP N;
    model_infeas( N, DAG );
    configure( N, slv );
    N.setup();
    MAP M( &N );
    double p = 2., val[4], jac[4];
    std::shared_ptr<MAP::Result const> r = M.solve( &p );
    check( r->stat != NLP::SUCCESSFUL && r->val.empty() && r->jac().empty(), "infeasible NLP: " + r->msg );
    check( throws<MAP::Exceptions>( MAP::Exceptions::SOLVE, [&](){ M.eval( &p, val ); } ), "infeasible NLP: no values" );
    p = 0.5;
    M.eval( &p, val );
    M.grad( &p, jac );
    check( near( val[0], 0.25 ) && near( val[1], 0.5 ) && near( val[2], 1. ) && near( jac[0], 1. ) && near( jac[1], 1. )
           && near( jac[2], 2. ), "feasible NLP after the failure" );
    p = 0.;
    r = M.solve( &p );
    check( r->stat == NLP::SUCCESSFUL && r->sens == SENS::DEGENERATE && near( r->val[1], 0., 1e-4 ) && r->jac().empty(),
           "degenerate solution: values without derivatives" );
    M.eval( &p, val );
    check( throws<MAP::Exceptions>( MAP::Exceptions::SENS, [&](){ M.grad( &p, jac ); }, true ),
           "degenerate solution: derivatives refused" );
  }

  { // start point and warm start
    FFGraph DAG;
    NLP N;
    model_halfspace( N, DAG );
    configure( N, slv );
    N.setup();
    MAP M( &N );
    M.model().options.WARMSTART = true;
    bool ok = true;
    for( int k=0; k<=10; k++ ){
      double p[2] = { 1.+0.1*k, 0.5+0.05*k }, val[6];
      M.eval( p, val );
      double const s = ( p[0]+p[1]-1. )/2;
      ok = ok && near( val[0], 2*s*s ) && near( val[1], p[0]-s ) && near( val[2], p[1]-s );
    }
    check( ok, "path of parameter values with warm start" );
  }

  { // multistart search: the default start point may lead to the KKT point (sqrt(c),sqrt(c))
    FFGraph DAG;
    NLP N;
    model_prod( N, DAG );
    configure( N, slv );
    N.options.MAXTHREAD = 2;
    N.setup();
    MAP M( &N );
    M.model().options.NSAM = 8;
    double c = 4.;
    std::vector<double> val( 6 ), jac( 6 ), val2( 6 );
#ifdef CANON__USE_SOBOL
    M.eval( &c, val.data() );
    M.grad( &c, jac.data() );
    check( nearv( val, { 6.+4./6., 6., 4./6., 1./6., 8./9., 0. }, 1e-12 ) && nearv( jac, { 1./6., 0., 1./6., 0., -1./36., 0. } )
           && M.stats().nsolve == 1, "multistart search from 8 points: best local solution and its derivatives" );
    M.reset();
    M.eval( &c, val2.data() );
    check( val2 == val, "multistart search repeated: same result" );
#else
    check( throws<MAP::Exceptions>( MAP::Exceptions::UNDEF, [&](){ M.eval( &c, val.data() ); }, true ),
           "multistart search refused in a build without CANON__USE_SOBOL" );
    M.model().options.NSAM = 0;
    M.eval( &c, val.data(), x0_prod.data() );
    check( near( val[0], 6.+4./6. ), "usable after the refusal" );
#endif
  }

  { // copy policies
    FFGraph DAG;
    NLP N;
    model_proj( N, DAG );
    configure( N, slv );
    N.setup();
    double p = 1.7, val[3];
    {
      MAP M( &N, MAP::SHALLOW );
      M.eval( &p, val );
      check( near( val[1], 1. ) && N.get_status() == NLP::SUCCESSFUL && near( N.solution().x[0], 1., 1e-6 )
             && M.stats().ncopy == 0, "SHALLOW: the solver itself is used" );
    }
    p = 0.4;
    N.solve( nullptr, nullptr, nullptr, &p );
    check( N.get_status() == NLP::SUCCESSFUL && near( N.solution().x[0], 0.4, 1e-6 ), "SHALLOW: the solver outlives the map" );

    FFGraph DAG2;
    NLP* N2 = new NLP;
    model_proj( *N2, DAG2 );
    configure( *N2, slv );
    N2->setup();
    {
      MAP M( N2, MAP::TRANSFER );
      M.eval( &p, val );
      check( near( val[1], 0.4 ), "TRANSFER: the solver is deleted with the map" );
    }
  }

  { // refusals at construction
    FFGraph DAG;
    NLP N;
    model_proj( N, DAG );
    configure( N, slv );
    check( throws<MAP::Exceptions>( MAP::Exceptions::SETUP, [&](){ MAP M( &N ); }, true ), "solver that is not set up refused" );
    check( throws<MAP::Exceptions>( MAP::Exceptions::SETUP, [&](){ MAP M( nullptr ); } ), "no solver refused" );
    N.setup();
    check( !throws<MAP::Exceptions>( MAP::Exceptions::SETUP, [&](){ MAP M( &N ); } ), "accepted once set up" );

    FFGraph DAG0;
    NLP N0;
    FFVar X( &DAG0 );
    N0.set_dag( &DAG0 );
    N0.add_var( X, 0., 1. );
    N0.set_obj( mc::BASE_OPT::MIN, sqr( X-0.5 ) );
    configure( N0, slv );
    N0.setup();
    check( throws<MAP::Exceptions>( MAP::Exceptions::SETUP, [&](){ MAP M( &N0 ); }, true ), "model without parameter refused" );
  }
}

////////////////////////////////////////////////////////////////////////
// Operations in a DAG with solver slv
////////////////////////////////////////////////////////////////////////
static void test_dag( NLPS slv ){
  std::cout << "\nFFNLPSLV with " << NLP::name( slv ) << "\n";

  { // one parameter: F(q) = f*(q^2)-2q = 6+q^2/6-2q
    FFGraph OUT;
    FFVar Q( &OUT ), F, Y0;
    mc::FFNLPSLV Op;
    MAP* M = nullptr;
    {
      FFGraph DAG;
      NLP N;
      model_prod( N, DAG );
      configure( N, slv );
      N.setup();
      N.set_varini( x0_prod );
      std::vector<FFVar> Y = Op( { sqr( Q ) }, &N );
      M = &Op.map();
      check( Y.size() == 6 && M && M->nout() == 6, "operation defined: 6 results" );
      F = Y[0]-2*Q;
      Y0 = Y[0];
    }
    // the solver and its DAG are gone
    double q = 2., f = 0., d = 0.;
    OUT.eval( 1, &F, &f, 1, &Q, &q );
    check( near( f, 6.+4./6.-4., 1e-12 ), "value in double: " + str( f ) );

    FFVar const* dFf = OUT.FAD( 1, &F, 1, &Q );
    OUT.eval( 1, dFf, &d, 1, &Q, &q );
    bool ok = near( d, 4./6.-2. );
    FFVar const* dFb = OUT.BAD( 1, &F, 1, &Q );
    OUT.eval( 1, dFb, &d, 1, &Q, &q );
    ok = ok && near( d, 4./6.-2. );
    auto [rS,cS,vS] = OUT.SFAD( std::vector<FFVar>( 1, F ), std::vector<FFVar>( 1, Q ) );
    ok = ok && vS.size() == 1;
    if( ok ){ OUT.eval( 1, vS.data(), &d, 1, &Q, &q ); ok = near( d, 4./6.-2. ); }
    auto [rB,cB,vB] = OUT.SBAD( std::vector<FFVar>( 1, F ), std::vector<FFVar>( 1, Q ) );
    ok = ok && vB.size() == 1;
    if( ok ){ OUT.eval( 1, vB.data(), &d, 1, &Q, &q ); ok = near( d, 4./6.-2. ); }
    check( ok, "symbolic derivatives: forward, backward, sparse forward, sparse backward" );

    mc::FADType<double> fq = q, ff;
    fq.diff( 0, 1 );
    OUT.eval( 1, &F, &ff, 1, &Q, &fq );
    mc::BADType<double> bq = q, bf;
    OUT.eval( 1, &F, &bf, 1, &Q, &bq );
    bf.diff( 0, 1 );
    check( near( ff.val(), 6.+4./6.-4. ) && near( ff.d(0), 4./6.-2. ) && near( bf.val(), 6.+4./6.-4. ) && near( bq.d(0), 4./6.-2. ),
           "numerical AD: forward and backward" );
    MAP::Stats st = M->stats();
    check( st.nsolve == 1 && st.ncopy == 1, "one solve for all the evaluations at the same point ("
           + std::to_string( st.nhit ) + " from the cache)" );

    mc::FFDep dq, dF;
    dq.indep( 0 );
    OUT.eval( 1, &F, &dF, 1, &Q, &dq );
    check( dF.dep().size() == 1 && dF.dep().begin()->second == mc::FFDep::TYPE::N, "dependence: nonlinear in the operand" );

    mc::FFExpr eq( Q ), eF;
    OUT.eval( 1, &F, &eF, 1, &Q, &eq );
    check( eF.ostr().str().find( "NLPSLV[" ) != std::string::npos, "expression: " + eF.ostr().str() );

    // refusals: second order, bounds
    check( throws<MAP::Exceptions>( MAP::Exceptions::UNDEF, [&](){ FFVar const* d2 = OUT.FAD( 1, dFf, 1, &Q ); delete[] d2; }, true ),
           "second-order derivatives refused" );
    check( throws<MAP::Exceptions>( MAP::Exceptions::UNDEF,
           [&](){ mc::Interval iq( 1., 2. ), iF; OUT.eval( 1, &F, &iF, 1, &Q, &iq ); }, true ), "interval bounds refused" );
    q = 1.;
    OUT.eval( 1, &F, &f, 1, &Q, &q );
    OUT.eval( 1, dFf, &d, 1, &Q, &q );
    check( near( f, 6.+1./6.-2. ) && near( d, 1./3.-2. ), "DAG usable after the refusals" );

    // copy of the DAG: the operations share the solution map
    FFGraph OUT2;
    FFVar Q2, F2[3], Fsrc[3] = { F, dFf[0], Y0 };
    OUT2.insert( &OUT, 1, &Q, &Q2 );
    OUT2.insert( &OUT, 3, Fsrc, F2 );
    double v2[3];
    q = 3.;
    MAP::Stats st0 = M->stats();
    OUT2.eval( 2, F2, v2, 1, &Q2, &q );
    mc::FFNLPSLV const* op2 = dynamic_cast<mc::FFNLPSLV const*>( F2[2].opdef().first );
    check( near( v2[0], 6.+9./6.-6. ) && near( v2[1], 1.-2. ) && op2 && &op2->map() != M
           && M->stats().nsolve == st0.nsolve && op2->map().stats().nsolve == 1 && op2->map().stats().ncopy == 1
           && M->stats_all().nsolve == st0.nsolve+1 && Op.stats_all().nsolve == st0.nsolve+1,
           "copy of the DAG: a solver copy and solutions of its own" );
    delete[] dFf;
    delete[] dFb;
  }

  { // initial point as operands: (5,1) leads to (6, c/6) with f = 6+c/6, (1,3.5) to (c/4, 4) with f = 4+c/4
    FFGraph DAG;
    NLP N;
    model_prod( N, DAG );
    configure( N, slv );
    N.set_varini( x0_prod );
    N.setup();
    FFGraph OUT;
    FFVar Q( &OUT ), W( &OUT );
    mc::FFNLPSLV Op;
    // c = q, from the point (1+4w, 3.5-2.5w): (1, 3.5) at w = 0 and (5, 1) at w = 1
    FFVar F = Op( 0, { Q }, { 1.+4*W, 3.5-2.5*W }, &N );
    MAP* M = &Op.map();
    std::vector<FFVar> QW = { Q, W };
    std::vector<double> qw = { 5., 0. }, f( 1 ), d;
    OUT.eval( std::vector<FFVar>( 1, F ), f, QW, qw );
    bool ok = near( f[0], 4.+5./4. );
    qw[1] = 1.;
    OUT.eval( std::vector<FFVar>( 1, F ), f, QW, qw );
    check( ok && near( f[0], 6.+5./6. ) && M->stats().nsolve == 2, "initial point as operands: one local solution or the other" );

    // derivatives in the parameter value only
    auto [rS,cS,vS] = OUT.SFAD( std::vector<FFVar>( 1, F ), QW );
    auto [rB,cB,vB] = OUT.SBAD( std::vector<FFVar>( 1, F ), QW );
    ok = vS.size() == 1 && cS[0] == 0 && vB.size() == 1 && cB[0] == 0;
    if( ok ){
      d.resize( 1 );
      OUT.eval( vS, d, QW, qw );
      ok = near( d[0], 1./6. );
      OUT.eval( vB, d, QW, qw );
      ok = ok && near( d[0], 1./6. );
    }
    FFVar const* dFf = OUT.FAD( 1, &F, 2, QW.data() );
    FFVar const* dFb = OUT.BAD( 1, &F, 2, QW.data() );
    double dd[2];
    OUT.eval( 2, dFf, dd, 2, QW.data(), qw.data() );
    ok = ok && near( dd[0], 1./6. ) && dd[1] == 0.;
    OUT.eval( 2, dFb, dd, 2, QW.data(), qw.data() );
    ok = ok && near( dd[0], 1./6. ) && dd[1] == 0.;
    check( ok, "symbolic derivatives: in the parameter value only, none in the initial point" );

    std::vector<mc::FADType<double>> fqw( 2 ), ff( 1 );
    for( unsigned i=0; i<2; i++ ){ fqw[i] = qw[i]; fqw[i].diff( i, 2 ); }
    OUT.eval( std::vector<FFVar>( 1, F ), ff, QW, fqw );
    std::vector<mc::BADType<double>> bqw( 2 ), bf( 1 );
    for( unsigned i=0; i<2; i++ ) bqw[i] = qw[i];
    OUT.eval( std::vector<FFVar>( 1, F ), bf, QW, bqw );
    bf[0].diff( 0, 1 );
    check( near( ff[0].val(), 6.+5./6. ) && near( ff[0].d(0), 1./6. ) && ff[0].d(1) == 0.
           && near( bqw[0].d(0), 1./6. ) && bqw[1].d(0) == 0., "numerical AD: forward and backward" );

    std::vector<mc::FFDep> dqw( 2 ), dF( 1 );
    dqw[0].indep( 0 );
    dqw[1].indep( 1 );
    OUT.eval( std::vector<FFVar>( 1, F ), dF, QW, dqw );
    check( dF[0].dep().size() == 1 && dF[0].dep().begin()->first == 0, "dependence: on the parameter value only" );
    check( M->stats().nsolve == 2, "one solve for all the evaluations at the same point ("
           + std::to_string( M->stats().nhit ) + " from the cache)" );

    // operations and their orders
    mc::FFNLPSLV const* op0 = dynamic_cast<mc::FFNLPSLV const*>( F.opdef().first );
    mc::FFNLPSLV const* op1 = dynamic_cast<mc::FFNLPSLV const*>( dFf[0].opdef().first );
    check( op0 && op1 && op0->order() == 0 && op1->order() == 1 && &op0->map() == M && &op1->map() == M
           && op0->name().rfind( "NLPSLV[", 0 ) == 0 && op1->name().rfind( "D1NLPSLV[", 0 ) == 0
           && dFf[0].opdef().first == dFb[0].opdef().first,
           "operation of order 0 and its derivative of order 1, with the same solution map: " + ( op1? op1->name(): std::string() ) );
    check( throws<MAP::Exceptions>( MAP::Exceptions::UNDEF, [&](){ FFVar const* d2 = OUT.BAD( 1, dFf, 2, QW.data() ); delete[] d2; }, true ),
           "derivative of order 2 refused" );
    delete[] dFf;
    delete[] dFb;

    // constant initial point, and refusals
    mc::FFNLPSLV Op2;
    FFVar F2 = Op2( 0, { Q }, { 1., 3.5 }, &N );
    double q = 5., f2 = 0.;
    OUT.eval( 1, &F2, &f2, 1, &Q, &q );
    check( near( f2, 4.+5./4. ), "constant initial point" );
    check( throws<MAP::Exceptions>( MAP::Exceptions::SIZE, [&](){ mc::FFNLPSLV Op3; Op3( { Q }, { W }, &N ); }, true ),
           "initial point of the wrong size refused" );
  }

  { // two parameters as expressions of two variables: p = (q1+q2, q1 q2) at q = (1.5, 1)
    FFGraph DAG;
    NLP N;
    model_eqge( N, DAG );
    configure( N, slv );
    N.setup();
    FFGraph OUT;
    std::vector<FFVar> Q = OUT.add_vars( 2 );
    mc::FFNLPSLV Op;
    std::vector<FFVar> Y = Op( { Q[0]+Q[1], Q[0]*Q[1] }, &N );
    MAP* M = &Op.map();
    std::vector<FFVar> F = { Y[M->pos_f()], Y[M->pos_x(0)], Y[M->pos_x(1)], Y[M->pos_uf(1)] };
    std::vector<double> q = { 1.5, 1. }, f( 4 );
    OUT.eval( F, f, Q, q );
    check( nearv( f, { 3.25, 1.5, 1., 1. } ), "two operands: optimal value, point and multiplier" );

    // f = p2^2+(p1-p2)^2, x1 = p2, x2 = p1-p2, uf2 = 4p2-2p1
    std::vector<double> const dref = { 3., 3.5,  1., 1.5,  0., -0.5,  2., 4. };
    auto [rS,cS,vS] = OUT.SFAD( F, Q );
    std::vector<double> dS( vS.size() ), jac( 8, 0. );
    OUT.eval( vS, dS, Q, q );
    for( size_t k=0; k<vS.size(); k++ ) jac[rS[k]*2+cS[k]] = dS[k];
    auto [rB,cB,vB] = OUT.SBAD( F, Q );
    std::vector<double> dB( vB.size() ), jacB( 8, 0. );
    OUT.eval( vB, dB, Q, q );
    for( size_t k=0; k<vB.size(); k++ ) jacB[rB[k]*2+cB[k]] = dB[k];
    FFVar const* dFb = OUT.BAD( 4, F.data(), 2, Q.data() );
    std::vector<double> jacD( 8 );
    OUT.eval( 8, dFb, jacD.data(), 2, Q.data(), q.data() );
    delete[] dFb;
    check( nearv( jac, dref ) && nearv( jacB, dref ) && nearv( jacD, dref ),
           "two operands: symbolic derivatives through the operands, sparse forward, sparse backward and backward" );

    std::vector<mc::FADType<double>> fq( 2 ), ff( 4 );
    for( unsigned i=0; i<2; i++ ){ fq[i] = q[i]; fq[i].diff( i, 2 ); }
    OUT.eval( F, ff, Q, fq );
    bool ok = true;
    for( unsigned k=0; k<4; k++ ) for( unsigned i=0; i<2; i++ ) ok = ok && near( ff[k].d(i), dref[k*2+i] );
    std::vector<mc::BADType<double>> bq( 2 ), bf( 4 );
    for( unsigned i=0; i<2; i++ ) bq[i] = q[i];
    OUT.eval( F, bf, Q, bq );
    for( unsigned k=0; k<4; k++ ) bf[k].diff( k, 4 );
    for( unsigned k=0; k<4; k++ ) for( unsigned i=0; i<2; i++ ) ok = ok && near( bq[i].d(k), dref[k*2+i] );
    check( ok, "two operands: numerical AD, forward and backward" );

    check( throws<MAP::Exceptions>( MAP::Exceptions::SIZE, [&](){ mc::FFNLPSLV Op1; Op1( { Q[0] }, &N ); }, true ),
           "wrong number of operands refused" );
    NLP N0;
    FFGraph DAG0;
    model_eqge( N0, DAG0 );
    configure( N0, slv );
    check( throws<MAP::Exceptions>( MAP::Exceptions::SETUP, [&](){ mc::FFNLPSLV Op0; Op0( Q, &N0 ); } ),
           "solver that is not set up refused" );
  }

  { // model and operation in the same DAG, with the solver itself (SHALLOW); x* = min(max(2q,0),1)
    FFGraph DAG;
    NLP N;
    model_proj( N, DAG );
    configure( N, slv );
    N.setup();
    FFVar Q( &DAG );
    mc::FFNLPSLV Op;
    FFVar F = Op( 1, { 2*Q }, &N, mc::FFNLPSLV::SHALLOW ) + Q;
    FFVar const* dF = DAG.FAD( 1, &F, 1, &Q );
    double q = 0.3, f = 0., d = 0.;
    DAG.eval( 1, &F, &f, 1, &Q, &q );
    DAG.eval( 1, dF, &d, 1, &Q, &q );
    check( near( f, 0.9 ) && near( d, 3. ) && near( N.solution().x[0], 0.6, 1e-6 ), "model and operation in the same DAG, SHALLOW" );
    q = 0.8;
    DAG.eval( 1, &F, &f, 1, &Q, &q );
    DAG.eval( 1, dF, &d, 1, &Q, &q );
    check( near( f, 1.8 ) && near( d, 1. ), "other active set" );

    // degenerate point: value, no derivative; and the DAG stays usable
    q = 0.5;
    DAG.eval( 1, &F, &f, 1, &Q, &q );
    check( near( f, 1.5, 1e-4 ) && throws<MAP::Exceptions>( MAP::Exceptions::SENS, [&](){ DAG.eval( 1, dF, &d, 1, &Q, &q ); } ),
           "degenerate point: value, derivative refused" );
    mc::FADType<double> fq = q, ff;
    check( !throws<MAP::Exceptions>( MAP::Exceptions::SENS, [&](){ DAG.eval( 1, &F, &ff, 1, &Q, &fq ); } )
           && near( ff.val(), 1.5, 1e-4 ), "degenerate point: forward AD without direction is a value" );
    fq.diff( 0, 1 );
    check( throws<MAP::Exceptions>( MAP::Exceptions::SENS, [&](){ DAG.eval( 1, &F, &ff, 1, &Q, &fq ); } ),
           "degenerate point: forward AD refused" );
    q = 0.3;
    DAG.eval( 1, dF, &d, 1, &Q, &q );
    check( near( d, 3. ), "DAG usable after the refusals" );
    delete[] dF;
  }

  { // NLP model that holds the operation itself: y*(p) = argmin (y-x*(p))^2 = x*(p)
    FFGraph DAG;
    NLP N;
    model_proj( N, DAG );
    configure( N, slv );
    N.setup();
    FFGraph DAG2;
    FFVar Y( &DAG2 ), P( &DAG2 );
    mc::FFNLPSLV Op;
    NLP N2;
    N2.set_dag( &DAG2 );
    N2.add_par( P );
    N2.add_var( Y, -5., 5. );
    N2.set_obj( mc::BASE_OPT::MIN, sqr( Y-Op( 1, { P }, &N ) ) );
    configure( N2, slv );
    N2.setup();
    MAP M2( &N2 );
    double p = 0.4, val[3], jac[3];
    M2.eval( &p, val );
    M2.grad( &p, jac );
    check( near( val[1], 0.4 ) && near( jac[1], 1. ), "NLP model with the operation on its parameters: nested solution map" );

    // operand that depends on a variable: y*(p) = argmin (y-p)^2+x*(y) = p-1/2 for 1/2 < p < 3/2
    NLP N3;
    N3.set_dag( &DAG2 );
    N3.add_par( P );
    N3.add_var( Y, -5., 5. );
    N3.set_obj( mc::BASE_OPT::MIN, sqr( Y-P )+Op( 1, { Y }, &N ) );
    configure( N3, slv );
    N3.setup();
    p = 1.;
    double y0 = 0.3;
    N3.solve( &y0, nullptr, nullptr, &p );
    check( N3.get_status() == NLP::SUCCESSFUL && near( N3.solution().x[0], 0.5, 1e-6 )
           && throws<MAP::Exceptions>( MAP::Exceptions::UNDEF, [&](){ MAP M3( &N3 ); } ),
           "NLP model with the operation on its variables: solved, but refused as a solution map" );
  }

  { // solver without solution inside a DAG evaluation
    FFGraph DAG;
    NLP N;
    model_infeas( N, DAG );
    configure( N, slv );
    N.setup();
    FFGraph OUT;
    FFVar Q( &OUT );
    mc::FFNLPSLV Op;
    FFVar F = sqr( Op( 1, { Q }, &N ) );
    double q = 2., f = 0.;
    check( throws<MAP::Exceptions>( MAP::Exceptions::SOLVE, [&](){ OUT.eval( 1, &F, &f, 1, &Q, &q ); }, true ),
           "infeasible NLP in a DAG evaluation" );
    q = 0.5;
    OUT.eval( 1, &F, &f, 1, &Q, &q );
    check( near( f, 0.25 ), "DAG usable after the failure" );
  }
}

////////////////////////////////////////////////////////////////////////
// Directional derivatives and adjoints, home of the solver, with solver slv
////////////////////////////////////////////////////////////////////////

// Operations mc::FFNLPSLV in the subgraph of V: numbers of the Jacobian (order 1), directional
// derivative and adjoint operations
struct Kinds{ unsigned jac = 0, tan = 0, adj = 0, sol = 0; };
static Kinds kinds( FFGraph& G, std::vector<FFVar> const& V ){
  Kinds k;
  auto sg = G.subgraph( V.size(), V.data() );
  for( auto const* op : sg.l_op ){
    auto const* p = dynamic_cast<mc::FFNLPSLV const*>( op );
    if( !p ) continue;
    if( p->kind() == mc::FFNLPSLV::TANGENT ) k.tan++;
    else if( p->kind() == mc::FFNLPSLV::ADJOINT ) k.adj++;
    else if( p->order() == 1 ) k.jac++;
    else k.sol++;
  }
  return k;
}

static void test_hooks( NLPS slv ){
  std::cout << "\nFFNLPSLV tangents, adjoints and home with " << NLP::name( slv ) << "\n";

  // Projection on the half-space x1+x2 <= 1 of p = (q0+q2, q1*q2), outside of it: with s = p1+p2-1,
  // f* = s^2/2, x* = p-s/2*(1,1), uf = -s. Outer functions
  //   F0 = f*+q2*uf = s^2/2-q2*s,  F1 = x1*-x2* = q0+q2-q1*q2
  FFGraph DAG;
  NLP N;
  model_halfspace( N, DAG );
  configure( N, slv );
  N.setup();

  FFGraph OUT;
  std::vector<FFVar> Q = OUT.add_vars( 3 );
  mc::FFNLPSLV Op;
  bool nosolver = false;
  try{ Op.NLP(); }
  catch( std::runtime_error const& ){ nosolver = true; }
  check( nosolver, "no solver before the operation is defined" );
  std::vector<FFVar> Y = Op( { Q[0]+Q[2], Q[1]*Q[2] }, &N );
  std::vector<FFVar> F = { Y[0]+Q[2]*Y[3], Y[1]-Y[2] };
  check( &Op.NLP() != &N && !Op.NLP().options.TANGENT && !Op.NLP().options.ADJOINT,
         "NLP(): the copy of the solver held by the DAG, with the options of the solver" );

  auto ref = []( std::vector<double> const& q ){   // dF/dq, row-wise
    double const s = q[0]+q[2]+q[1]*q[2]-1.;
    std::vector<double> ds = { 1., q[2], 1.+q[1] };
    std::vector<double> J( 6 );
    for( int i=0; i<3; i++ ) J[i] = ( s-q[2] )*ds[i] - ( i == 2? s: 0. );
    J[3] = 1.; J[4] = -q[2]; J[5] = 1.-q[1];
    return J;
  };
  // Point number k, never seen before by the solution map
  auto qpt = []( unsigned k ){ return std::vector<double>{ 1.2+0.01*k, 0.8, 1.1 }; };
  unsigned kpt = 0;
  auto evalv = [&]( std::vector<FFVar> const& V, std::vector<double> const& q ){
    std::vector<double> v( V.size() );
    OUT.eval( V, v, Q, q );
    return v;
  };
  auto cols = []( std::vector<double> const& J, std::vector<unsigned> const& c ){
    std::vector<double> J2;
    for( unsigned r=0; r<2; r++ ) for( unsigned j : c ) J2.push_back( J[r*3+j] );
    return J2;
  };
  auto Ddir = []( std::vector<double> const& J, std::vector<double> const& d ){
    return std::vector<double>{ J[0]*d[0]+J[1]*d[1]+J[2]*d[2], J[3]*d[0]+J[4]*d[1]+J[5]*d[2] };
  };
  auto Dadj = []( std::vector<double> const& J, std::vector<double> const& w ){
    return std::vector<double>{ w[0]*J[0]+w[1]*J[3], w[0]*J[1]+w[1]*J[4], w[0]*J[2]+w[1]*J[5] };
  };

  // Without the options: the Jacobian operation
  {
    std::vector<FFVar> dF = OUT.FAD( F, Q );
    std::vector<double> q = qpt( kpt++ );
    Kinds k = kinds( OUT, dF );
    check( k.jac == 1 && k.tan == 0 && k.adj == 0 && nearv( evalv( dF, q ), ref( q ) ),
           "without TANGENT: forward differentiation by the Jacobian" );
    std::vector<FFVar> bF = OUT.BAD( F, Q );
    k = kinds( OUT, bF );
    check( k.jac == 1 && k.tan == 0 && k.adj == 0 && nearv( evalv( bF, q ), ref( q ) ),
           "without ADJOINT: backward differentiation by the Jacobian" );
  }

  // Directional derivatives: TANGENT set after the insertion, through NLP()
  Op.NLP().options.TANGENT = true;
  {
    std::vector<FFVar> Q01 = { Q[0], Q[1] };
    std::vector<FFVar> dF = OUT.FAD( F, Q01 );
    Kinds k = kinds( OUT, dF );
    std::vector<double> q = qpt( kpt++ );
    MAP::Stats st0 = Op.stats();
    std::vector<double> v = evalv( dF, q );
    MAP::Stats st1 = Op.stats();
    check( k.tan == 2 && k.jac == 0 && nearv( v, cols( ref( q ), { 0, 1 } ) ) && st1.ntan == st0.ntan+2
           && st1.nsolve == st0.nsolve+1 && Op.last() && !Op.last()->jac_ready(),
           "TANGENT, FAD in 2 independents: 2 directional derivatives, 2 linear solves, no Jacobian" );

    std::vector<FFVar> dF3 = OUT.FAD( F, Q );
    k = kinds( OUT, dF3 );
    q = qpt( kpt++ );
    check( k.jac == 1 && k.tan == 0 && nearv( evalv( dF3, q ), ref( q ) ) && Op.last()->jac_ready(),
           "TANGENT, FAD in 3 independents > min(np, nx+ng) = 2: the Jacobian" );

    std::vector<FFVar> D = { 0.3*Q[1], FFVar( -1. ), FFVar( 2. ) };
    std::vector<FFVar> dD = OUT.DFAD( F, Q, D );
    k = kinds( OUT, dD );
    q = qpt( kpt++ );
    st0 = Op.stats();
    v = evalv( dD, q );
    st1 = Op.stats();
    check( k.tan == 1 && k.jac == 0 && nearv( v, Ddir( ref( q ), { 0.3*q[1], -1., 2. } ) ) && st1.ntan == st0.ntan+1
           && !Op.last()->jac_ready(), "TANGENT, DFAD in 3 independents: 1 directional derivative" );

    auto [rS,cS,vS] = OUT.SFAD( F, Q01 );
    k = kinds( OUT, vS );
    q = qpt( kpt++ );
    std::vector<double> sv = evalv( vS, q ), J = ref( q );
    bool ok = k.tan == 2 && k.jac == 0;
    for( size_t e=0; e<vS.size(); e++ ) ok = ok && near( sv[e], J[rS[e]*3+cS[e]] );
    check( ok, "TANGENT, SFAD in 2 independents: 2 directional derivatives" );

    // second order through a directional derivative
    check( throws<MAP::Exceptions>( MAP::Exceptions::UNDEF, [&](){ OUT.FAD( dF, Q01 ); }, true ),
           "TANGENT: derivatives of a directional derivative refused" );

    // numerical forward AD: a directional derivative per direction, up to min(np, nx+ng)
    q = qpt( kpt++ );
    std::vector<mc::FADType<double>> fq( 3 ), fF( 2 );
    for( int i=0; i<3; i++ ){ fq[i] = q[i]; if( i < 2 ) fq[i].diff( i, 2 ); }
    st0 = Op.stats();
    OUT.eval( F, fF, Q, fq );
    st1 = Op.stats();
    J = cols( ref( q ), { 0, 1 } );
    check( near( fF[0].d(0), J[0] ) && near( fF[0].d(1), J[1] ) && near( fF[1].d(0), J[2] ) && near( fF[1].d(1), J[3] )
           && st1.ntan == st0.ntan+2 && !Op.last()->jac_ready(), "TANGENT, numerical FAD in 2 directions: 2 directional derivatives" );
  }

  // Adjoints: ADJOINT
  Op.NLP().options.TANGENT = false;
  Op.NLP().options.ADJOINT = true;
  {
    std::vector<FFVar> bF = OUT.BAD( F, Q );
    Kinds k = kinds( OUT, bF );
    std::vector<double> q = qpt( kpt++ );
    MAP::Stats st0 = Op.stats();
    std::vector<double> v = evalv( bF, q );
    MAP::Stats st1 = Op.stats();
    check( k.adj == 2 && k.jac == 0 && k.tan == 0 && nearv( v, ref( q ) ) && st1.nadj == st0.nadj+2
           && st1.nsolve == st0.nsolve+1 && !Op.last()->jac_ready(),
           "ADJOINT, BAD of 2 dependents: 2 adjoints, 2 transposed linear solves, no Jacobian" );

    auto [rS,cS,vS] = OUT.SBAD( F, Q );
    k = kinds( OUT, vS );
    q = qpt( kpt++ );
    std::vector<double> sv = evalv( vS, q ), J = ref( q );
    bool ok = k.adj == 2 && k.jac == 0;
    for( size_t e=0; e<vS.size(); e++ ) ok = ok && near( sv[e], J[rS[e]*3+cS[e]] );
    check( ok, "ADJOINT, SBAD of 2 dependents: 2 adjoints" );

    std::vector<FFVar> W = { FFVar( 0.5 ), Q[0] };
    std::vector<FFVar> wF = OUT.DBAD( F, W, Q );
    k = kinds( OUT, wF );
    q = qpt( kpt++ );
    st0 = Op.stats();
    v = evalv( wF, q );
    st1 = Op.stats();
    check( k.adj == 1 && k.jac == 0 && nearv( v, Dadj( ref( q ), { 0.5, q[0] } ) ) && st1.nadj == st0.nadj+1
           && !Op.last()->jac_ready(), "ADJOINT, DBAD: 1 adjoint" );

    std::vector<FFVar> F3 = { F[0], F[1], Y[4] };   // 3 dependents > min(np, nx+ng) = 2
    std::vector<FFVar> bF3 = OUT.BAD( F3, Q );
    k = kinds( OUT, bF3 );
    check( k.jac == 1 && k.adj == 0, "ADJOINT, BAD of 3 dependents: the Jacobian" );

    check( throws<MAP::Exceptions>( MAP::Exceptions::UNDEF, [&](){ OUT.BAD( bF, Q ); }, true ),
           "ADJOINT: derivatives of an adjoint refused" );
  }

  // Home: one solver copy per solver and DAG, whichever the operation
  {
    mc::FFNLPSLV Op2;
    FFVar G = Op2( 0, { Q[1], Q[0] }, &N );
    check( &Op2.NLP() == &Op.NLP() && &Op2.map() == &Op.map() && Op2.NLP().options.ADJOINT,
           "another operation on the same solver in the DAG: the same solver copy, options and solutions" );
    std::vector<double> q = qpt( kpt++ ), g( 1 );
    MAP::Stats st0 = Op.stats();
    evalv( F, q );
    std::vector<double> qq = { q[1]*q[2], q[0]+q[2], 0. };   // the same parameter values
    OUT.eval( 1, &G, g.data(), 3, Q.data(), qq.data() );
    check( Op.stats().nsolve == st0.nsolve+1 && Op.stats().nhit > st0.nhit, "the solutions are shared between the operations" );

    FFGraph DAG3;
    NLP N3;
    model_halfspace( N3, DAG3 );
    configure( N3, slv );
    N3.setup();
    mc::FFNLPSLV Op3;
    Op3( 0, { Q[0], Q[1] }, &N3 );
    check( &Op3.NLP() != &Op.NLP() && &Op3.map() != &Op.map() && !Op3.NLP().options.ADJOINT,
           "another solver: a home of its own" );

    size_t const uid = N.uid();
    N.setup();
    mc::FFNLPSLV Op4;
    Op4( 0, { Q[0], Q[1] }, &N );
    check( N.uid() != uid && &Op4.NLP() != &Op.NLP(), "the solver set up again: another home" );

    Op.NLP().options.NSAM = 0;
    Op.NLP().options.CACHESIZE = 4;
    check( Op.map().model().options.CACHESIZE == 4, "options of the solves changed after the insertion" );
  }

  // Copy of the DAG: a solver copy with the options at the copy, then options of its own
  {
    FFGraph OUT2;
    std::vector<FFVar> Q2( 3 ), F2( 2 ), Y2( 1 );
    OUT2.insert( &OUT, 3, Q.data(), Q2.data() );
    OUT2.insert( &OUT, 2, F.data(), F2.data() );
    OUT2.insert( &OUT, 1, &Y[0], Y2.data() );
    mc::FFNLPSLV const* op2 = dynamic_cast<mc::FFNLPSLV const*>( Y2[0].opdef().first );
    bool ok = op2 && &op2->NLP() != &Op.NLP() && op2->NLP().options.ADJOINT && !op2->NLP().options.TANGENT;
    op2->NLP().options.ADJOINT = false;
    ok = ok && Op.NLP().options.ADJOINT;
    std::vector<FFVar> bF2 = OUT2.BAD( F2, Q2 );
    Kinds k = kinds( OUT2, bF2 );
    std::vector<double> q = qpt( kpt++ ), v( 6 );
    OUT2.eval( bF2, v, Q2, q );
    check( ok && k.jac == 1 && k.adj == 0 && nearv( v, ref( q ) ), "copy of the DAG: a solver copy, with options of its own" );
  }
}

////////////////////////////////////////////////////////////////////////
// Options of the solver changed after the insertion, with solver slv
////////////////////////////////////////////////////////////////////////
static void test_options( NLPS slv ){
  std::cout << "\nFFNLPSLV: options of the solver changed after the insertion, with " << NLP::name( slv ) << "\n";

  NLP::Options a, b;
  b.DISPLEVEL = 3; b.TANGENT = true; b.ADJOINT = true; b.CACHESIZE = 4;
  bool ok = !( a == b ) && a.same_solution( b );
  b.OPTIMTOL = 1e-9;
  ok = ok && !a.same_solution( b );
  b = a; b.SENS.ACTTOL *= 2.;
  ok = ok && !a.same_solution( b );
  check( ok, "same_solution: display and operation options aside, any option counts" );

  FFGraph DAG;
  NLP N;
  model_halfspace( N, DAG );
  configure( N, slv );
  N.setup();
  FFGraph OUT;
  std::vector<FFVar> Q = OUT.add_vars( 2 );
  mc::FFNLPSLV Op;
  FFVar F = Op( 0, Q, &N );
  std::vector<double> q = { 1.2, 0.7 };
  double f = 0.;
  auto solves = [&](){ return Op.stats().nsolve; };
  OUT.eval( 1, &F, &f, 2, Q.data(), q.data() );
  double const f0 = f;
  size_t const n0 = solves();

  Op.NLP().options.DISPLEVEL = 0;
  Op.NLP().options.TANGENT   = !Op.NLP().options.TANGENT;
  Op.NLP().options.CACHESIZE = 8;
  OUT.eval( 1, &F, &f, 2, Q.data(), q.data() );
  check( solves() == n0 && f == f0, "display and operation options changed: the cached solution is reused" );

  double const tol = Op.NLP().options.OPTIMTOL;
  Op.NLP().options.OPTIMTOL = tol * 1e-2;
  OUT.eval( 1, &F, &f, 2, Q.data(), q.data() );
  check( solves() == n0+1 && near( f, f0 ) && Op.last() && Op.last()->opts->OPTIMTOL == tol * 1e-2,
         "tolerance changed: solved again, with the new tolerance" );

  Op.NLP().options.OPTIMTOL = tol;
  OUT.eval( 1, &F, &f, 2, Q.data(), q.data() );
  check( solves() == n0+1 && f == f0, "tolerance changed back: the first solution is reused" );

  // An option read at setup: the solves throw until a new setup
  NLP::Options::GRADIENT_STRATEGY const gm = Op.NLP().options.GRADMETH;
  Op.NLP().options.GRADMETH = ( gm == NLP::Options::FSYM? NLP::Options::BSYM: NLP::Options::FSYM );
  q[0] = 1.3;
  bool thrown = false;
  try{ OUT.eval( 1, &F, &f, 2, Q.data(), q.data() ); }
  catch( NLP::Exceptions const& e ){ thrown = ( e.ierr() == NLP::Exceptions::SETUP ); }
  catch( MAP::Exceptions const& e ){ thrown = true; std::cout << "        " << e.what() << std::endl; }
  Op.NLP().setup();
  OUT.eval( 1, &F, &f, 2, Q.data(), q.data() );
  double const s = q[0] + q[1] - 1.;
  check( thrown && near( f, s*s/2 ), "GRADMETH changed: refused until a new setup of NLP(), solved after it" );
}

////////////////////////////////////////////////////////////////////////
// Evaluation from several threads with solver slv
////////////////////////////////////////////////////////////////////////
static void test_threads( NLPS slv ){
  std::cout << "\nFFNLPSLV from several threads with " << NLP::name( slv ) << "\n";
  if( !parallel( slv ) ){
    std::cout << "        not run: MUMPS is not thread-safe in this Ipopt version\n";
    return;
  }

  // COPY, SHALLOW, and COPY with a multistart search in every evaluation
  for( int cfg=0; cfg<3; cfg++ ){
    int const policy = ( cfg == 1? mc::FFNLPSLV::SHALLOW: mc::FFNLPSLV::COPY );
    unsigned const nsam = ( cfg == 2? 4: 0 );
#ifndef CANON__USE_SOBOL
    if( nsam ) continue;
#endif
    FFGraph DAG;
    NLP N;
    model_halfspace( N, DAG );
    configure( N, slv );
    N.options.MAXTHREAD = 2;
    N.setup();
    FFGraph OUT;
    std::vector<FFVar> Q = OUT.add_vars( 2 );
    mc::FFNLPSLV Op;
    std::vector<FFVar> F( 3 );
    F[0] = Op( 0, Q, &N, policy );      // f = (q1+q2-1)^2/2
    Op.NLP().options.NSAM = nsam;
    FFVar const* dF = OUT.FAD( 1, F.data(), 2, Q.data() );
    F[1] = dF[0];
    F[2] = dF[1];
    delete[] dF;

    // One copy of the DAG per thread
    unsigned const nth = 4, npt = 25;
    std::vector<std::unique_ptr<FFGraph>> dags( nth );
    std::vector<std::vector<FFVar>> Qth( nth, std::vector<FFVar>( 2 ) ), Fth( nth, std::vector<FFVar>( 3 ) );
    for( unsigned t=0; t<nth; t++ ){
      dags[t] = std::make_unique<FFGraph>();
      dags[t]->insert( &OUT, 2, Q.data(), Qth[t].data() );
      dags[t]->insert( &OUT, 3, F.data(), Fth[t].data() );
    }
    std::atomic<int> nbad( 0 );
    std::vector<std::thread> threads;
    for( unsigned t=0; t<nth; t++ )
      threads.emplace_back( [&,t](){
        try{
          for( unsigned k=0; k<npt; k++ ){
            std::vector<double> q = { 1.+0.03*k+0.007*t, 0.6+0.02*k }, f( 3 );
            dags[t]->eval( Fth[t], f, Qth[t], q );
            double const s = q[0]+q[1]-1.;
            if( !near( f[0], s*s/2 ) || !near( f[1], s ) || !near( f[2], s ) ) ++nbad;
          }
        }
        catch(...){ nbad += 1000; }
      } );
    for( auto& th : threads ) th.join();
    // each copy of the DAG has a copy of the solver (COPY), or they share the solver (SHALLOW)
    std::set<MAP const*> maps;
    MAP::Stats st{ 0, 0, 0, 0, 0 };
    for( unsigned t=0; t<nth; t++ ){
      MAP const& m = static_cast<mc::FFNLPSLV const*>( Fth[t][0].opdef().first )->map();
      if( !maps.insert( &m ).second ) continue;
      st.nsolve += m.stats().nsolve;
      st.ncopy  += m.stats().ncopy;
    }
    bool const copy = ( policy == mc::FFNLPSLV::COPY );
    check( nbad == 0 && st.nsolve == nth*npt && Op.stats_all().nsolve == nth*npt && ( copy? maps.size() == nth && st.ncopy >= nth: maps.size() == 1 && st.ncopy == 0 ),
           std::string( copy? "COPY": "SHALLOW" ) + ( nsam? " with multistart search": "" ) + ": "
           + std::to_string( nth ) + " threads, "
           + std::to_string( st.nsolve ) + " solves, " + ( copy? "a solver copy per copy of the DAG": "one solver for all" ) );
  }
}

////////////////////////////////////////////////////////////////////////
// Outer NLP with solver outer, on the solution of an NLP with solver inner:
//   min (q1-1.5)^2+(q2-1)^2+f*(q)  s.t.  x1*(q) <= 0.7,  0 <= q <= 2,
// for the projection on the half-space x1+x2 <= 1.   Optimum 0.5675 at (1.075, 0.675)
////////////////////////////////////////////////////////////////////////
static void test_outer( NLPS outer, NLPS inner ){
  std::cout << "\nNLP with " << NLP::name( outer ) << " on the solution of an NLP with " << NLP::name( inner ) << "\n";

  FFGraph DAG;
  NLP N;
  model_halfspace( N, DAG );
  configure( N, inner );
  N.setup();

  static const char* gname[] = { "FSYM", "BSYM", "FAD", "BAD", "FD" };
  for( int gm = NLP::Options::FSYM; gm <= NLP::Options::FD; gm++ ){
    FFGraph OUT;
    std::vector<FFVar> Q = OUT.add_vars( 2 );
    mc::FFNLPSLV Op;
    std::vector<FFVar> Y = Op( Q, &N );
    NLP O;
    O.set_dag( &OUT );
    O.add_var( Q[0], 0., 2. );
    O.add_var( Q[1], 0., 2. );
    O.set_obj( mc::BASE_OPT::MIN, sqr( Q[0]-1.5 )+sqr( Q[1]-1. )+Y[0] );
    O.add_ctr( mc::BASE_OPT::LE, Y[1]-0.7 );
    configure( O, outer );
    O.options.GRADMETH = (NLP::Options::GRADIENT_STRATEGY)gm;
    O.setup();
    double q0[2] = { 1.5, 1.5 };
    O.solve( q0 );
    mc::SOLUTION_OPT const& sol = O.solution();
    double const tol = ( gm == NLP::Options::FD? 1e-4: 1e-6 );
    MAP::Stats st = Op.stats_all();   // the solves of the operations in the solver copies
    check( Op.stats().nsolve == 0 && O.get_status() == NLP::SUCCESSFUL && sol.x.size() == 2 && near( sol.x[0], 1.075, tol ) && near( sol.x[1], 0.675, tol )
           && near( sol.f[0], 0.5675, tol ), std::string( "derivatives by " ) + gname[gm] + ": " + std::to_string( st.nsolve )
           + " inner solves, " + std::to_string( st.nhit ) + " evaluations from the cache" );

#ifdef CANON__USE_SOBOL
    if( gm != NLP::Options::FSYM ) continue;
    if( !parallel( outer ) || !parallel( inner ) ){
      std::cout << "        multistart on several threads not run: MUMPS is not thread-safe in this Ipopt version\n";
      continue;
    }
    O.options.MAXTHREAD = 4;
    O.solve( 16 );
    mc::SOLUTION_OPT const& sol2 = O.solution();
    check( O.get_status() == NLP::SUCCESSFUL && sol2.x.size() == 2 && near( sol2.x[0], 1.075, tol ) && near( sol2.x[1], 0.675, tol ),
           "multistart from 16 points on 4 threads" );
#endif
  }

#ifdef CANON__USE_IPOPT
  if( outer == NLP::IPOPT ){
    FFGraph OUT;
    std::vector<FFVar> Q = OUT.add_vars( 2 );
    mc::FFNLPSLV Op;
    NLP O;
    O.set_dag( &OUT );
    O.add_var( Q[0], 0., 2. );
    O.add_var( Q[1], 0., 2. );
    O.set_obj( mc::BASE_OPT::MIN, sqr( Q[0]-1.5 )+sqr( Q[1]-1. )+Op( 0, Q, &N ) );
    configure( O, outer );
    O.options.IPOPT.HESSMETH = mc::NLPSLV_IPOPT::Options::EXACT;
    check( throws<MAP::Exceptions>( MAP::Exceptions::UNDEF, [&](){ O.setup(); }, true ), "exact Hessian in the outer NLP refused" );
  }
#endif
}

int main( int argc, char* argv[] )
{
  [[maybe_unused]] static const char* lname[] = { "MA27", "MA57", "MA77", "MA86", "MA97", "PARDISO", "WSMP", "MUMPS", "PARDISOMKL", "SPRAL" };
  if( argc > 1 ){
    for( int i=0; i<10; i++ ) if( !std::strcmp( argv[1], lname[i] ) ) ipopt_linmeth = i;
    if( ipopt_linmeth < 0 ){
      std::cerr << "Unknown IPOPT linear solver " << argv[1] << std::endl;
      return 1;
    }
  }

  std::cout << "NLP solvers:";
  for( int s = NLP::SNOPT; s <= NLP::TORCH; s++ )
    std::cout << "  " << NLP::name( (NLPS)s ) << ( NLP::available( (NLPS)s )? " [on]": " [off]" );
  std::cout << std::endl;

  // NLP solvers that return multipliers and run on this machine
  std::vector<NLPS> nlps;
  for( int s = NLP::SNOPT; s <= NLP::SLSQP; s++ ){
    NLPS const slv = (NLPS)s;
    if( !NLP::available( slv ) ) continue;
    FFGraph DAG;
    NLP N;
    model_halfspace( N, DAG );
    configure( N, slv );
    bool usable = false;
    try{
      double const p[2] = { 1., 1. };
      N.setup();
      N.solve( nullptr, nullptr, nullptr, p );
      usable = ( N.get_status() == NLP::SUCCESSFUL );
    }
    catch( NLP::Exceptions& e ){ std::cout << "        " << e.what() << std::endl; }
    if( usable ) nlps.push_back( slv );
    else std::cout << NLP::name( slv ) << ": SKIPPED, cannot solve a model on this machine"
                   << ( slv == NLP::IPOPT? " (linear solver not in this Ipopt build?)": "" ) << std::endl;
  }

  test_given();
  for( NLPS slv : nlps ){
    test_engine( slv );
    test_map( slv );
    test_dag( slv );
    test_hooks( slv );
    test_options( slv );
    test_threads( slv );
  }
  for( NLPS outer : nlps )
    for( NLPS inner : nlps ) test_outer( outer, inner );

  if( nlps.empty() ) std::cout << "\nNo usable NLP solver: only the tests at given KKT points were run\n";
  std::cout << "\n" << ( nfail? "FAILED: ": "PASSED: " ) << nfail << " failed check(s)" << std::endl;
  return nfail;
}
