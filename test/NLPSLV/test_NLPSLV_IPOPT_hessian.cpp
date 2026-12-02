// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Check of the exact Lagrangian Hessian in NLPSLV_IPOPT: eval_h against central
// finite differences of sigma*grad f + sum lambda_j grad g_j (eval_grad_f, eval_jac_g).
// With GRADMETH=FD, both the Hessian (second differences of the Lagrangian) and the
// reference (differences of finite-difference gradients) are approximations, hence a
// looser tolerance.
#define CANON__USE_SOBOL
#include <sstream>
#include <fstream>
#include <thread>
#include <random>
#include <boost/random/sobol.hpp>
#include <boost/random/uniform_01.hpp>
#include <boost/random/variate_generator.hpp>
#include "coin-or/IpTNLP.hpp"
#include "coin-or/IpIpoptApplication.hpp"
#include "mctime.hpp"
#include "ffdep.hpp"
#include "ffexpr.hpp"
#include "base_nlp.hpp"
#include "reader.hpp"
#include "interval.hpp"
#define private public      // test-only: drive the worker directly
#define protected public
#include "nlpslv_ipopt.hpp"
#undef private
#undef protected

static int nfail = 0;

// Dense gradient of the Lagrangian at x from the worker's first derivatives
static std::vector<double> gradL( mc::WORKER_IPOPT& w, int n, int m, int nj, double const* x,
                                  double sigma, std::vector<double> const& lam )
{
  std::vector<double> g( n ), jv( nj );
  std::vector<Ipopt::Index> ir( nj ), jc( nj );
  w.eval_grad_f( n, x, true, g.data() );
  for( auto& gi : g ) gi *= sigma;
  w.eval_jac_g( n, x, true, m, nj, ir.data(), jc.data(), nullptr );
  w.eval_jac_g( n, x, true, m, nj, nullptr, nullptr, jv.data() );
  for( int k=0; k<nj; k++ ) g[jc[k]] += lam[ir[k]] * jv[k];
  return g;
}

static void check( mc::NLPSLV_IPOPT& NLP, std::string const& name, double const* Pval=nullptr )
{
  NLP.options.DISPLEVEL = 0;
  NLP.options.HESSMETH  = mc::NLPSLV_IPOPT::Options::EXACT;
  NLP._resize_workers( 1 );
  NLP._set_worker( NLP._worker[0] );
  NLP._worker[0]->update( NLP._nX, nullptr, nullptr, NLP._nP, Pval );
  mc::WORKER_IPOPT& w = *NLP._worker[0];

  Ipopt::Index n, m, nj, nh; Ipopt::TNLP::IndexStyleEnum st;
  w.get_nlp_info( n, m, nj, nh, st );
  std::mt19937 rng( 7 );
  std::uniform_real_distribution<double> U( 0.2, 0.8 ), S( -1., 1. );
  std::vector<double> x( n ), lam( m );
  // inside the bounds, away from them: finite differences switch to one-sided
  // formulas next to a bound, which would make the reference (differences of
  // gradients at x +/- h) inconsistent for GRADMETH=FD
  for( int i=0; i<n; i++ ) x[i] = w.Xlow[i] + ( w.Xupp[i] - w.Xlow[i] ) * U( rng );
  for( auto& li : lam ) li = S( rng );
  double const sigma = 0.7;

  // Exact Hessian (lower triangle) -> dense symmetric
  std::vector<Ipopt::Index> ir( nh ), jc( nh );
  std::vector<double> hv( nh );
  w.eval_h( n, x.data(), true, sigma, m, lam.data(), true, nh, ir.data(), jc.data(), nullptr );
  bool ok = w.eval_h( n, x.data(), true, sigma, m, lam.data(), true, nh, nullptr, nullptr, hv.data() );
  std::vector<double> H( n*n, 0. );
  std::set<std::pair<int,int>> seen;
  bool lower = true, dup = false;
  for( int k=0; k<nh; k++ ){
    lower = lower && ir[k] >= jc[k];
    dup   = dup || !seen.insert( { std::max(ir[k],jc[k]), std::min(ir[k],jc[k]) } ).second;
    H[ir[k]*n+jc[k]] += hv[k];
    if( ir[k] != jc[k] ) H[jc[k]*n+ir[k]] += hv[k];
  }

  // Reference: central differences of the Lagrangian gradient
  double err = 0., scale = 0.;
  for( int j=0; j<n; j++ ){
    double const h = 1e-6;
    std::vector<double> xp( x ), xm( x );
    xp[j] += h; xm[j] -= h;
    auto gp = gradL( w, n, m, nj, xp.data(), sigma, lam );
    auto gm = gradL( w, n, m, nj, xm.data(), sigma, lam );
    for( int i=0; i<n; i++ ){
      double const ref = ( gp[i] - gm[i] ) / ( 2*h );
      err   = std::max( err, std::fabs( H[i*n+j] - ref ) );
      scale = std::max( scale, std::fabs( ref ) );
    }
  }
  double const tol = ( NLP.options.GRADMETH == mc::NLPSLV_IPOPT::Options::FD? 1e-4: 1e-6 );
  ok = ok && lower && !dup && err <= tol * ( 1. + scale );
  nfail += !ok;
  std::cout << ( ok? "  ok    ": "  FAIL  " ) << name << ": " << nh << " entries"
            << ( lower? "": ", NOT lower-triangular" ) << ( dup? ", DUPLICATES": "" )
            << ", max |H - FD| = " << err << std::endl;
}

int main()
{
  char const* gname[] = { "FSYM", "BSYM", "FAD", "BAD", "FD" };
  for( int gm = 0; gm < 5; gm++ ){
    auto G = (mc::NLPSLV_IPOPT::Options::GRADIENT_STRATEGY)gm;
    { // HS071
      mc::FFGraph DAG; auto X = DAG.add_vars( 4 );
      mc::NLPSLV_IPOPT NLP; NLP.set_dag( &DAG );
      for( auto const& xi : X ) NLP.add_var( xi, 1., 5. );
      NLP.set_obj( mc::BASE_OPT::MIN, X[0]*X[3]*(X[0]+X[1]+X[2])+X[2] );
      NLP.add_ctr( mc::BASE_OPT::GE, X[0]*X[1]*X[2]*X[3]-25. );
      NLP.add_ctr( mc::BASE_OPT::EQ, sqr(X[0])+sqr(X[1])+sqr(X[2])+sqr(X[3])-40. );
      NLP.options.GRADMETH = G; NLP.options.HESSMETH = mc::NLPSLV_IPOPT::Options::EXACT; NLP.setup();
      check( NLP, std::string(gname[gm]) + " HS071" );
    }
    { // variable absent from every function, then nonlinear ones
      mc::FFGraph DAG; auto X = DAG.add_vars( 4 );
      mc::NLPSLV_IPOPT NLP; NLP.set_dag( &DAG );
      for( auto const& xi : X ) NLP.add_var( xi, 0., 2. );
      NLP.set_obj( mc::BASE_OPT::MAX, exp(X[1])*X[2] - sqr(X[3]) );
      NLP.add_ctr( mc::BASE_OPT::LE, X[1]*X[2]*X[3] + X[3] - 2. );
      NLP.options.GRADMETH = G; NLP.options.HESSMETH = mc::NLPSLV_IPOPT::Options::EXACT; NLP.setup();
      check( NLP, std::string(gname[gm]) + " x0 absent, max" );
    }
    { // variables listed in reverse order of appearance, parameter
      mc::FFGraph DAG; auto X = DAG.add_vars( 3 ); mc::FFVar p( &DAG );
      mc::NLPSLV_IPOPT NLP; NLP.set_dag( &DAG ); NLP.add_par( p );
      NLP.add_var( X[2], 0., 2. ); NLP.add_var( X[1], 0., 2. ); NLP.add_var( X[0], 0., 2. );
      NLP.set_obj( mc::BASE_OPT::MIN, p*sqr(X[0]) + X[0]*X[1] + log(X[1]+X[2]) );
      NLP.add_ctr( mc::BASE_OPT::EQ, sqr(X[1]) - X[2]*X[0] + p );
      NLP.options.GRADMETH = G; NLP.options.HESSMETH = mc::NLPSLV_IPOPT::Options::EXACT; NLP.setup();
      double pv = 1.3;
      check( NLP, std::string(gname[gm]) + " reversed variables, parameter", &pv );
    }
    { // lazy objective on a model without one, then a lazy constraint
      mc::FFGraph DAG; auto X = DAG.add_vars( 3 );
      mc::NLPSLV_IPOPT NLP; NLP.set_dag( &DAG );
      for( auto const& xi : X ) NLP.add_var( xi, 0., 2. );
      NLP.add_ctr( mc::BASE_OPT::LE, sqr(X[0]) + X[1]*X[2] - 2. );
      NLP.options.GRADMETH = G; NLP.options.HESSMETH = mc::NLPSLV_IPOPT::Options::EXACT; NLP.setup();
      check( NLP, std::string(gname[gm]) + " no objective" );
      NLP.set_obj_lazy( mc::BASE_OPT::MIN, exp(X[0]*X[1]) + sqr(X[2]) );
      check( NLP, std::string(gname[gm]) + " lazy objective" );
      NLP.add_ctr_lazy( mc::BASE_OPT::GE, X[0]*X[2]*X[2] - 0.1 );
      check( NLP, std::string(gname[gm]) + " lazy objective + lazy constraint" );
    }
  }
  std::cout << ( nfail? "FAILED": "PASSED" ) << std::endl;
  return nfail;
}
