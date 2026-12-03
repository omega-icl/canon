// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// The optimizers of extern/torch/torch_optim.hpp, ported from torch::optim for mc::NLPSLV_TORCH, against those of
// LibTorch: SGD, Adam, AdamW, Adagrad, RMSprop and LBFGS, with their options, on smooth test functions whose gradient
// is given -- as NLPSLV_TORCH gives it.  The iterates must agree to rounding over the whole run.
//
// Needs LibTorch (MC__USE_TORCH, i.e. CANON_WITH_TORCH=ON); exit code 77 (nothing to test) without it.
// Usage: check_TORCH_OPTIM

#include <cmath>
#include <cstdio>
#include <functional>
#include <iostream>
#include <string>
#include <vector>
#include "torch_optim.hpp"

#if !defined(MC__USE_TORCH)
int main()
{
  std::cout << "check_TORCH_OPTIM: LibTorch not compiled in (MC__USE_TORCH): nothing to compare with" << std::endl;
  return 77;
}
#else
#include <torch/torch.h>

namespace TO = mc::torch_optim;
typedef std::vector<double> Vec;
typedef std::function<double( Vec const&, Vec& )> Fun;

static int nfail = 0, ncheck = 0;
static void check( bool const ok, std::string const& what )
{
  std::cout << ( ok? "  ok     ": "  FAIL   " ) << what << std::endl;
  nfail += !ok; ++ncheck;
}

// Test functions with their gradients
static double rosenbrock( Vec const& x, Vec& g )
{
  std::size_t const n = x.size(); g.assign( n, 0. ); double f = 0.;
  for( std::size_t i=0; i+1<n; ++i ){
    double const a = x[i+1] - x[i]*x[i], b = 1. - x[i];
    f += 100.*a*a + b*b;
    g[i]   += -400.*x[i]*a - 2.*b;
    g[i+1] += 200.*a;
  }
  return f;
}
static double quadratic( Vec const& x, Vec& g )
{
  std::size_t const n = x.size(); g.assign( n, 0. ); double f = 0.;
  for( std::size_t i=0; i<n; ++i ){
    double const c = double( i+1 ), d = x[i] - 0.5*c;
    f += c*d*d + ( i? 0.3*d*( x[i-1] ): 0. );
    g[i] += 2.*c*d + ( i? 0.3*x[i-1]: 0. );
    if( i ) g[i-1] += 0.3*d;
  }
  return f;
}
static double sinexp( Vec const& x, Vec& g )
{
  std::size_t const n = x.size(); g.assign( n, 0. ); double f = 0.;
  for( std::size_t i=0; i<n; ++i ){
    double const e = std::exp( 0.1*x[i] );
    f += std::sin( x[i] ) + e + 0.05*x[i]*x[i];
    g[i] = std::cos( x[i] ) + 0.1*e + 0.1*x[i];
  }
  return f;
}

static double maxrel( Vec const& a, Vec const& b )
{
  double m = 0.;
  for( std::size_t i=0; i<a.size(); ++i )
    m = std::max( m, std::fabs( a[i] - b[i] ) / ( 1. + std::fabs( b[i] ) ) );
  return m;
}

static torch::Tensor tensor( Vec const& x )
{
  return torch::tensor( x, torch::TensorOptions().dtype( torch::kDouble ) ).clone().requires_grad_( true );
}
static Vec vec( torch::Tensor const& t )
{
  auto c = t.detach().contiguous();
  return Vec( c.data_ptr<double>(), c.data_ptr<double>() + c.numel() );
}

// Step-wise optimizer: nsteps steps from x0 with both implementations; largest relative difference of the iterates
static double compare_stepwise( TO::Stepwise& port, std::function<std::unique_ptr<torch::optim::Optimizer>( std::vector<torch::Tensor> )> make,
                                Fun const& f, Vec const& x0, int const nsteps, Vec& xend )
{
  Vec x = x0, g;
  torch::Tensor xt = tensor( x0 );
  auto opt = make( { xt } );
  double diff = 0.;
  for( int k=0; k<nsteps; ++k ){
    f( x, g );
    port.step( x, g );
    Vec gt; f( vec( xt ), gt );
    {
      torch::NoGradGuard ng;
      xt.mutable_grad() = torch::tensor( gt, torch::TensorOptions().dtype( torch::kDouble ) );
    }
    opt->step();
    opt->zero_grad();
    diff = std::max( diff, maxrel( x, vec( xt ) ) );
  }
  xend = x;
  return diff;
}

// LBFGS: nouter calls of step (max_iter iterations each) from x0 with both implementations
static double compare_lbfgs( TO::LBFGSOptions const& o, Fun const& f, Vec const& x0, int const nouter, Vec& xend,
                             int& evals_port, int& evals_torch )
{
  Vec x = x0;
  TO::LBFGS port( o );
  torch::Tensor xt = tensor( x0 );
  auto ot = torch::optim::LBFGSOptions( o.lr ).max_iter( o.max_iter ).tolerance_grad( o.tolerance_grad )
              .tolerance_change( o.tolerance_change ).history_size( o.history_size );
  if( o.max_eval ) ot.max_eval( *o.max_eval );
  if( o.line_search_fn ) ot.line_search_fn( *o.line_search_fn );
  torch::optim::LBFGS opt( { xt }, ot );
  evals_port = evals_torch = 0;
  auto closure = [&](){
    opt.zero_grad();
    Vec gt; double const ft = f( vec( xt ), gt );
    ++evals_torch;
    {
      torch::NoGradGuard ng;
      xt.mutable_grad() = torch::tensor( gt, torch::TensorOptions().dtype( torch::kDouble ) );
    }
    return torch::tensor( ft, torch::TensorOptions().dtype( torch::kDouble ) );
  };
  auto pclosure = [&]( Vec const& xx, Vec& g ){ ++evals_port; return f( xx, g ); };
  double diff = 0.;
  for( int k=0; k<nouter; ++k ){
    port.step( x, pclosure );
    opt.step( closure );
    diff = std::max( diff, maxrel( x, vec( xt ) ) );
  }
  xend = x;
  return diff;
}

int main()
{
  torch::set_num_threads( 1 );
  struct Problem { std::string name; Fun f; Vec x0; };
  std::vector<Problem> problems = {
    { "Rosenbrock (2)",  rosenbrock, { -1.2, 1. } },
    { "Rosenbrock (10)", rosenbrock, { -1.2, 1., -1.2, 1., -1.2, 1., -1.2, 1., -1.2, 1. } },
    { "quadratic (6)",   quadratic,  { 3., -2., 1., 0.5, -1., 2. } },
    { "sin+exp (5)",     sinexp,     { 1., 2., -3., 4., 0.5 } },
  };
  double const TOL = 1e-12;   // over the whole run
  double const TOLLBFGS = 1e-6;
  std::vector<double> lr = { 1e-3, 1e-2 };

  for( auto const& P : problems ){
    std::cout << P.name << std::endl;
    Vec xend; char buf[200];

    // SGD: plain, momentum with dampening, Nesterov, weight decay
    struct SGDcase { double mom, damp, wd; bool nest; };
    for( auto c : std::vector<SGDcase>{ {0,0,0,false}, {0.9,0.1,0,false}, {0.9,0,0,true}, {0.5,0,1e-2,false} } ){
      TO::SGDOptions o( 1e-3 ); o.momentum = c.mom; o.dampening = c.damp; o.weight_decay = c.wd; o.nesterov = c.nest;
      TO::SGD port( o );
      double const d = compare_stepwise( port, [&]( std::vector<torch::Tensor> p ){
          return std::make_unique<torch::optim::SGD>( p, torch::optim::SGDOptions( 1e-3 ).momentum( c.mom ).dampening( c.damp )
                                                      .weight_decay( c.wd ).nesterov( c.nest ) ); }, P.f, P.x0, 300, xend );
      std::snprintf( buf, sizeof buf, "SGD momentum %g dampening %g weight_decay %g nesterov %d: %.1e", c.mom, c.damp, c.wd, (int)c.nest, d );
      check( d <= TOL, buf );
    }
    // Adam and AdamW: default, AMSGrad, weight decay
    struct Adamcase { double lr, wd; bool ams; };
    for( bool decoupled : { false, true } )
      for( auto c : std::vector<Adamcase>{ {1e-2,0,false}, {1e-2,0,true}, {1e-3,1e-2,false}, {1e-2,0.1,true} } ){
        TO::AdamOptions o( c.lr ); o.weight_decay = c.wd; o.amsgrad = c.ams;
        TO::Adam port( o, decoupled );
        double const d = compare_stepwise( port, [&]( std::vector<torch::Tensor> p ) -> std::unique_ptr<torch::optim::Optimizer> {
            if( decoupled ) return std::make_unique<torch::optim::AdamW>( p, torch::optim::AdamWOptions( c.lr ).weight_decay( c.wd ).amsgrad( c.ams ) );
            return std::make_unique<torch::optim::Adam>( p, torch::optim::AdamOptions( c.lr ).weight_decay( c.wd ).amsgrad( c.ams ) ); },
          P.f, P.x0, 300, xend );
        std::snprintf( buf, sizeof buf, "%s lr %g weight_decay %g amsgrad %d: %.1e", decoupled? "AdamW": "Adam", c.lr, c.wd, (int)c.ams, d );
        check( d <= TOL, buf );
      }
    // Adagrad: default, lr decay, initial accumulator, weight decay
    struct Adagradcase { double decay, init, wd; };
    for( auto c : std::vector<Adagradcase>{ {0,0,0}, {1e-2,0,0}, {0,0.1,0}, {1e-3,0.5,1e-2} } ){
      TO::AdagradOptions o( 0.1 ); o.lr_decay = c.decay; o.initial_accumulator_value = c.init; o.weight_decay = c.wd;
      TO::Adagrad port( o );
      double const d = compare_stepwise( port, [&]( std::vector<torch::Tensor> p ){
          return std::make_unique<torch::optim::Adagrad>( p, torch::optim::AdagradOptions( 0.1 ).lr_decay( c.decay )
                                                          .initial_accumulator_value( c.init ).weight_decay( c.wd ) ); }, P.f, P.x0, 300, xend );
      std::snprintf( buf, sizeof buf, "Adagrad lr_decay %g initial_accumulator %g weight_decay %g: %.1e", c.decay, c.init, c.wd, d );
      check( d <= TOL, buf );
    }
    // RMSprop: default, centered, momentum, both, weight decay
    struct RMScase { double mom, wd; bool cent; };
    for( auto c : std::vector<RMScase>{ {0,0,false}, {0,0,true}, {0.9,0,false}, {0.5,1e-2,true} } ){
      TO::RMSpropOptions o( 1e-3 ); o.momentum = c.mom; o.weight_decay = c.wd; o.centered = c.cent;
      TO::RMSprop port( o );
      double const d = compare_stepwise( port, [&]( std::vector<torch::Tensor> p ){
          return std::make_unique<torch::optim::RMSprop>( p, torch::optim::RMSpropOptions( 1e-3 ).momentum( c.mom )
                                                          .weight_decay( c.wd ).centered( c.cent ) ); }, P.f, P.x0, 300, xend );
      std::snprintf( buf, sizeof buf, "RMSprop momentum %g weight_decay %g centered %d: %.1e", c.mom, c.wd, (int)c.cent, d );
      check( d <= TOL, buf );
    }
    // LBFGS: as NLPSLV_TORCH calls it (max_iter 1, tolerances 0, strong Wolfe), PyTorch's defaults, fixed steps.
    // Equal numbers of evaluations, and iterates equal up to TOLLBFGS: LibTorch's dot products go through BLAS, which
    // sums in another order, and the line search amplifies those last-bit differences on Rosenbrock (10).
    {
      TO::LBFGSOptions o( 1. ); o.max_iter = 1; o.max_eval = 25; o.tolerance_grad = 0.; o.tolerance_change = 0.;
      o.history_size = 10; o.line_search_fn = "strong_wolfe";
      int ep, et;
      double const d = compare_lbfgs( o, P.f, P.x0, 40, xend, ep, et );
      std::snprintf( buf, sizeof buf, "LBFGS as NLPSLV_TORCH (strong Wolfe, max_iter 1, 40 steps): %.1e, %d / %d evaluations", d, ep, et );
      check( d <= TOLLBFGS && ep == et, buf );
    }
    {
      TO::LBFGSOptions o( 1. ); o.line_search_fn = "strong_wolfe";
      int ep, et;
      double const d = compare_lbfgs( o, P.f, P.x0, 3, xend, ep, et );
      std::snprintf( buf, sizeof buf, "LBFGS defaults with strong Wolfe (max_iter 20, 3 steps): %.1e, %d / %d evaluations", d, ep, et );
      check( d <= TOLLBFGS && ep == et, buf );
    }
    {
      TO::LBFGSOptions o( 1e-2 ); o.history_size = 5;
      int ep, et;
      double const d = compare_lbfgs( o, P.f, P.x0, 5, xend, ep, et );
      std::snprintf( buf, sizeof buf, "LBFGS fixed steps (lr 1e-2, history 5, 5 steps): %.1e, %d / %d evaluations", d, ep, et );
      check( d <= TOLLBFGS && ep == et, buf );
    }
  }
  std::cout << ( nfail? "FAILED: ": "PASSED: " ) << ncheck - nfail << " of " << ncheck << " checks" << std::endl;
  return nfail;
}
#endif
