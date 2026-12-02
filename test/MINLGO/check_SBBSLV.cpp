// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Self-checking driver for mc::SBBSLV: global optimization of small box-constrained problems with
// interval bounds and point evaluations -- no MIP or NLP solver. Minimization and maximization,
// constraint, integer variable, infeasible problem, initial incumbent, one and several threads,
// strong branching, failed and aborted subproblems, node limit, unresolved nodes, best bound.
//
// Usage: check_SBBSLV
// Returns 0 if all checks pass, 1 otherwise.
#include <atomic>
#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>
#include "interval.hpp"
#include "sbbslv.hpp"

typedef mc::Interval I;
typedef mc::SBBSLV<I> SBB;

static unsigned nok = 0, nfail = 0;
#define SBBSLV_CHECK( cond, what ) \
  { if( cond ){ ++nok; } else { ++nfail; std::cout << "FAIL  " << what << std::endl; } }

// Problem: optimize f over a box, subject to g <= 0 if given; relaxation by interval evaluation of
// f and g over the node, point evaluation at the midpoint and the vertices of the node
class PROBLEM : public SBB
{
public:
  std::function<I( std::vector<I> const& )>           fI, gI;
  std::function<double( std::vector<double> const& )> fd, gd;
  std::vector<unsigned> typ;       // 1: integer variable
  int  fail_at  = 0;               // relaxation number that returns FAILURE (0: none)
  int  fatal_at = 0;               // relaxation number that returns FATAL (0: none)
  bool parallel = false;
  std::atomic<int>  nrelax{0};
  std::atomic<bool> nullctx{false};

  struct Ctx : WorkerContextBase {};
  std::unique_ptr<WorkerContextBase> make_worker_context() override
    { return std::unique_ptr<WorkerContextBase>( new Ctx ); }

  bool feasible( std::vector<double> const& p ) const
  {
    for( unsigned i=0; i<typ.size(); i++ )
      if( typ[i] && std::fabs( p[i] - std::round( p[i] ) ) > 1e-9 ) return false;
    return !gd || gd( p ) <= 1e-9;
  }

  STATUS subproblems( TASK const task, mc::SBBNode<I>* node, std::vector<double>& p, double& f,
                      double const& INC, WorkerContextBase* wctx, std::ostream& os ) override
  {
    bool const min = ( get_problem_type() == mc::BASE_OPT::MIN );
    if( parallel && !wctx ) nullctx = true;

    // Relaxation: lower bound of a minimization, upper bound of a maximization
    if( ( task == LOWERBD && min ) || ( task == UPPERBD && !min ) ){
      int const n = ++nrelax;
      if( fatal_at && n == fatal_at ) return FATAL;
      if( fail_at  && n == fail_at  ) return FAILURE;
      std::vector<I> P = node->P();
      for( unsigned i=0; i<typ.size(); i++ ){
        if( !typ[i] ) continue;
        double const l = std::ceil( mc::Op<I>::l(P[i]) ), u = std::floor( mc::Op<I>::u(P[i]) );
        if( l > u ) return INFEASIBLE;
        P[i] = I( l, u );
      }
      if( gI && mc::Op<I>::l( gI( P ) ) > 0. ) return INFEASIBLE;
      I const F = fI( P );
      f = min? mc::Op<I>::l( F ): mc::Op<I>::u( F );
      p.resize( P.size() );
      for( unsigned i=0; i<P.size(); i++ ){
        p[i] = mc::Op<I>::mid( P[i] );
        if( i < typ.size() && typ[i] ) p[i] = std::round( p[i] );
      }
      return NORMAL;
    }

    // Point evaluation: upper bound of a minimization, lower bound of a maximization -- the best
    // feasible point among the point of the relaxation and the vertices of the node
    if( task == UPPERBD || task == LOWERBD ){
      unsigned const n = node->P().size();
      std::vector<double> q = p, best;
      for( unsigned k=0; k<=(1u<<n); k++ ){
        for( unsigned i=0; k && i<n; i++ ){
          q[i] = ( (k-1)>>i & 1? mc::Op<I>::u( node->P(i) ): mc::Op<I>::l( node->P(i) ) );
          if( i < typ.size() && typ[i] ) q[i] = ( (k-1)>>i & 1? std::floor( q[i] ): std::ceil( q[i] ) );
        }
        if( !feasible( q ) ) continue;
        double const fq = fd( q );
        if( best.empty() || ( min? fq < f: fq > f ) ){ f = fq; best = q; }
      }
      if( best.empty() ) return FAILURE;
      p = best;
      return NORMAL;
    }

    // Feasibility test of the point of the relaxation
    if( task == FEASTEST ){
      if( !feasible( p ) ) return INFEASIBLE;
      f = fd( p );
      return NORMAL;
    }

    return NORMAL; // PREPROC, POSTPROC
  }
};

// Six-hump camel function: global minimum -1.0316284535 at +/-(0.0898, -0.7126)
template <typename U> U camel( std::vector<U> const& x )
{ return 4.*mc::sqr(x[0]) - 2.1*mc::pow(x[0],4) + mc::pow(x[0],6)/3. + x[0]*x[1] - 4.*mc::sqr(x[1]) + 4.*mc::pow(x[1],4); }
double camel_d( std::vector<double> const& x )
{ return 4.*x[0]*x[0] - 2.1*std::pow(x[0],4) + std::pow(x[0],6)/3. + x[0]*x[1] - 4.*x[1]*x[1] + 4.*std::pow(x[1],4); }

void set_camel( PROBLEM& S, double const sign=1. )
{
  S.fI = [=]( std::vector<I> const& x ){ return sign*camel<I>( x ); };
  S.fd = [=]( std::vector<double> const& x ){ return sign*camel_d( x ); };
  S.options.DISPLAY_LEVEL   = 0;
  S.options.STOPPING_ABSTOL = 1e-2;
  S.options.STOPPING_RELTOL = 1e-2;
}

int main()
{
  std::ostringstream nul;
  double const fstar = -1.0316284535, tol = 1e-2 + 1e-2*std::fabs( fstar );
  I P[2] = { I(-3.,3.), I(-2.,2.) };

  // 1. Minimization, serial
  unsigned nodes1 = 0;
  {
    PROBLEM S; set_camel( S );
    auto const st = S.solve( mc::BASE_OPT::MIN, 2, P, nullptr, nullptr, nullptr, std::set<unsigned>(), nul );
    auto const inc = S.get_incumbent_copy();
    double const bnd = S.get_best_bound();
    nodes1 = S.stats.node_tot;
    SBBSLV_CHECK( st == SBB::NORMAL && S.get_status() == SBB::NORMAL, "camel, min: status NORMAL" );
    SBBSLV_CHECK( inc.second.size() == 2 && std::fabs( camel_d( inc.second ) - inc.first ) < 1e-12, "camel, min: incumbent value is that of its point" );
    SBBSLV_CHECK( inc.first >= fstar - 1e-9 && inc.first <= fstar + tol, "camel, min: incumbent within tolerance of the optimum (" << inc.first << ")" );
    SBBSLV_CHECK( bnd <= fstar + 1e-9 && bnd <= inc.first && inc.first - bnd <= 1e-2 + 1e-2*std::fabs( inc.first ) + 1e-12, "camel, min: best bound below the optimum, gap within tolerance (" << bnd << ")" );
    SBBSLV_CHECK( S.unresolved_nodes() == 0 && nodes1 > 0 && S.stats.node_inc <= nodes1, "camel, min: node counts" );
  }

  // 2. Several threads, with and without lazy pruning; strong branching
  for( unsigned variant=0; variant<4; variant++ )
  {
    PROBLEM S; set_camel( S );
    S.options.MAX_THREADS = ( variant < 3? 3: 1 ); S.parallel = ( variant < 3 );
    S.options.PARALLEL_LAZY_PRUNE = ( variant != 1 );
    S.options.STRONG_BRANCHING_MAXDEPTH = ( variant >= 2? 3: 0 );
    std::string const name = ( variant == 0? "camel, 3 threads": variant == 1? "camel, 3 threads, no lazy pruning":
                               variant == 2? "camel, 3 threads, strong branching": "camel, strong branching" );
    auto const st = S.solve( mc::BASE_OPT::MIN, 2, P, nullptr, nullptr, nullptr, std::set<unsigned>(), nul );
    auto const inc = S.get_incumbent_copy();
    double const bnd = S.get_best_bound();
    SBBSLV_CHECK( st == SBB::NORMAL, name << ": status NORMAL" );
    SBBSLV_CHECK( inc.first >= fstar - 1e-9 && inc.first <= fstar + tol && bnd <= fstar + 1e-9
               && inc.first - bnd <= 1e-2 + 1e-2*std::fabs( inc.first ) + 1e-12, name << ": incumbent and bound (" << inc.first << ", " << bnd << ")" );
    if( S.parallel ) SBBSLV_CHECK( !S.nullctx, name << ": worker context passed to every subproblem" );
  }

  // 3. Maximization of the opposite function; initial incumbent
  {
    PROBLEM S; set_camel( S, -1. );
    auto const st = S.solve( mc::BASE_OPT::MAX, 2, P, nullptr, nullptr, nullptr, std::set<unsigned>(), nul );
    auto const inc = S.get_incumbent_copy();
    double const bnd = S.get_best_bound();
    SBBSLV_CHECK( st == SBB::NORMAL && inc.first <= -fstar + 1e-9 && inc.first >= -fstar - tol && bnd >= -fstar - 1e-9
               && bnd - inc.first <= 1e-2 + 1e-2*std::fabs( inc.first ) + 1e-12, "camel, max: incumbent and bound (" << inc.first << ", " << bnd << ")" );
  }
  {
    PROBLEM S; set_camel( S );
    double p0[2] = { 0.0898, -0.7126 }; double f0 = camel_d( { p0[0], p0[1] } );
    auto const st = S.solve( mc::BASE_OPT::MIN, 2, P, p0, &f0, nullptr, std::set<unsigned>(), nul );
    auto const inc = S.get_incumbent_copy();
    SBBSLV_CHECK( st == SBB::NORMAL && inc.first <= f0 + 1e-12 && S.get_best_bound() <= fstar + 1e-9, "camel, initial incumbent: kept or improved, bound valid" );
    SBBSLV_CHECK( S.stats.node_tot <= nodes1, "camel, initial incumbent: no more nodes than without (" << S.stats.node_tot << " vs " << nodes1 << ")" );
  }

  // 4. Constraint: min x+y s.t. x^2+y^2 >= 1 over [0,2]^2, optimum 1
  {
    PROBLEM S;
    S.fI = []( std::vector<I> const& x ){ return x[0]+x[1]; };
    S.fd = []( std::vector<double> const& x ){ return x[0]+x[1]; };
    S.gI = []( std::vector<I> const& x ){ return 1.-mc::sqr(x[0])-mc::sqr(x[1]); };
    S.gd = []( std::vector<double> const& x ){ return 1.-x[0]*x[0]-x[1]*x[1]; };
    S.options.DISPLAY_LEVEL = 0; S.options.STOPPING_ABSTOL = S.options.STOPPING_RELTOL = 1e-2;
    I Q[2] = { I(0.,2.), I(0.,2.) };
    auto const st = S.solve( mc::BASE_OPT::MIN, 2, Q, nullptr, nullptr, nullptr, std::set<unsigned>(), nul );
    auto const inc = S.get_incumbent_copy();
    SBBSLV_CHECK( st == SBB::NORMAL && inc.second.size() == 2 && S.feasible( inc.second ), "constrained: feasible incumbent" );
    SBBSLV_CHECK( inc.first >= 1.-1e-9 && inc.first <= 1.+2e-2+1e-9 && S.get_best_bound() <= 1.+1e-9, "constrained: incumbent and bound (" << inc.first << ", " << S.get_best_bound() << ")" );
  }

  // 5. Infeasible problem
  {
    PROBLEM S; set_camel( S );
    S.gI = []( std::vector<I> const& x ){ return mc::sqr(x[0])+mc::sqr(x[1])+1.; };
    S.gd = []( std::vector<double> const& x ){ return x[0]*x[0]+x[1]*x[1]+1.; };
    auto const st = S.solve( mc::BASE_OPT::MIN, 2, P, nullptr, nullptr, nullptr, std::set<unsigned>(), nul );
    SBBSLV_CHECK( st == SBB::INFEASIBLE && S.get_incumbent_copy().second.empty(), "infeasible: status INFEASIBLE, no incumbent" );
    SBBSLV_CHECK( !( S.get_best_bound() < 1e20 ), "infeasible: best bound +INF (" << S.get_best_bound() << ")" );
  }

  // 6. Integer variable: min (x-1.3)^2 + (y-0.4)^2, x integer, optimum 0.09 at (1, 0.4)
  for( unsigned nthr : { 1u, 2u } )
  {
    PROBLEM S;
    S.fI = []( std::vector<I> const& x ){ return mc::sqr(x[0]-1.3)+mc::sqr(x[1]-0.4); };
    S.fd = []( std::vector<double> const& x ){ return (x[0]-1.3)*(x[0]-1.3)+(x[1]-0.4)*(x[1]-0.4); };
    S.typ = { 1, 0 };
    S.options.DISPLAY_LEVEL = 0; S.options.STOPPING_ABSTOL = S.options.STOPPING_RELTOL = 1e-3;
    S.options.MAX_THREADS = nthr;
    unsigned const typ[2] = { 1, 0 };
    auto const st = S.solve( mc::BASE_OPT::MIN, 2, P, nullptr, nullptr, typ, std::set<unsigned>(), nul );
    auto const inc = S.get_incumbent_copy();
    SBBSLV_CHECK( st == SBB::NORMAL && inc.second.size() == 2 && inc.second[0] == 1., "integer: incumbent at x = 1" );
    SBBSLV_CHECK( inc.first >= 0.09-1e-9 && inc.first <= 0.09+2e-3 && S.get_best_bound() <= 0.09+1e-9, "integer: incumbent and bound (" << inc.first << ", " << S.get_best_bound() << ")" );
  }

  // 7. Variable excluded from branching: f does not depend on y
  {
    PROBLEM S;
    S.fI = []( std::vector<I> const& x ){ return mc::sqr(x[0]-0.5)+0.*x[1]; };
    S.fd = []( std::vector<double> const& x ){ return (x[0]-0.5)*(x[0]-0.5); };
    S.options.DISPLAY_LEVEL = 0; S.options.STOPPING_ABSTOL = S.options.STOPPING_RELTOL = 1e-4;
    auto const st = S.solve( mc::BASE_OPT::MIN, 2, P, nullptr, nullptr, nullptr, std::set<unsigned>( {1} ), nul );
    SBBSLV_CHECK( st == SBB::NORMAL && S.get_incumbent_copy().first <= 1e-4+1e-9 && S.get_best_bound() <= 1e-12, "excluded variable: solved by branching on the other" );
  }

  // 8. A relaxation that fails: the node keeps the bound of its parent and is branched
  for( unsigned nthr : { 1u, 2u } )
  {
    PROBLEM S; set_camel( S ); S.fail_at = 7; S.options.MAX_THREADS = nthr;
    auto const st = S.solve( mc::BASE_OPT::MIN, 2, P, nullptr, nullptr, nullptr, std::set<unsigned>(), nul );
    auto const inc = S.get_incumbent_copy();
    SBBSLV_CHECK( st == SBB::NORMAL && inc.first <= fstar + tol && S.get_best_bound() <= fstar + 1e-9, "failed relaxation: search completes, bound valid (" << inc.first << ", " << S.get_best_bound() << ")" );
  }

  // 9. A fatal subproblem: status FATAL, the node is kept and the bound still holds
  for( unsigned nthr : { 1u, 2u } )
  {
    PROBLEM S; set_camel( S ); S.fatal_at = 25; S.options.MAX_THREADS = nthr;
    auto const st = S.solve( mc::BASE_OPT::MIN, 2, P, nullptr, nullptr, nullptr, std::set<unsigned>(), nul );
    SBBSLV_CHECK( st == SBB::FATAL, "fatal subproblem: status FATAL" );
    SBBSLV_CHECK( S.get_best_bound() <= fstar + 1e-9, "fatal subproblem: best bound still below the optimum (" << S.get_best_bound() << ")" );
  }

  // 10. Node limit: interrupted, bound valid and below the incumbent
  {
    PROBLEM S; set_camel( S ); S.options.MAX_NODES = 15;
    auto const st = S.solve( mc::BASE_OPT::MIN, 2, P, nullptr, nullptr, nullptr, std::set<unsigned>(), nul );
    auto const inc = S.get_incumbent_copy();
    SBBSLV_CHECK( st == SBB::FAILURE, "node limit: status FAILURE" );
    SBBSLV_CHECK( S.get_best_bound() <= fstar + 1e-9 && ( inc.second.empty() || inc.first >= fstar - 1e-9 ), "node limit: bound and incumbent on either side of the optimum" );
  }

  // 11. Minimum branching width: unresolved nodes, whose bounds are kept
  {
    PROBLEM S; set_camel( S ); S.options.BRANCHING_MIN_RELDIAM = 0.2;
    S.options.STOPPING_ABSTOL = S.options.STOPPING_RELTOL = 1e-6;
    auto const st = S.solve( mc::BASE_OPT::MIN, 2, P, nullptr, nullptr, nullptr, std::set<unsigned>(), nul );
    auto const inc = S.get_incumbent_copy();
    SBBSLV_CHECK( st == SBB::FAILURE && S.unresolved_nodes() > 0, "minimum width: unresolved nodes, status FAILURE" );
    SBBSLV_CHECK( S.get_best_bound() <= fstar + 1e-9 && S.get_best_bound() < inc.first, "minimum width: best bound below the optimum and the incumbent (" << S.get_best_bound() << ")" );
  }

  std::cout << "check_SBBSLV: " << nok << " ok, " << nfail << " failed" << std::endl;
  return nfail? 1: 0;
}
