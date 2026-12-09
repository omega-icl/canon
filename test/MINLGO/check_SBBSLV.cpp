// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Self-checking driver for mc::SBBSLV: global optimization of small box-constrained problems with
// interval bounds and point evaluations -- no MIP or NLP solver. Minimization and maximization,
// constraint, integer variable, infeasible problem, initial incumbent, one and several threads,
// strong branching, failed and aborted subproblems, node limit, unresolved nodes, best bound;
// strong branching with bound reduction in the nodes, failed, fatal and tied children, candidate
// limit, incumbent and bounds of the children; branching on scores.
//
// Usage: check_SBBSLV
// Returns 0 if all checks pass, 1 otherwise.
#include <atomic>
#include <cmath>
#include <functional>
#include <iostream>
#include <mutex>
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

// Problem: minimize or maximize f over a box; relaxation by interval evaluation of f over the node,
// after a bound reduction of the node as in MINLGO, with scores and faults if given; the relaxations
// are logged with the bounds of the node before and after
class PROBE : public SBB
{
public:
  std::function<I( std::vector<I> const& )>           fI;
  std::function<double( std::vector<double> const& )> fd;
  std::function<void( mc::SBBNode<I>* )>              tighten;   // bound reduction of the node
  std::function<void( mc::SBBNode<I>* )>              score;     // scores of the node
  std::function<STATUS( mc::SBBNode<I>* )>            fault;     // status forced for a relaxation
  bool feas_relax = true;   // whether the point of a relaxation is feasible
  bool point_eval = true;   // whether the point evaluation succeeds

  struct Call{ bool probe; unsigned depth, bvar; std::vector<I> Pin, Pout; };
  std::vector<Call> calls;
  std::mutex mtx;

  struct Ctx : WorkerContextBase {};
  std::unique_ptr<WorkerContextBase> make_worker_context() override
    { return std::unique_ptr<WorkerContextBase>( new Ctx ); }

  STATUS subproblems( TASK const task, mc::SBBNode<I>* node, std::vector<double>& p, double& f,
                      double const& INC, WorkerContextBase* wctx, std::ostream& os ) override
  {
    bool const min = ( get_problem_type() == mc::BASE_OPT::MIN );
    if( ( task == LOWERBD && min ) || ( task == UPPERBD && !min ) ){
      Call c{ node->strongbranch(), node->depth(), node->parent().first, node->P(), {} };
      STATUS const st = ( fault? fault( node ): NORMAL );
      if( st == NORMAL ){
        if( tighten ) tighten( node );
        if( score )   score( node );
        I const F = fI( node->P() );
        f = min? mc::Op<I>::l( F ): mc::Op<I>::u( F );
        p.resize( node->P().size() );
        for( unsigned i=0; i<p.size(); i++ ) p[i] = mc::Op<I>::mid( node->P(i) );
      }
      c.Pout = node->P();
      { std::lock_guard<std::mutex> lock( mtx ); calls.push_back( c ); }
      return st;
    }
    if( task == UPPERBD || task == LOWERBD ){
      if( !point_eval ) return FAILURE;
      p.resize( node->P().size() );
      for( unsigned i=0; i<p.size(); i++ ) p[i] = mc::Op<I>::mid( node->P(i) );
      f = fd( p );
      return NORMAL;
    }
    if( task == FEASTEST ){
      if( !feas_relax ) return INFEASIBLE;
      f = fd( p );
      return NORMAL;
    }
    return NORMAL;
  }
};

// Quadratic function: global minimum -0.0806666667 at (0.4267,-0.5067)
template <typename U> U quad( std::vector<U> const& x )
{ return mc::sqr( x[0]-0.3 ) + mc::sqr( x[1]+0.4 ) + 0.5*x[0]*x[1]; }
double quad_d( std::vector<double> const& x )
{ return (x[0]-0.3)*(x[0]-0.3) + (x[1]+0.4)*(x[1]+0.4) + 0.5*x[0]*x[1]; }

void set_quad( PROBE& S, double const sign=1. )
{
  S.fI = [=]( std::vector<I> const& x ){ return sign*quad<I>( x ); };
  S.fd = [=]( std::vector<double> const& x ){ return sign*quad_d( x ); };
  S.options.DISPLAY_LEVEL   = 0;
  S.options.STOPPING_ABSTOL = 1e-3;
  S.options.STOPPING_RELTOL = 1e-3;
}

bool same( I const& a, I const& b )
{ return mc::Op<I>::l(a) == mc::Op<I>::l(b) && mc::Op<I>::u(a) == mc::Op<I>::u(b); }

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

  // 12. Strong branching with a bound reduction in the nodes: a child starts from the bounds of its
  //     parent but for the variable branched on; the children bounded are counted
  double const qstar = -0.0806666667;
  auto const optimum = [&]( PROBE& S, SBB::STATUS const st, double const sign=1. ){
    auto const inc = S.get_incumbent_copy();
    double const bnd = S.get_best_bound();
    return st == SBB::NORMAL && std::fabs( inc.first - sign*qstar ) < 2e-3 && sign*bnd <= sign*sign*qstar + 1e-9
        && std::fabs( inc.first - bnd ) <= 1e-3 + 1e-3*std::fabs( inc.first ) + 1e-12; };
  I Q2[2] = { I(-1.,2.), I(-2.,1.) };
  {
    PROBE S; set_quad( S );
    S.options.STRONG_BRANCHING_MAXDEPTH = 3;
    S.tighten = []( mc::SBBNode<I>* node ){ // implied bounds that depend on the other variable
      double const u1 = std::min( mc::Op<I>::u( node->P(1) ), mc::Op<I>::u( node->P(0) ) + 1. );
      double const u0 = std::min( mc::Op<I>::u( node->P(0) ), mc::Op<I>::u( node->P(1) ) + 2. );
      node->P(1) = I( mc::Op<I>::l( node->P(1) ), std::max( mc::Op<I>::l( node->P(1) ), u1 ) );
      node->P(0) = I( mc::Op<I>::l( node->P(0) ), std::max( mc::Op<I>::l( node->P(0) ), u0 ) );
    };
    auto const st = S.solve( mc::BASE_OPT::MIN, 2, Q2, nullptr, nullptr, nullptr, std::set<unsigned>(), nul );
    unsigned nprobe = 0, nbad = 0; std::vector<I> Ppar;
    for( auto const& c : S.calls ){
      if( !c.probe ){ Ppar = c.Pout; continue; }
      ++nprobe;
      if( same( c.Pin[c.bvar], Ppar[c.bvar] ) || !same( c.Pin[1-c.bvar], Ppar[1-c.bvar] ) ) ++nbad;
    }
    SBBSLV_CHECK( nprobe > 0 && !nbad, "strong branching, bound reduction: every child starts from the bounds of its parent but for the variable branched on (" << nbad << " of " << nprobe << " do not)" );
    SBBSLV_CHECK( S.stats.node_probe == nprobe && S.stats.node_tot + nprobe == S.calls.size(), "strong branching: children bounded counted apart from the nodes (" << S.stats.node_probe << ", " << S.stats.node_tot << ")" );
    SBBSLV_CHECK( optimum( S, st ), "strong branching, bound reduction: incumbent and bound" );
  }

  // 13. Strong branching at every depth, minimization and maximization, one and several threads: the
  //     bounds of the children bounded are those of the nodes created
  for( unsigned variant=0; variant<4; variant++ )
  {
    double const sign = ( variant%2? -1.: 1. );
    PROBE S; set_quad( S, sign );
    S.options.STRONG_BRANCHING_MAXDEPTH = 100; S.options.MAX_THREADS = ( variant < 2? 1: 3 );
    auto const st = S.solve( sign > 0.? mc::BASE_OPT::MIN: mc::BASE_OPT::MAX, 2, Q2, nullptr, nullptr, nullptr, std::set<unsigned>(), nul );
    SBBSLV_CHECK( optimum( S, st, sign ), "strong branching at every depth, " << ( sign > 0.? "min": "max" ) << ", " << S.options.MAX_THREADS << " thread(s): incumbent and bound ("
                  << S.get_incumbent_copy().first << ", " << S.get_best_bound() << ")" );
  }

  // 14. Strong branching, fatal child: status FATAL; failed root and children: the range decides
  {
    PROBE S; set_quad( S ); S.options.STRONG_BRANCHING_MAXDEPTH = 3;
    S.fault = []( mc::SBBNode<I>* node ){ return node->strongbranch()? SBB::FATAL: SBB::NORMAL; };
    auto const st = S.solve( mc::BASE_OPT::MIN, 2, Q2, nullptr, nullptr, nullptr, std::set<unsigned>(), nul );
    SBBSLV_CHECK( st == SBB::FATAL && S.get_best_bound() <= qstar + 1e-9, "strong branching, fatal child: status FATAL, bound valid" );
  }
  {
    PROBE S; set_quad( S ); S.options.STRONG_BRANCHING_MAXDEPTH = 1;
    S.fault = []( mc::SBBNode<I>* node ){ return node->depth() <= 1 && ( !node->depth() || node->strongbranch() )? SBB::FAILURE: SBB::NORMAL; };
    auto const st = S.solve( mc::BASE_OPT::MIN, 2, Q2, nullptr, nullptr, nullptr, std::set<unsigned>(), nul );
    SBBSLV_CHECK( optimum( S, st ), "strong branching, failed root and children: incumbent and bound" );
  }

  // 15. Strong branching, children that do not discriminate: the range decides, not the lowest index
  {
    PROBE S; set_quad( S ); S.options.STRONG_BRANCHING_MAXDEPTH = 4;
    S.options.MAX_NODES = 15; S.options.BRANCHING_STRATEGY = SBB::Options::MIDPOINT;
    S.fI = []( std::vector<I> const& x ){ return I( -1. ); };
    S.fd = []( std::vector<double> const& x ){ return 1.; };
    S.feas_relax = false;
    S.solve( mc::BASE_OPT::MIN, 2, Q2, nullptr, nullptr, nullptr, std::set<unsigned>(), nul );
    unsigned n0 = 0, n1 = 0;
    for( auto const& c : S.calls ) if( !c.probe && c.depth ){ if( c.bvar ) ++n1; else ++n0; }
    SBBSLV_CHECK( n0 == 10 && n1 == 4, "strong branching, ties: the variables alternate (" << n0 << " and " << n1 << " of 14 nodes)" );
  }

  // 16. Strong branching, candidate limit: one variable, the widest relative to the root
  {
    PROBE S; set_quad( S ); S.options.STRONG_BRANCHING_MAXDEPTH = 100; S.options.STRONG_BRANCHING_MAXSIZE = 1;
    auto const st = S.solve( mc::BASE_OPT::MIN, 2, Q2, nullptr, nullptr, nullptr, std::set<unsigned>(), nul );
    unsigned nbad = 0; std::vector<I> Ppar;
    for( auto const& c : S.calls ){
      if( !c.probe ){ Ppar = c.Pout; continue; }
      if( mc::Op<I>::diam( Ppar[c.bvar] ) < mc::Op<I>::diam( Ppar[1-c.bvar] ) ) ++nbad; // same root widths
    }
    SBBSLV_CHECK( optimum( S, st ) && S.stats.node_probe > 0 && !nbad, "strong branching, one candidate: the widest variable, incumbent and bound (" << nbad << " not the widest)" );
  }

  // 16b. Strong branching, candidate limit with scores: the variable of best score, whatever its width
  {
    PROBE S; set_quad( S ); S.options.STRONG_BRANCHING_MAXDEPTH = 100; S.options.STRONG_BRANCHING_MAXSIZE = 1;
    S.options.MAX_NODES = 7; // the scores do not depend on the node: a complete search would not end
    S.score = []( mc::SBBNode<I>* node ){ node->scores() = { { 0, 0.2 }, { 1, 1. } }; };
    I Q4[2] = { I(-2.,4.), I(-2.,1.) }; // variable 0 wider, at the root and below
    auto const st = S.solve( mc::BASE_OPT::MIN, 2, Q4, nullptr, nullptr, nullptr, std::set<unsigned>(), nul );
    unsigned nprobe = 0, nbad = 0;
    for( auto const& c : S.calls ) if( c.probe ){ ++nprobe; if( c.bvar != 1 ) ++nbad; }
    SBBSLV_CHECK( st == SBB::FAILURE && nprobe == 14 && !nbad, "strong branching, one candidate, scores: the variable of best score (" << nbad << " of " << nprobe << " children on the other)" );
  }

  // 17. Strong branching: the incumbent is the best point of the root and its children
  {
    PROBE S; set_quad( S ); S.point_eval = false;
    S.options.STRONG_BRANCHING_MAXDEPTH = 1; S.options.MAX_NODES = 1;
    I Q3[2] = { I(-3.,2.), I(-2.,3.) };
    S.solve( mc::BASE_OPT::MIN, 2, Q3, nullptr, nullptr, nullptr, std::set<unsigned>(), nul );
    double best = 1e30;
    for( auto const& c : S.calls )
      best = std::min( best, quad_d( { mc::Op<I>::mid( c.Pout[0] ), mc::Op<I>::mid( c.Pout[1] ) } ) );
    SBBSLV_CHECK( S.calls.size() == 5 && std::fabs( S.get_incumbent_copy().first - best ) < 1e-12, "strong branching: incumbent from the children bounded (" << S.get_incumbent_copy().first << ", " << best << ")" );
  }

  // 18. Scores: at most one variable; negative scores; best variable that cannot be split; variable
  //     without score
  for( unsigned variant=0; variant<4; variant++ )
  {
    PROBE S; set_quad( S );
    S.options.SCORE_BRANCHING_USE = true;
    std::string name;
    switch( variant ){
      case 0: name = "scores, at most one variable"; S.options.SCORE_BRANCHING_MAXSIZE = 1;
        S.score = []( mc::SBBNode<I>* node ){ node->scores() = { { 0, mc::Op<I>::diam( node->P(0) ) }, { 1, mc::Op<I>::diam( node->P(1) ) } }; }; break;
      case 1: name = "scores, all negative";
        S.score = []( mc::SBBNode<I>* node ){ node->scores() = { { 0, -1./mc::Op<I>::diam( node->P(0) ) }, { 1, -1./mc::Op<I>::diam( node->P(1) ) } }; }; break;
      case 2: name = "scores, best variable not splittable"; S.options.BRANCHING_MIN_RELDIAM = 0.2;
        S.score = []( mc::SBBNode<I>* node ){ node->scores() = { { 0, 10. }, { 1, 1. } }; }; break;
      case 3: name = "scores, one variable without";
        S.score = []( mc::SBBNode<I>* node ){ node->scores() = { { 0, 1. } }; }; break;
    }
    auto const st = S.solve( mc::BASE_OPT::MIN, 2, Q2, nullptr, nullptr, nullptr, std::set<unsigned>(), nul );
    unsigned n1 = 0;
    for( auto const& c : S.calls ) if( c.depth && c.bvar == 1 ) ++n1;
    if( variant == 2 ){ SBBSLV_CHECK( n1 > 0 && S.unresolved_nodes() > 0 && S.get_best_bound() <= qstar + 1e-9, name << ": the other variable is branched on (" << n1 << " nodes)" ); }
    else              { SBBSLV_CHECK( optimum( S, st ) && n1 > 0, name << ": incumbent and bound (" << st << ", " << S.get_incumbent_copy().first << ")" ); }
  }

  // 19. Reliability branching on a linear function 3 x0 + x1: the pseudocosts are the unit gains of
  //     the children, 0 on the left and the coefficient on the right; with reliability 1, only the
  //     children of the root are bounded by strong branching, every other child observed once relaxed
  auto const set_lin = []( PROBE& S, std::vector<double> const& c ){
    S.fI = [=]( std::vector<I> const& x ){ I F( 0. ); for( unsigned i=0; i<c.size(); i++ ) F += c[i]*x[i]; return F; };
    S.fd = [=]( std::vector<double> const& x ){ double F = 0.; for( unsigned i=0; i<c.size(); i++ ) F += c[i]*x[i]; return F; };
    S.options.DISPLAY_LEVEL = 0; S.options.STOPPING_ABSTOL = 1e-3; S.options.STOPPING_RELTOL = 1e-3; };
  {
    PROBE S; set_lin( S, { 3., 1. } );
    S.options.PSEUDOCOST_RELIABILITY = 1; S.options.STRONG_BRANCHING_MAXDEPTH = 100;
    I L2[2] = { I(0.,1.), I(0.,2.) };
    auto const st = S.solve( mc::BASE_OPT::MIN, 2, L2, nullptr, nullptr, nullptr, std::set<unsigned>(), nul );
    unsigned nprobe = 0, nprobe1 = 0, nrel2 = 0, n1 = 0;
    for( auto const& c : S.calls ){
      if( c.probe ){ ++nprobe; if( c.depth == 1 ) ++nprobe1; }
      else if( c.depth >= 2 ) ++nrel2;
      if( !c.probe && c.depth && c.bvar == 1 ) ++n1;
    }
    unsigned cnt[2][2], nobs = 0;
    double pc[2][2];
    for( unsigned i=0; i<2; i++ ) for( unsigned side=0; side<2; side++ ){ pc[i][side] = S.pseudocost( i, side, &cnt[i][side] ); nobs += cnt[i][side]; }
    SBBSLV_CHECK( st == SBB::NORMAL && std::fabs( S.get_incumbent_copy().first ) < 2e-3 && S.get_best_bound() <= 1e-9, "reliability branching, linear: incumbent and bound (" << S.get_incumbent_copy().first << ", " << S.get_best_bound() << ")" );
    SBBSLV_CHECK( nprobe == 4 && nprobe1 == 4 && S.stats.node_probe == 4, "reliability branching, reliability 1: the children of the root only bounded by strong branching (" << nprobe << ", " << nprobe1 << ")" );
    SBBSLV_CHECK( std::fabs( pc[0][0] ) < 1e-12 && std::fabs( pc[1][0] ) < 1e-12 && std::fabs( pc[0][1] - 3. ) < 1e-9 && std::fabs( pc[1][1] - 2. ) < 1e-9,
                  "reliability branching, linear: pseudocosts 0 on the left, the coefficient times the root width on the right (" << pc[0][0] << ", " << pc[0][1] << ", " << pc[1][0] << ", " << pc[1][1] << ")" );
    SBBSLV_CHECK( nobs == S.stats.pscost_obs && nobs == nprobe + nrel2 && cnt[0][0] > 1 && cnt[1][0] >= 1 && n1 > 0,
                  "reliability branching, linear: one observation per child bounded or relaxed, not counted twice (" << nobs << ", " << S.stats.pscost_obs << ", " << nprobe << " + " << nrel2 << ")" );
  }

  // 20. Reliability branching, lookahead: candidates of decreasing coefficients, predicted alike at the
  //     root, are bounded in turn until one does not improve the best score; candidate limit
  for( unsigned variant=0; variant<3; variant++ )
  {
    PROBE S; set_lin( S, variant? std::vector<double>{ 1., 2., 3., 4. }: std::vector<double>{ 4., 3., 2., 1. } );
    S.options.PSEUDOCOST_RELIABILITY = 1000; S.options.MAX_NODES = 1;
    S.options.STRONG_BRANCHING_LOOKAHEAD = 1;
    if( variant == 2 ) S.options.STRONG_BRANCHING_MAXSIZE = 2;
    I L4[4] = { I(0.,1.), I(0.,1.), I(0.,1.), I(0.,1.) };
    S.solve( mc::BASE_OPT::MIN, 4, L4, nullptr, nullptr, nullptr, std::set<unsigned>(), nul );
    unsigned const nexp = ( variant == 1? 8: 4 );
    SBBSLV_CHECK( S.stats.node_probe == nexp, "reliability branching, " << ( variant == 0? "lookahead 1, decreasing gains": variant == 1? "lookahead 1, increasing gains": "candidate limit 2" )
                  << ": children bounded at the root (" << S.stats.node_probe << " vs " << nexp << ")" );
  }

  // 21. Reliability branching on the quadratic function, minimization and maximization, one and several
  //     threads, weighted and product scores; unreliable at every node: strong branching everywhere
  for( unsigned variant=0; variant<6; variant++ )
  {
    double const sign = ( variant%2? -1.: 1. );
    PROBE S; set_quad( S, sign );
    S.options.PSEUDOCOST_RELIABILITY = ( variant < 4? 2: 1000000 ); S.options.MAX_THREADS = ( variant/2 == 1? 3: 1 );
    if( variant >= 4 ) S.options.STRONG_BRANCHING_LOOKAHEAD = 0;
    if( variant%3 == 2 ) S.options.STRONG_BRANCHING_SCORE = SBB::Options::PRODUCT;
    auto const st = S.solve( sign > 0.? mc::BASE_OPT::MIN: mc::BASE_OPT::MAX, 2, Q2, nullptr, nullptr, nullptr, std::set<unsigned>(), nul );
    unsigned nbranched = 0;
    for( auto const& c : S.calls ) if( !c.probe && c.depth ) ++nbranched;
    SBBSLV_CHECK( optimum( S, st, sign ) && S.stats.node_probe > 0 && ( variant < 4 || S.stats.node_probe >= nbranched ),
                  "reliability branching, " << ( sign > 0.? "min": "max" ) << ", " << S.options.MAX_THREADS << " thread(s), reliability " << S.options.PSEUDOCOST_RELIABILITY
                  << ( S.options.STRONG_BRANCHING_SCORE == SBB::Options::PRODUCT? ", product": "" ) << ": incumbent and bound (" << S.get_incumbent_copy().first << ", " << S.get_best_bound() << ", " << S.stats.node_probe << " probes)" );
  }

  std::cout << "check_SBBSLV: " << nok << " ok, " << nfail << " failed" << std::endl;
  return nfail? 1: 0;
}
