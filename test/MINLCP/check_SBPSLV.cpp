// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Self-checking driver for mc::SBPSLV: set inversion of a disc, a ring and their slices at integer
// values with interval tests, on one and several threads; contraction, resume, aborted nodes, node
// limit, unresolved nodes, clusters.
//
// Usage: check_SBPSLV
// Returns 0 if all checks pass, 1 otherwise.
#include <iostream>
#include <fstream>
#include <sstream>
#include <atomic>
#include "interval.hpp"
#include "sbpslv.hpp"

typedef mc::Interval I;

static unsigned nok = 0, nfail = 0;
#define SBPSLV_CHECK( cond, what ) \
  { if( cond ){ ++nok; } else { ++nfail; std::cout << "FAIL  " << what << std::endl; } }

// Set { (x,y): rlo^2 <= x^2+y^2 <= rhi^2 }, optionally with a contraction of x and a faulty box
class RING : public mc::SBPSLV<I>
{
public:
  double rlo = 0., rhi = 1.;
  bool   contract  = false;   // contract the box to the bounding square of the outer disc
  int    abort_at  = 0;       // assessment number at which ABORT is returned (0: never)
  bool   dothrow   = false;   // throw instead of returning ABORT
  bool   integer_x = false;   // x takes integer values only
  std::atomic<int>  nassess{0};
  std::atomic<bool> nullctx{false};
  bool   parallel  = false;

  struct Ctx : WorkerContextBase { int id = 0; };
  std::unique_ptr<WorkerContextBase> make_worker_context() override
    { return std::unique_ptr<WorkerContextBase>( new Ctx ); }

  STATUS assess( mc::SBPSLVNode<I>* node, WorkerContextBase* wctx ) override
  {
    int const n = ++nassess;
    if( parallel && node->depth() > 0 && !wctx ) nullctx = true;
    if( abort_at && n == abort_at ){
      if( dothrow ) throw std::runtime_error( "assess" );
      return ABORT;
    }
    if( integer_x )
      node->P(0) = I( std::ceil( mc::Op<I>::l(node->P(0)) ), std::floor( mc::Op<I>::u(node->P(0)) ) );
    if( contract ){
      I sq( -rhi, rhi );
      for( unsigned i=0; i<2; i++ )
        if( !mc::Op<I>::inter( node->P(i), node->P(i), sq ) ) return OUTER;
    }
    I r2 = mc::Op<I>::sqr( node->P(0) ) + mc::Op<I>::sqr( node->P(1) );
    if( mc::Op<I>::l(r2) > rhi*rhi || mc::Op<I>::u(r2) < rlo*rlo ) return OUTER;
    if( mc::Op<I>::u(r2) <= rhi*rhi && mc::Op<I>::l(r2) >= rlo*rlo ) return INNER;
    return UNDETERMINED;
  }

  double area( t_Nodes const& nodes ) const
  {
    double a = 0.;
    for( auto const* n : nodes ) a += mc::Op<I>::diam(n->P(0)) * mc::Op<I>::diam(n->P(1));
    return a;
  }

protected:
  // integer-aware split of x
  std::pair<I,I> _partition_variable_domain( mc::SBPSLVNode<I> const* node, unsigned ivar ) const override
  {
    if( !integer_x || ivar ) return mc::SBPSLV<I>::_partition_variable_domain( node, ivar );
    double const l = mc::Op<I>::l(node->P(0)), u = mc::Op<I>::u(node->P(0)), m = std::floor( 0.5*(l+u) );
    return { I(l,m), I(m+1.,u) };
  }
  bool _splittable( mc::SBPSLVNode<I> const* node, unsigned ip ) const override
  {
    if( integer_x && !ip ) return mc::Op<I>::diam(node->P(0)) >= 1.;
    return mc::SBPSLV<I>::_splittable( node, ip );
  }
};

int main()
{
  const double PI = 3.14159265358979323846;
  I P[2] = { I(-2.,2.), I(-2.,2.) };
  std::ostringstream nul;

  // 1. Unit disc, serial
  double a_in = 0., a_open = 0.; unsigned n_in = 0, n_open = 0;
  {
    RING S; S.options.DISPLAY_LEVEL = 0; S.options.STOPPING_TOLERANCE = 1e-2;
    S.variables( 2, P );
    double meas = S.solve( nul );
    a_in = S.area( S.inner_nodes() ); a_open = S.area( S.open_nodes() );
    n_in = S.inner_nodes().size(); n_open = S.open_nodes().size();
    SBPSLV_CHECK( S.termination() == RING::CONVERGED, "disc: converged" );
    SBPSLV_CHECK( meas < 1e-2 && meas > 0., "disc: measure below tolerance" );
    SBPSLV_CHECK( a_in <= PI && a_in + a_open >= PI, "disc: area enclosed by inner and inner+open" );
    SBPSLV_CHECK( a_open < 0.6, "disc: boundary area small" );
    SBPSLV_CHECK( S.unresolved_nodes().empty(), "disc: no unresolved node" );
    SBPSLV_CHECK( S.stats.node_tot > 0, "disc: node count" );
    auto L = S.clusters();
    SBPSLV_CHECK( L.size() == 1, "disc: one boundary cluster" );
    if( !L.empty() )
      SBPSLV_CHECK( mc::Op<I>::l(L.front()[0]) <= -1. && mc::Op<I>::u(L.front()[0]) >= 1.
                 && mc::Op<I>::l(L.front()[0]) >= -1.1 && mc::Op<I>::u(L.front()[0]) <= 1.1, "disc: cluster hull" );
    for( auto* c : L ) delete[] c;

    // resume at a tighter tolerance
    S.options.STOPPING_TOLERANCE = 5e-3;
    double meas2 = S.solve( nul, true );
    SBPSLV_CHECK( meas2 < 5e-3 && S.termination() == RING::CONVERGED, "disc: resume converges at tighter tolerance" );
    SBPSLV_CHECK( S.area( S.inner_nodes() ) >= a_in && S.area( S.open_nodes() ) < a_open, "disc: resume refines" );
    SBPSLV_CHECK( S.area( S.inner_nodes() ) + S.area( S.open_nodes() ) >= PI, "disc: resume keeps the cover" );
  }

  // 2. Same in parallel: same partition (the tree does not depend on the order of processing)
  for( unsigned strong : { 0u, 2u } )
  {
    RING S; S.options.DISPLAY_LEVEL = 0; S.options.STOPPING_TOLERANCE = 1e-2;
    S.options.MAX_THREADS = 3; S.parallel = true; S.options.STRONG_BRANCHING_MAXDEPTH = strong;
    S.variables( 2, P );
    double meas = S.solve( nul );
    SBPSLV_CHECK( S.termination() == RING::CONVERGED && meas < 1e-2, "disc, 3 threads: converged" );
    SBPSLV_CHECK( !S.nullctx, "disc, 3 threads: worker context passed to every assessment" );
    if( !strong ){
      SBPSLV_CHECK( S.inner_nodes().size() == n_in && S.open_nodes().size() == n_open, "disc, 3 threads: same node counts as serial" );
      SBPSLV_CHECK( std::fabs( S.area( S.inner_nodes() ) - a_in ) < 1e-12, "disc, 3 threads: same inner area" );
    }
    else
      SBPSLV_CHECK( S.area( S.inner_nodes() ) <= PI && S.area( S.inner_nodes() ) + S.area( S.open_nodes() ) >= PI, "disc, 3 threads, strong branching: cover" );
    // no open node above the tolerance
    bool below = true;
    for( auto const* n : S.open_nodes() ) if( !( n->measure() < 1e-2 ) ) below = false;
    SBPSLV_CHECK( below, "disc, 3 threads: every open node below tolerance" );
  }

  // 3. Contraction counts in the measure: a box [-2,2]^2 contracted to [-1,1]^2 at the root
  {
    RING S; S.options.DISPLAY_LEVEL = 0; S.contract = true;
    S.options.STOPPING_TOLERANCE = 0.6;   // root 1 before contraction, 0.5 after
    S.variables( 2, P );
    S.solve( nul );
    SBPSLV_CHECK( S.stats.node_tot == 0 && S.open_nodes().size() == 1, "contraction: root converged after contraction" );
    SBPSLV_CHECK( !S.open_nodes().empty() && (*S.open_nodes().begin())->converged(), "contraction: converged flag" );
  }

  // 4. Abort: the node is kept, the cover is intact
  for( bool dothrow : { false, true } )
  for( unsigned nthr : { 1u, 2u } )
  {
    RING S; S.options.DISPLAY_LEVEL = 0; S.options.STOPPING_TOLERANCE = 1e-2;
    S.options.MAX_THREADS = nthr; S.abort_at = 40; S.dothrow = dothrow;
    S.variables( 2, P );
    S.solve( nul );
    SBPSLV_CHECK( S.termination() == RING::ABORTED, "abort: status ABORTED" );
    SBPSLV_CHECK( S.area( S.inner_nodes() ) <= PI && S.area( S.inner_nodes() ) + S.area( S.open_nodes() ) >= PI, "abort: inner and open nodes still cover the set" );
    // resume without the fault
    S.abort_at = 0;
    double meas = S.solve( nul, true );
    SBPSLV_CHECK( S.termination() == RING::CONVERGED && meas < 1e-2, "abort: resume converges" );
    SBPSLV_CHECK( S.area( S.inner_nodes() ) + S.area( S.open_nodes() ) >= PI, "abort: cover after resume" );
  }
  {
    RING S; S.options.DISPLAY_LEVEL = 0; S.abort_at = 1;
    S.variables( 2, P );
    S.solve( nul );
    SBPSLV_CHECK( S.termination() == RING::ABORTED && S.open_nodes().size() == 1, "abort at root: root kept open" );
  }

  // 5. Node limit and unresolved nodes
  {
    RING S; S.options.DISPLAY_LEVEL = 0; S.options.STOPPING_TOLERANCE = 1e-3; S.options.MAX_NODES = 20;
    S.variables( 2, P );
    S.solve( nul );
    SBPSLV_CHECK( S.termination() == RING::INTERRUPTED && S.stats.node_tot == 20, "node limit: interrupted after 20 nodes" );
  }
  {
    RING S; S.options.DISPLAY_LEVEL = 0; S.options.STOPPING_TOLERANCE = 1e-3; S.options.BRANCHING_MIN_RELDIAM = 0.1;
    S.variables( 2, P );
    S.solve( nul );
    SBPSLV_CHECK( S.termination() == RING::INTERRUPTED && !S.unresolved_nodes().empty() && S.open_nodes().empty(),
                  "minimum width: unresolved nodes, interrupted" );
    SBPSLV_CHECK( S.area( S.inner_nodes() ) + S.area( S.unresolved_nodes() ) >= PI, "minimum width: cover with unresolved nodes" );
    std::ostringstream o1, o2; S.output_nodes( o1, o2 );
    SBPSLV_CHECK( !o1.str().empty(), "minimum width: unresolved nodes in output" );
  }

  // 6. Ring with a hole: two boundary clusters; integer x: slices at x = -1, 0, 1
  {
    RING S; S.options.DISPLAY_LEVEL = 0; S.options.STOPPING_TOLERANCE = 1e-2; S.rlo = 0.5;
    S.variables( 2, P );
    S.solve( nul );
    auto L = S.clusters();
    SBPSLV_CHECK( L.size() == 2, "ring: two boundary clusters" );
    for( auto* c : L ) delete[] c;
    double const a = S.area( S.inner_nodes() );
    SBPSLV_CHECK( a <= 0.75*PI && a + S.area( S.open_nodes() ) >= 0.75*PI, "ring: area" );
  }
  {
    RING S; S.options.DISPLAY_LEVEL = 0; S.options.STOPPING_TOLERANCE = 1e-3; S.integer_x = true;
    S.options.MEASURE = RING::Options::ABSMAXLEN;
    S.variables( 2, P );
    S.solve( nul );
    bool allint = true; double len = 0.;
    for( auto const* n : S.inner_nodes() ){
      if( mc::Op<I>::diam(n->P(0)) != 0. ) allint = false;
      if( mc::Op<I>::l(n->P(0)) == 0. ) len += mc::Op<I>::diam(n->P(1));
    }
    SBPSLV_CHECK( S.termination() == RING::CONVERGED, "integer x: converged" );
    SBPSLV_CHECK( allint && !S.inner_nodes().empty(), "integer x: inner nodes at integer x" );
    SBPSLV_CHECK( len <= 2. && len > 1.99, "integer x: slice x = 0 of length 2" );
  }

  std::cout << "check_SBPSLV: " << nok << " ok, " << nfail << " failed" << std::endl;
  return nfail? 1: 0;
}
