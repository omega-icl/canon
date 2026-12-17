// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Self-checking driver for mc::MINLCP: enclosure of the feasible set of small models by
// branch-and-prune search. Each set is checked by sampling: every sampled point that satisfies the
// constraints must be in an inner, open or unresolved box, and every sampled point of an inner box
// must satisfy the constraints; volumes are compared with exact areas where known.
//
// Usage: check_MINLCP [GUROBI|CPLEX|HIGHS]   (default: first MIP solver compiled in)
// Returns 0 if all checks pass, 1 otherwise, 77 if the MIP solver is not compiled in.
#include <cstring>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <sstream>
#include <random>
#include <functional>
#ifdef MC__USE_PROFIL
 #include "mcprofil.hpp"
 typedef INTERVAL I;
#else
 #ifdef MC__USE_BOOST
  #include "mcboost.hpp"
   typedef boost::numeric::interval_lib::save_state<boost::numeric::interval_lib::rounded_transc_opp<double>> T_boost_round;
   typedef boost::numeric::interval_lib::checking_base<double> T_boost_check;
   typedef boost::numeric::interval_lib::policies<T_boost_round,T_boost_check> T_boost_policy;
   typedef boost::numeric::interval<double,T_boost_policy> I;
 #else
  #ifdef MC__USE_FILIB
   #include "mcfilib.hpp"
   typedef filib::interval<double> I;
  #else
   #include "interval.hpp"
   typedef mc::Interval I;
  #endif
 #endif
#endif
#include "minlcp.hpp"

typedef mc::MINLCP<I> CP_t;
typedef std::function<bool( std::vector<double> const& )> t_feas;

static unsigned nok = 0, nfail = 0;
#define MINLCP_CHECK( cond, what ) \
  { if( cond ){ ++nok; } else { ++nfail; std::cout << "FAIL  " << what << std::endl; } }

static CP_t::MIP::SOLVER_TYPE MIPSOLVER = CP_t::MIP::HIGHS;
static std::ostringstream nul;

// Common options of the checks
void set_options( CP_t& CP, int const strategy=CP_t::Options::FSBP, double const tol=1e-2 )
{
  CP.options.reset( strategy );
  CP.options.set_mip_solver( MIPSOLVER );
  CP.options.CVTOL = tol;
  CP.options.DISPLEVEL = 0;
  CP.options.MINLPBND.DISPLEVEL = CP.options.MINLPPRE.DISPLEVEL = 0;
}

bool inside( std::vector<I> const& B, std::vector<double> const& x, unsigned const n )
{
  for( unsigned i=0; i<n; i++ )
    if( x[i] < mc::Op<I>::l(B[i]) || x[i] > mc::Op<I>::u(B[i]) ) return false;
  return true;
}

// Total area of 2-D boxes
double area( std::vector< std::vector<I> > const& boxes )
{
  double A = 0.;
  for( auto const& B : boxes ) A += mc::Op<I>::diam(B[0]) * mc::Op<I>::diam(B[1]);
  return A;
}

// Sample the box [lo,up]: every point that satisfies the constraints with a margin (feasin) must be
// in an inner, open or unresolved box, and every point of an inner box must satisfy them (feasout).
// The points are completed by <a>complete</a> (e.g. an eliminated variable) and compared over the
// first <a>ncmp</a> coordinates. Returns the fraction of the sampled feasible points in inner boxes
double cover( CP_t const& CP, std::vector<double> const& lo, std::vector<double> const& up,
              t_feas const& feasin, t_feas const& feasout, bool& covered, bool& sound,
              unsigned const ncmp, std::function<void( std::vector<double>& )> const& complete = nullptr,
              std::set<unsigned> const& intvar = {}, unsigned const nsam = 20000 )
{
  auto const inner = CP.inner_boxes(), open = CP.open_boxes(), unres = CP.unresolved_boxes();
  std::mt19937 gen( 42 );
  covered = sound = true;
  unsigned nfeas = 0, ninner = 0;
  for( unsigned k=0; k<nsam; k++ ){
    std::vector<double> x( lo.size() );
    for( unsigned i=0; i<lo.size(); i++ ){
      x[i] = std::uniform_real_distribution<double>( lo[i], up[i] )( gen );
      if( intvar.count( i ) ) x[i] = std::round( x[i] );
    }
    if( complete ) complete( x );
    bool isinner = false, isopen = false;
    for( auto const& B : inner ) if( inside( B, x, ncmp ) ){ isinner = true; break; }
    if( !isinner ){
      for( auto const& B : open  ) if( inside( B, x, ncmp ) ){ isopen = true; break; }
      for( auto const& B : unres ) if( !isopen && inside( B, x, ncmp ) ){ isopen = true; break; }
    }
    if( feasin( x ) ){
      nfeas++;
      if( isinner ) ninner++;
      if( !isinner && !isopen ) covered = false;
    }
    if( isinner && !feasout( x ) ) sound = false;
  }
  return nfeas? (double)ninner/nfeas: 0.;
}

int main( int argc, char** argv )
{
  bool chosen = false;
  for( int a=1; a<argc; ++a ){
    chosen = true;
    if(      !std::strcmp( argv[a], "GUROBI" ) ) MIPSOLVER = CP_t::MIP::GUROBI;
    else if( !std::strcmp( argv[a], "CPLEX"  ) ) MIPSOLVER = CP_t::MIP::CPLEX;
    else if( !std::strcmp( argv[a], "HIGHS"  ) ) MIPSOLVER = CP_t::MIP::HIGHS;
    else{ std::cerr << "Unknown argument " << argv[a] << std::endl; return 2; }
  }
  if( !chosen )
    for( auto slv : { CP_t::MIP::GUROBI, CP_t::MIP::CPLEX, CP_t::MIP::HIGHS } )
      if( CP_t::MIP::available( slv ) ){ MIPSOLVER = slv; break; }
  if( !CP_t::MIP::available( MIPSOLVER ) ){
    std::cout << "MIP solver " << CP_t::MIP::name( MIPSOLVER ) << " not compiled in" << std::endl;
    return 77;
  }
  std::cout << "MIP solver: " << CP_t::MIP::name( MIPSOLVER ) << std::endl;
  bool covered, sound;

  ////////////////////////////////////////////////////////////////////
  // 1. Disc cut by a parabola: { x^2+y^2 <= 1, y >= x^2-0.5 }
  auto in1  = []( std::vector<double> const& x ){ return x[0]*x[0]+x[1]*x[1] <= 1.-1e-4 && x[1] >= x[0]*x[0]-0.5+1e-4; };
  auto out1 = []( std::vector<double> const& x ){ return x[0]*x[0]+x[1]*x[1] <= 1.+1e-9 && x[1] >= x[0]*x[0]-0.5-1e-9; };
  auto model1 = []( CP_t& CP, mc::FFGraph& DAG, mc::FFVar* X ){
    X[0].set( &DAG ); X[1].set( &DAG );
    CP.set_dag( &DAG ); CP.add_var( X[0], -2., 2. ); CP.add_var( X[1], -2., 2. );
    CP.add_ctr( mc::BASE_OPT::LE, sqr(X[0])+sqr(X[1])-1. );
    CP.add_ctr( mc::BASE_OPT::GE, X[1]-sqr(X[0])+0.5 );
  };
  // area by quadrature
  double area1 = 0.;
  { double const xs = std::pow( 0.75, 0.25 ); unsigned const N = 200000;
    for( unsigned k=0; k<N; k++ ){ double const x = -xs + (k+0.5)*2.*xs/N; area1 += ( std::sqrt(1.-x*x) - x*x + 0.5 )*2.*xs/N; } }

  unsigned n1_inner = 0, n1_open = 0, n1_nodes = 0; double v1_inner = 0.;
  {
    mc::FFGraph DAG; mc::FFVar X[2]; CP_t CP; set_options( CP ); model1( CP, DAG, X );
    MINLCP_CHECK( CP.get_status() == CP_t::ABORTED, "set 1: status ABORTED before any run" );
    bool thrown = false;
    try{ CP.presolve(); } catch( CP_t::Exceptions const& e ){ thrown = ( e.ierr() == CP_t::Exceptions::SETUP ); }
    MINLCP_CHECK( thrown, "set 1: presolve before setup refused" );
    CP.setup();
    thrown = false;
    try{ CP.solve( nul ); } catch( CP_t::Exceptions const& e ){ thrown = ( e.ierr() == CP_t::Exceptions::SETUP ); }
    MINLCP_CHECK( thrown, "set 1: solve before presolve refused" );
    I Xbnd[2] = { I(-2.,2.), I(-2.,2.) };
    MINLCP_CHECK( CP.presolve( Xbnd, nullptr, nul ) == CP_t::SUCCESSFUL, "set 1: presolve" );
    MINLCP_CHECK( mc::Op<I>::l(Xbnd[0]) > -1. && mc::Op<I>::u(Xbnd[0]) < 1. && mc::Op<I>::l(Xbnd[1]) >= -0.51 && mc::Op<I>::u(Xbnd[1]) <= 1.01,
                  "set 1: presolve tightens the bounds" );
    thrown = false;
    try{ CP.solve( nul, true ); } catch( CP_t::Exceptions const& e ){ thrown = ( e.ierr() == CP_t::Exceptions::SETUP ); }
    MINLCP_CHECK( thrown, "set 1: resume without a search refused" );
    MINLCP_CHECK( CP.solve( nul ) == CP_t::SUCCESSFUL && CP.get_status() == CP_t::SUCCESSFUL, "set 1: solve" );
    n1_inner = CP.inner_nodes().size(); n1_open = CP.open_nodes().size(); n1_nodes = CP.nodes_processed();
    v1_inner = CP.volume( CP.inner_nodes() );
    double const v_open = CP.volume( CP.open_nodes() );
    MINLCP_CHECK( CP.open_measure() < 1e-2 && CP.open_measure() > 0., "set 1: measure below tolerance" );
    MINLCP_CHECK( v1_inner <= area1 && v1_inner + v_open >= area1, "set 1: area between inner and inner+open volumes" );
    MINLCP_CHECK( v1_inner > 0.95*area1, "set 1: inner boxes hold most of the set" );
    double const frac = cover( CP, {-2.,-2.}, {2.,2.}, in1, out1, covered, sound, 2 );
    MINLCP_CHECK( covered, "set 1: every feasible sample is in a box" );
    MINLCP_CHECK( sound,   "set 1: every sample of an inner box is feasible" );
    MINLCP_CHECK( frac > 0.9, "set 1: most feasible samples are in inner boxes" );
    auto const H = CP.hull();
    MINLCP_CHECK( H.size() == 2 && mc::Op<I>::l(H[0]) <= -0.9306 && mc::Op<I>::u(H[0]) >= 0.9306 && mc::Op<I>::l(H[0]) > -0.94
               && mc::Op<I>::l(H[1]) <= -0.5 && mc::Op<I>::u(H[1]) >= 1. && mc::Op<I>::u(H[1]) < 1.01, "set 1: hull" );
    MINLCP_CHECK( CP.clusters().size() == 1, "set 1: one boundary cluster" );
    MINLCP_CHECK( CP.unresolved_nodes().empty() && CP.eliminated_variables().empty(), "set 1: no unresolved box, no elimination" );
    MINLCP_CHECK( CP.stats.inner_incl + CP.stats.inner_cheb == n1_inner && CP.stats.inner_relax == 0 && CP.stats.failed == 0, "set 1: statistics" );
    std::ostringstream oo, oi; CP.output_nodes( oo, oi );
    MINLCP_CHECK( !oo.str().empty() && !oi.str().empty(), "set 1: output of boxes" );
    MINLCP_CHECK( CP.outer_boxes().empty() && CP.outer_nodes().empty(), "set 1: no outer box kept by default" );

    // resume at a tighter tolerance
    CP.options.CVTOL = 5e-3;
    MINLCP_CHECK( CP.solve( nul, true ) == CP_t::SUCCESSFUL && CP.open_measure() < 5e-3, "set 1: resume at a tighter tolerance" );
    MINLCP_CHECK( CP.volume( CP.inner_nodes() ) >= v1_inner && CP.volume( CP.inner_nodes() ) <= area1
               && CP.volume( CP.inner_nodes() ) + CP.volume( CP.open_nodes() ) >= area1, "set 1: resume refines the enclosure" );
  }

  // node limit, then resume: same partition as the uninterrupted search
  {
    mc::FFGraph DAG; mc::FFVar X[2]; CP_t CP; set_options( CP ); model1( CP, DAG, X );
    CP.options.MAXITER = 10;
    CP.setup(); CP.presolve( nullptr, nullptr, nul );
    MINLCP_CHECK( CP.solve( nul ) == CP_t::INTERRUPTED && CP.nodes_processed() == 10, "set 1: interrupted at the node limit" );
    cover( CP, {-2.,-2.}, {2.,2.}, in1, out1, covered, sound, 2 );
    MINLCP_CHECK( covered && sound, "set 1: cover at the node limit" );
    CP.options.MAXITER = 0;
    MINLCP_CHECK( CP.solve( nul, true ) == CP_t::SUCCESSFUL, "set 1: resume after the node limit" );
    MINLCP_CHECK( CP.inner_nodes().size() == n1_inner && CP.open_nodes().size() == n1_open && CP.nodes_processed() == n1_nodes,
                  "set 1: same partition after interruption and resume" );

    // One object for several solves: the statistics are those of one solve, from which the time
    // limit is counted. setup starts them anew, and presolve starts from the time of the setup
    auto const sec = [&CP]( std::chrono::microseconds const& t ){ return CP.stats.to_time( t ); };
    double const tprev = sec( CP.stats.walltime_all );
    auto const t0 = std::chrono::steady_clock::now();
    CP.setup();
    bool const anew = std::fabs( sec( CP.stats.walltime_all ) - sec( CP.stats.walltime_setup ) ) <= 1e-4
                   && CP.stats.walltime_preproc.count() == 0 && CP.stats.walltime_incl.count() == 0 && CP.stats.inner_incl == 0;
    auto const tsetup = CP.stats.walltime_setup;
    CP.presolve( nullptr, nullptr, nul );
    int const stat = CP.solve( nul );
    double const tall = sec( CP.stats.walltime_all ),
                 tel  = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
    MINLCP_CHECK( stat == CP_t::SUCCESSFUL && tprev > 0. && anew && tall > 0. && tall <= tel + 1e-3 && CP.nodes_processed() == n1_nodes,
                  "set 1: second solve on one object: statistics started anew by setup, total " << tall << " s for " << tel << " s elapsed" );
    CP.presolve( nullptr, nullptr, nul );
    MINLCP_CHECK( CP.stats.walltime_setup == tsetup && CP.stats.inner_incl == 0
               && std::fabs( sec( CP.stats.walltime_all ) - sec( tsetup ) - sec( CP.stats.walltime_preproc ) ) <= 1e-3,
                  "set 1: presolve again without setup: a new solve, with the time of the setup kept" );
  }

  // two threads: same partition; with an objective: ignored
  {
    mc::FFGraph DAG; mc::FFVar X[2]; CP_t CP; set_options( CP ); model1( CP, DAG, X );
    CP.set_obj( mc::BASE_OPT::MIN, X[0]+X[1] );
    CP.options.SBPTHREADS = 2;
    CP.setup(); CP.presolve( nullptr, nullptr, nul );
    MINLCP_CHECK( CP.solve( nul ) == CP_t::SUCCESSFUL, "set 1, 2 threads, with an objective: solve" );
    MINLCP_CHECK( CP.inner_nodes().size() == n1_inner && CP.open_nodes().size() == n1_open && CP.nodes_processed() == n1_nodes,
                  "set 1, 2 threads, with an objective: same partition as serial without" );
    MINLCP_CHECK( std::fabs( CP.volume( CP.inner_nodes() ) - v1_inner ) < 1e-10, "set 1, 2 threads: same inner volume" );
    std::ostringstream ost; CP.stats.display( ost );
    MINLCP_CHECK( CP.stats.threads == 2 && ost.str().find( "SUMMED OVER 2 THREADS" ) != std::string::npos,
                  "set 1, 2 threads: times of the tests reported as summed over the threads" );
  }

  // display: one line for the first node whatever the display interval, straight after the header
  for( unsigned const nthreads : { 1u, 2u } ){
    mc::FFGraph DAG; mc::FFVar X[2]; CP_t CP; set_options( CP ); model1( CP, DAG, X );
    CP.options.DISPLEVEL = 1; CP.options.SBPDISPFREQ = 1e3; CP.options.SBPTHREADS = nthreads;
    CP.setup(); CP.presolve( nullptr, nullptr, nul );
    std::ostringstream ost; CP.solve( ost );
    std::istringstream ist( ost.str() ); std::string line, prev; unsigned nnode = 0; bool afterhead = false;
    while( std::getline( ist, line ) ){
      if( !line.empty() && line[0] != '#' ){ ++nnode; afterhead = ( prev.find( "INDEX" ) != std::string::npos ); }
      prev = line;
    }
    MINLCP_CHECK( nnode == 1 && afterhead, "set 1, " << nthreads << " thread(s): the first node is displayed, below the header" );
  }

  // outer boxes kept, serially and on 2 threads: same search, and the four kinds of boxes partition
  // the declared box; the outer ones hold no feasible point
  for( unsigned const nthreads : { 1u, 2u } ){
    mc::FFGraph DAG; mc::FFVar X[2]; CP_t CP; set_options( CP ); model1( CP, DAG, X );
    CP.options.OUTERBOXES = true; CP.options.SBPTHREADS = nthreads;
    std::string const what = "set 1, outer boxes kept, " + std::to_string( nthreads ) + " thread(s): ";
    CP.setup(); CP.presolve( nullptr, nullptr, nul );
    MINLCP_CHECK( CP.solve( nul ) == CP_t::SUCCESSFUL && CP.inner_nodes().size() == n1_inner && CP.open_nodes().size() == n1_open
                  && CP.nodes_processed() == n1_nodes, what << "same partition as without" );
    auto const outer = CP.outer_boxes();
    double const atot = area( CP.inner_boxes() ) + area( CP.open_boxes() ) + area( CP.unresolved_boxes() ) + area( outer );
    MINLCP_CHECK( !CP.outer_nodes().empty() && outer.size() > CP.outer_nodes().size() && std::fabs( atot - 16. ) < 1e-9,
                  what << "boxes partition the declared box (total area " << atot << ")" );
    // the volume of plain boxes counts the parts removed by the presolve, which are not nodes
    double const vtot = CP.volume( CP.inner_nodes() ) + CP.volume( CP.open_nodes() ) + CP.volume( CP.unresolved_nodes() ) + CP.volume( outer );
    MINLCP_CHECK( std::fabs( vtot - 16. ) < 1e-9 && std::fabs( CP.volume( outer ) - area( outer ) ) < 1e-9
                  && CP.volume( CP.outer_nodes() ) < CP.volume( outer ) - 1e-3,
                  what << "volumes of the nodes and of the outer boxes add up to that of the declared box (" << vtot << ")" );
    std::mt19937 gen( 7 ); bool clean = true;
    for( auto const& B : outer )
      for( unsigned k=0; k<20; k++ ){
        std::vector<double> x{ std::uniform_real_distribution<double>( mc::Op<I>::l(B[0]), mc::Op<I>::u(B[0]) )( gen ),
                               std::uniform_real_distribution<double>( mc::Op<I>::l(B[1]), mc::Op<I>::u(B[1]) )( gen ) };
        if( in1( x ) ) clean = false;
      }
    MINLCP_CHECK( clean, what << "no feasible sample in the outer boxes" );
    std::ostringstream oo, oi, ox; CP.output_nodes( oo, oi, ox );
    std::string const sx = ox.str();
    MINLCP_CHECK( (size_t)std::count( sx.begin(), sx.end(), '\n' ) == outer.size(), what << "output of the outer boxes" );
  }

  // strong branching; max-length measure; no bound tightening in presolve
  {
    mc::FFGraph DAG; mc::FFVar X[2]; CP_t CP; set_options( CP ); model1( CP, DAG, X );
    CP.options.STGBCHDEPTH = 3; CP.options.NODEMEAS = mc::SBPSLV<I>::Options::RELMAXLEN; CP.options.PRESOLVE = 0;
    CP.options.CVTOL = 2e-2;
    CP.setup(); CP.presolve( nullptr, nullptr, nul );
    MINLCP_CHECK( CP.solve( nul ) == CP_t::SUCCESSFUL, "set 1, strong branching, max length: solve" );
    cover( CP, {-2.,-2.}, {2.,2.}, in1, out1, covered, sound, 2 );
    MINLCP_CHECK( covered && sound, "set 1, strong branching, max length: cover" );
    bool below = true;
    for( auto const& B : CP.open_boxes() )
      for( unsigned i=0; i<2; i++ ) if( mc::Op<I>::diam(B[i]) > 2e-2*mc::Op<I>::diam(CP.variable_bounds()[i])*(1.+1e-9) ) below = false;
    MINLCP_CHECK( below, "set 1, max length: every open box below tolerance in each variable" );
  }

  // strong branching with the outer boxes kept, serially and on 2 threads: the boxes partition the
  // declared box, the parts that strong branching removes from a box included
  for( unsigned const nthreads : { 1u, 2u } ){
    mc::FFGraph DAG; mc::FFVar X[2]; CP_t CP; set_options( CP ); model1( CP, DAG, X );
    CP.options.STGBCHDEPTH = 6; CP.options.OUTERBOXES = true; CP.options.SBPTHREADS = nthreads; CP.options.PRESOLVE = 0;
    std::string const what = "set 1, strong branching, outer boxes kept, " + std::to_string( nthreads ) + " thread(s): ";
    CP.setup(); CP.presolve( nullptr, nullptr, nul );
    MINLCP_CHECK( CP.solve( nul ) == CP_t::SUCCESSFUL, what << "solve" );
    cover( CP, {-2.,-2.}, {2.,2.}, in1, out1, covered, sound, 2 );
    double const atot = area( CP.inner_boxes() ) + area( CP.open_boxes() ) + area( CP.unresolved_boxes() ) + area( CP.outer_boxes() );
    MINLCP_CHECK( covered && sound && std::fabs( atot - 16. ) < 1e-9, what << "cover, and boxes partition the declared box (total area " << atot << ")" );
  }

  // minimum branching width: unresolved boxes
  {
    mc::FFGraph DAG; mc::FFVar X[2]; CP_t CP; set_options( CP, CP_t::Options::FSBP, 1e-3 ); model1( CP, DAG, X );
    CP.options.SBPMINDIAM = 0.1;
    CP.setup(); CP.presolve( nullptr, nullptr, nul );
    MINLCP_CHECK( CP.solve( nul ) == CP_t::INTERRUPTED && !CP.unresolved_nodes().empty(), "set 1: unresolved boxes, interrupted" );
    cover( CP, {-2.,-2.}, {2.,2.}, in1, out1, covered, sound, 2 );
    MINLCP_CHECK( covered && sound, "set 1: cover with unresolved boxes" );
  }

  ////////////////////////////////////////////////////////////////////
  // 2. Set with repeated variables: Chebyshev and relaxation inner tests
  auto g2a = []( std::vector<double> const& x ){ return x[0]*x[1]*(x[0]+x[1]) - x[0]*x[0]*x[0]*x[1] + 0.1; };
  auto g2b = []( std::vector<double> const& x ){ return std::exp(x[0]) - 2.*x[1]*x[0] - 1.; };
  auto in2  = [&]( std::vector<double> const& x ){ return g2a(x) <= -1e-4 && g2b(x) <= -1e-4; };
  auto out2 = [&]( std::vector<double> const& x ){ return g2a(x) <=  1e-9 && g2b(x) <=  1e-9; };
  auto model2 = []( CP_t& CP, mc::FFGraph& DAG, mc::FFVar* X ){
    X[0].set( &DAG ); X[1].set( &DAG );
    CP.set_dag( &DAG ); CP.add_var( X[0], -2., 2. ); CP.add_var( X[1], -2., 2. );
    CP.add_ctr( mc::BASE_OPT::LE, X[0]*X[1]*(X[0]+X[1])-X[0]*X[0]*X[0]*X[1]+0.1 );
    CP.add_ctr( mc::BASE_OPT::LE, exp(X[0])-2.*X[1]*X[0]-1. );
  };
  double v2[3] = { 0., 0., 0. }; unsigned n2[3] = { 0, 0, 0 };
  for( unsigned meth=0; meth<3; meth++ )
  {
    mc::FFGraph DAG; mc::FFVar X[2]; CP_t CP; set_options( CP ); model2( CP, DAG, X );
    CP.options.INCLCHEB  = ( meth == 1? 2: 0 );
    CP.options.INCLRELAX = ( meth == 2 );
    std::string const name = ( meth == 0? "set 2, interval": meth == 1? "set 2, Chebyshev": "set 2, relaxation" );
    CP.setup(); CP.presolve( nullptr, nullptr, nul );
    MINLCP_CHECK( CP.solve( nul ) == CP_t::SUCCESSFUL, name << ": solve" );
    cover( CP, {-2.,-2.}, {2.,2.}, in2, out2, covered, sound, 2 );
    MINLCP_CHECK( covered, name << ": every feasible sample is in a box" );
    MINLCP_CHECK( sound,   name << ": every sample of an inner box is feasible" );
    v2[meth] = CP.volume( CP.inner_nodes() ); n2[meth] = CP.open_nodes().size();
    if( meth == 0 ) MINLCP_CHECK( CP.stats.inner_cheb == 0 && CP.stats.inner_relax == 0 && CP.stats.lp_inner == 0, name << ": no other inner test" );
    if( meth == 1 ) MINLCP_CHECK( CP.stats.inner_cheb > 0, name << ": inner boxes from Chebyshev models" );
    if( meth == 2 ) MINLCP_CHECK( CP.stats.inner_relax > 0 && CP.stats.lp_inner > 0, name << ": inner boxes from relaxations" );
  }
  MINLCP_CHECK( v2[1] >= v2[0] && v2[2] >= v2[0], "set 2: Chebyshev and relaxation tests give at least the inner volume of the interval test" );
  MINLCP_CHECK( n2[1] <= n2[0] && n2[2] <= n2[0], "set 2: no more open boxes with the Chebyshev and relaxation tests" );
  {
    // relaxation test on two threads: same result
    mc::FFGraph DAG; mc::FFVar X[2]; CP_t CP; set_options( CP ); model2( CP, DAG, X );
    CP.options.INCLRELAX = true; CP.options.INCLCHEB = 1; CP.options.SBPTHREADS = 2;
    CP.setup(); CP.presolve( nullptr, nullptr, nul );
    MINLCP_CHECK( CP.solve( nul ) == CP_t::SUCCESSFUL, "set 2, both tests, 2 threads: solve" );
    cover( CP, {-2.,-2.}, {2.,2.}, in2, out2, covered, sound, 2 );
    MINLCP_CHECK( covered && sound, "set 2, both tests, 2 threads: cover" );
    MINLCP_CHECK( CP.volume( CP.inner_nodes() ) >= v2[2] - 1e-10, "set 2, both tests, 2 threads: inner volume" );
  }

  ////////////////////////////////////////////////////////////////////
  // 3. Equalities: circle and line, two points
  double w3 = 0.;
  for( double backoff : { 0., 0.05 } )
  {
    mc::FFGraph DAG; mc::FFVar X[2]; X[0].set( &DAG ); X[1].set( &DAG );
    CP_t CP; set_options( CP, CP_t::Options::FSBP, 1e-3 );
    CP.options.CTRBACKOFF = backoff;
    CP.set_dag( &DAG ); CP.add_var( X[0], -2., 2. ); CP.add_var( X[1], -2., 2. );
    CP.add_ctr( mc::BASE_OPT::EQ, sqr(X[0])+sqr(X[1])-1. );
    CP.add_ctr( mc::BASE_OPT::EQ, X[1]-X[0] );
    CP.setup(); CP.presolve( nullptr, nullptr, nul );
    MINLCP_CHECK( CP.solve( nul ) == CP_t::SUCCESSFUL, "set 3: solve" );
    MINLCP_CHECK( CP.inner_nodes().empty() && !CP.open_nodes().empty(), "set 3: no inner box with equalities" );
    auto const C = CP.clusters();
    MINLCP_CHECK( C.size() == 2, "set 3: two clusters" );
    double const s = std::sqrt( 0.5 );
    bool enc = true;
    for( double sg : { -1., 1. } ){
      bool found = false;
      for( auto const& B : C ) if( inside( B, { sg*s, sg*s }, 2 ) ) found = true;
      if( !found ) enc = false;
    }
    MINLCP_CHECK( enc, "set 3: the clusters enclose the two solutions" );
    auto const H = CP.hull();
    double const w = mc::Op<I>::u(H[0]) - s;
    // the back-off widens the constraints in the contraction and the relaxation only: the hull is no
    // tighter, and the inclusion test keeps it close to the set
    if( backoff == 0. ){ w3 = w; MINLCP_CHECK( w >= 0. && w < 1e-2, "set 3: tight hull" ); }
    else                 MINLCP_CHECK( w >= w3 && w < 1e-2, "set 3: hull with back-off no tighter (" << w << " vs " << w3 << ")" );
  }

  ////////////////////////////////////////////////////////////////////
  // 4. Empty sets: found in presolve, and by the search
  {
    mc::FFGraph DAG; mc::FFVar X[2]; X[0].set( &DAG ); X[1].set( &DAG );
    CP_t CP; set_options( CP );
    CP.set_dag( &DAG ); CP.add_var( X[0], -2., 2. ); CP.add_var( X[1], -2., 2. );
    CP.add_ctr( mc::BASE_OPT::LE, sqr(X[0])+sqr(X[1])-1. );
    CP.add_ctr( mc::BASE_OPT::GE, X[0]+X[1]-3. );
    CP.setup();
    MINLCP_CHECK( CP.presolve( nullptr, nullptr, nul ) == CP_t::INFEASIBLE, "set 4: infeasible in presolve" );
    MINLCP_CHECK( CP.solve( nul ) == CP_t::INFEASIBLE && CP.hull().empty() && CP.open_nodes().empty(), "set 4: solve returns INFEASIBLE, no box" );
    CP.options.OUTERBOXES = true;
    CP.presolve( nullptr, nullptr, nul ); CP.solve( nul );
    MINLCP_CHECK( CP.outer_boxes().size() == 1 && std::fabs( area( CP.outer_boxes() ) - 16. ) < 1e-12, "set 4: outer boxes kept: the whole box" );
  }
  {
    // two discs 0.02 apart: the root relaxation is feasible
    mc::FFGraph DAG; mc::FFVar X[2]; X[0].set( &DAG ); X[1].set( &DAG );
    CP_t CP; set_options( CP );
    CP.options.PRESOLVE = 0;
    CP.set_dag( &DAG ); CP.add_var( X[0], -2., 3. ); CP.add_var( X[1], -2., 3. );
    CP.add_ctr( mc::BASE_OPT::LE, sqr(X[0])+sqr(X[1])-1. );
    CP.add_ctr( mc::BASE_OPT::LE, sqr(X[0]-1.5)+sqr(X[1]-1.5)-1.2 );
    CP.setup();
    int const pre = CP.presolve( nullptr, nullptr, nul );
    int const sol = CP.solve( nul );
    MINLCP_CHECK( sol == CP_t::INFEASIBLE && CP.open_nodes().empty() && CP.inner_nodes().empty(), "set 4: empty set proven (presolve status " << pre << ", solve status " << sol << ")" );
    CP.options.OUTERBOXES = true;
    CP.presolve( nullptr, nullptr, nul ); CP.solve( nul );
    MINLCP_CHECK( std::fabs( area( CP.outer_boxes() ) - 25. ) < 1e-9, "set 4: outer boxes kept: they cover the box (area " << area( CP.outer_boxes() ) << ")" );
  }

  ////////////////////////////////////////////////////////////////////
  // 5. Integer variable: { x integer, x^2+y^2 <= 2.25 }, slices at x = -1, 0, 1
  for( unsigned nthr : { 1u, 2u } )
  {
    mc::FFGraph DAG; mc::FFVar X[2]; X[0].set( &DAG ); X[1].set( &DAG );
    CP_t CP; set_options( CP );
    CP.options.SBPTHREADS = nthr;
    CP.set_dag( &DAG ); CP.add_var( X[0], -2., 2., 1 ); CP.add_var( X[1], -2., 2. );
    CP.add_ctr( mc::BASE_OPT::LE, sqr(X[0])+sqr(X[1])-2.25 );
    CP.setup(); CP.presolve( nullptr, nullptr, nul );
    MINLCP_CHECK( CP.solve( nul ) == CP_t::SUCCESSFUL, "set 5: solve" );
    bool allint = true;
    for( auto const& B : CP.inner_boxes() ) if( mc::Op<I>::diam(B[0]) != 0. || mc::Op<I>::l(B[0]) != std::round( mc::Op<I>::l(B[0]) ) ) allint = false;
    MINLCP_CHECK( allint && !CP.inner_nodes().empty(), "set 5: inner boxes at integer values" );
    double const len = 3. + 4.*std::sqrt( 1.25 ), vin = CP.volume( CP.inner_nodes() ), vop = CP.volume( CP.open_nodes() );
    MINLCP_CHECK( vin <= len && vin + vop >= len - 1e-9 && vin > 0.9*len, "set 5: total length of the slices (" << std::setprecision(10) << vin << " + " << vop << " vs " << len << ")" );
    auto in5  = []( std::vector<double> const& x ){ return x[0]*x[0]+x[1]*x[1] <= 2.25-1e-4; };
    auto out5 = []( std::vector<double> const& x ){ return x[0]*x[0]+x[1]*x[1] <= 2.25+1e-9; };
    cover( CP, {-2.,-2.}, {2.,2.}, in5, out5, covered, sound, 2, nullptr, {0} );
    MINLCP_CHECK( covered && sound, "set 5: cover at integer values" );
    MINLCP_CHECK( CP.clusters().size() == 6, "set 5: six boundary clusters" );
  }
  // 5b. Binary variable in linear constraints only: { x^2+y^2 <= 1, x <= -0.5+3b, x >= -2.5+3b, b
  //     binary }, the left cap of the disc with b = 0 and the right one with b = 1. Serially, on 2
  //     threads, and with strong branching and the outer boxes kept: inner boxes at b = 0 or 1, cover,
  //     and the boxes partition the domain, a box counting each value of b
  for( unsigned variant=0; variant<3; variant++ )
  {
    mc::FFGraph DAG; mc::FFVar X[3]; for( auto& x : X ) x.set( &DAG );
    CP_t CP; set_options( CP );
    CP.options.SBPTHREADS = ( variant == 1? 2: 1 );
    if( variant == 2 ){ CP.options.STGBCHDEPTH = 4; CP.options.OUTERBOXES = true; }
    std::string const what = std::string( "set 5b" ) + ( variant == 1? ", 2 threads": variant == 2? ", strong branching, outer boxes": "" ) + ": ";
    CP.set_dag( &DAG ); CP.add_var( X[0], -2., 2. ); CP.add_var( X[1], -2., 2. ); CP.add_var( X[2], 0., 1., 1 );
    CP.add_ctr( mc::BASE_OPT::LE, sqr(X[0])+sqr(X[1])-1. );
    CP.add_ctr( mc::BASE_OPT::LE, X[0]+0.5-3.*X[2] );
    CP.add_ctr( mc::BASE_OPT::GE, X[0]+2.5-3.*X[2] );
    CP.setup(); CP.presolve( nullptr, nullptr, nul );
    MINLCP_CHECK( CP.solve( nul ) == CP_t::SUCCESSFUL, what << "solve" );
    bool fixed = !CP.inner_boxes().empty();
    for( auto const& B : CP.inner_boxes() ){
      double const b = mc::Op<I>::l(B[2]);
      if( mc::Op<I>::diam(B[2]) != 0. || ( b != 0. && b != 1. )
       || ( b == 0. && mc::Op<I>::u(B[0]) > -0.5 + 1e-9 ) || ( b == 1. && mc::Op<I>::l(B[0]) < 0.5 - 1e-9 ) ) fixed = false;
    }
    MINLCP_CHECK( fixed, what << "inner boxes at b = 0 on the left cap, b = 1 on the right one" );
    auto in5b  = []( std::vector<double> const& x ){ return x[0]*x[0]+x[1]*x[1] <= 1.-1e-4 && x[0] <= -0.5+3.*x[2]-1e-4 && x[0] >= -2.5+3.*x[2]+1e-4; };
    auto out5b = []( std::vector<double> const& x ){ return x[0]*x[0]+x[1]*x[1] <= 1.+1e-9 && x[0] <= -0.5+3.*x[2]+1e-9 && x[0] >= -2.5+3.*x[2]-1e-9; };
    cover( CP, {-2.,-2.,0.}, {2.,2.,1.}, in5b, out5b, covered, sound, 3, nullptr, {2} );
    MINLCP_CHECK( covered && sound, what << "cover at b = 0 and 1" );
    if( variant == 2 ){
      // no feasible point in an outer box: the slabs that a contraction removes stop one short of the
      // values of b left
      std::mt19937 gen( 3 ); unsigned nin = 0;
      for( unsigned k=0; k<20000; k++ ){
        std::vector<double> x = { std::uniform_real_distribution<double>( -2., 2. )( gen ), std::uniform_real_distribution<double>( -2., 2. )( gen ),
                                  (double)std::uniform_int_distribution<int>( 0, 1 )( gen ) };
        if( !in5b( x ) ) continue;
        for( auto const& B : CP.outer_boxes() ) if( inside( B, x, 3 ) ){ nin++; break; }
      }
      MINLCP_CHECK( !nin, what << "no feasible sample in an outer box (" << nin << ")" );
      double atot = 0.;
      auto add = [&]( std::vector< std::vector<I> > const& boxes ){
        for( auto const& B : boxes ) atot += mc::Op<I>::diam(B[0]) * mc::Op<I>::diam(B[1]) * ( mc::Op<I>::diam(B[2]) + 1. ); };
      add( CP.inner_boxes() ); add( CP.open_boxes() ); add( CP.unresolved_boxes() ); add( CP.outer_boxes() );
      MINLCP_CHECK( std::fabs( atot - 32. ) < 1e-9, what << "boxes partition the domain (area " << atot << " of 2 x 16)" );
    }
  }

  // outer boxes with an integer variable: the presolve leaves x in {-1,0,1}, and the parts it removes
  // are the slices x = -2 and x = 2, without the end values kept; 5 values of x times the range of y
  {
    mc::FFGraph DAG; mc::FFVar X[2]; X[0].set( &DAG ); X[1].set( &DAG );
    CP_t CP; set_options( CP );
    CP.options.OUTERBOXES = true;
    CP.set_dag( &DAG ); CP.add_var( X[0], -2., 2., 1 ); CP.add_var( X[1], -2., 2. );
    CP.add_ctr( mc::BASE_OPT::LE, sqr(X[0])+sqr(X[1])-2.25 );
    CP.setup(); CP.presolve( nullptr, nullptr, nul );
    MINLCP_CHECK( CP.volume( CP.outer_boxes() ) > 0. && CP.inner_nodes().empty(), "set 5, outer boxes: volume of the presolve parts before a search" );
    CP.solve( nul );
    auto const outer = CP.outer_boxes();
    bool clear = true; unsigned nslice = 0;
    for( auto const& B : outer ){
      double const xl = mc::Op<I>::l(B[0]), xu = mc::Op<I>::u(B[0]);
      if( xl == xu && std::fabs( xl ) == 2. && mc::Op<I>::diam(B[1]) == 4. ) nslice++;
      // no outer box holds a feasible point at an integer value of x
      for( double x = std::ceil( xl ); x <= xu; x += 1. )
        for( unsigned k=0; k<=40; k++ ){
          double const y = mc::Op<I>::l(B[1]) + k*mc::Op<I>::diam(B[1])/40.;
          if( x*x + y*y <= 2.25 - 1e-4 ) clear = false;
        }
    }
    double const vtot = CP.volume( CP.inner_nodes() ) + CP.volume( CP.open_nodes() ) + CP.volume( CP.unresolved_nodes() ) + CP.volume( outer );
    MINLCP_CHECK( nslice == 2 && clear, "set 5, outer boxes: slices x = -2 and x = 2 removed by the presolve, no feasible point in an outer box" );
    MINLCP_CHECK( std::fabs( vtot - 20. ) < 1e-9, "set 5, outer boxes: volumes add up to 5 values of x times 4 (" << vtot << ")" );
  }

  ////////////////////////////////////////////////////////////////////
  // 6. Reduced space: { z = x y, x^2+y^2 <= 1, z >= 0.2 }
  auto in6  = []( std::vector<double> const& x ){ return x[0]*x[0]+x[1]*x[1] <= 1.-1e-4 && x[0]*x[1] >= 0.2+1e-4; };
  auto out6 = []( std::vector<double> const& x ){ return x[0]*x[0]+x[1]*x[1] <= 1.+1e-9 && x[0]*x[1] >= 0.2-1e-9; };
  auto comp6 = []( std::vector<double>& x ){ x[2] = x[0]*x[1]; };
  for( int strategy : { CP_t::Options::FSBP, CP_t::Options::RSBP } )
  {
    mc::FFGraph DAG; mc::FFVar X[3]; for( auto& Xi : X ) Xi.set( &DAG );
    CP_t CP; set_options( CP, strategy );
    CP.set_dag( &DAG ); CP.add_var( X[0], -2., 2. ); CP.add_var( X[1], -2., 2. ); CP.add_var( X[2], -10., 10. );
    CP.add_ctr( mc::BASE_OPT::EQ, X[2]-X[0]*X[1] );
    CP.add_ctr( mc::BASE_OPT::LE, sqr(X[0])+sqr(X[1])-1. );
    CP.add_ctr( mc::BASE_OPT::GE, X[2]-0.2 );
    std::string const name = ( strategy == CP_t::Options::RSBP? "set 6, RSBP": "set 6, FSBP" );
    CP.setup(); CP.presolve( nullptr, nullptr, nul );
    MINLCP_CHECK( CP.solve( nul ) == CP_t::SUCCESSFUL, name << ": solve" );
    if( strategy == CP_t::Options::RSBP ){
      MINLCP_CHECK( CP.eliminated_variables() == std::set<unsigned>( {2} ), name << ": z eliminated" );
      MINLCP_CHECK( !CP.inner_nodes().empty(), name << ": inner boxes in the reduced space" );
      // inner boxes are compared over (x,y): z is then x y
      double const frac = cover( CP, {-2.,-2.,0.}, {2.,2.,0.}, in6, out6, covered, sound, 2, comp6 );
      MINLCP_CHECK( covered && sound && frac > 0.8, name << ": cover over the remaining variables" );
      // the range of z in each box encloses x y
      cover( CP, {-2.,-2.,0.}, {2.,2.,0.}, in6, out6, covered, sound, 3, comp6 );
      MINLCP_CHECK( covered, name << ": the range of z in the boxes encloses its expression" );
      MINLCP_CHECK( CP.clusters().size() == 2, name << ": two clusters" );
    }
    else{
      MINLCP_CHECK( CP.eliminated_variables().empty() && CP.inner_nodes().empty(), name << ": no elimination, no inner box" );
      cover( CP, {-2.,-2.,0.}, {2.,2.,0.}, in6, out6, covered, sound, 3, comp6 );
      MINLCP_CHECK( covered, name << ": cover" );
    }
  }

  ////////////////////////////////////////////////////////////////////
  // 7. Parameter: disc of radius^2 p; presolve again with another value
  {
    mc::FFGraph DAG; mc::FFVar X[2], P; X[0].set( &DAG ); X[1].set( &DAG ); P.set( &DAG );
    CP_t CP; set_options( CP );
    CP.options.REFORM = 1;
    CP.set_dag( &DAG ); CP.add_par( P ); CP.add_var( X[0], -2., 2. ); CP.add_var( X[1], -2., 2. );
    CP.add_ctr( mc::BASE_OPT::LE, sqr(X[0])+sqr(X[1])-P );
    CP.setup();
    bool thrown = false;
    try{ CP.presolve( nullptr, nullptr, nul ); } catch( CP_t::Exceptions const& e ){ thrown = ( e.ierr() == CP_t::Exceptions::PARAM ); }
    MINLCP_CHECK( thrown, "set 7: missing parameter values refused" );
    for( double p : { 1., 0.25 } ){
      CP.presolve( nullptr, &p, nul );
      MINLCP_CHECK( CP.solve( nul ) == CP_t::SUCCESSFUL, "set 7: solve for p = " << p );
      double const PI = 3.14159265358979323846, vin = CP.volume( CP.inner_nodes() ), vop = CP.volume( CP.open_nodes() );
      MINLCP_CHECK( vin <= PI*p && vin + vop >= PI*p && vin > 0.9*PI*p, "set 7: area for p = " << p );
    }
  }

  ////////////////////////////////////////////////////////////////////
  // 8. Options and statuses
  {
    CP_t::Options F( CP_t::Options::FSBP ), R( CP_t::Options::RSBP );
    MINLCP_CHECK( F.REDUCE == 0 && R.REDUCE == 2 && F.VARMEAS == CP_t::Options::ALLVARS && R.VARMEAS == CP_t::Options::INDEPVARS,
                  "options: defaults by strategy" );
    // bounders: the defaults of MINLPBND for a complete search, as in MINLGO's FSBB and RSBB
    mc::MINLPBND<I>::Options BR, PF;
    BR.reset_search( false, true ); PF.reset_search( true, false );
    MINLCP_CHECK( F.MINLPBND.ELIMGSBND == 0 && R.MINLPBND.ELIMGSBND == 1 && R.MINLPPRE.ELIMGSBND == 1
               && F.MINLPBND.SELIM.ELIMMLIN == 0 && R.MINLPBND.SELIM.ELIMMLIN == 1 && R.MINLPBND.SELIM.ELIMNLIN == BR.SELIM.ELIMNLIN
               && F.MINLPBND.OBBTMAX == 2 && F.MINLPBND.OBBTLIN == 2 && F.MINLPPRE.OBBTLIN == PF.OBBTLIN && PF.OBBTLIN == 1
               && F.MINLPBND.POLIMG.ALLOW_NLIN.empty() && F.MINLPBND.MIPSLV.DISPLEVEL == 0 && F.MINLPBND.NCOCUTS == 0,
                  "options: bounder defaults for a complete search" );
    MINLCP_CHECK( F.INCLCHEB == 2 && !F.INCLRELAX && F.CTRBACKOFF == 0. && F.FEASTOL == 1e-5 && F.CVTOL == 1e-3, "options: defaults" );
    MINLCP_CHECK( F.REFORM == 0 && R.REFORM == 0, "options: the model rewritten without auxiliary variables by default (REFORM 0)" );
    F.set_mip_solver( CP_t::MIP::HIGHS );
    MINLCP_CHECK( F.MINLPBND.MIPSLV.SOLVER == CP_t::MIP::HIGHS && F.MINLPPRE.MIPSLV.SOLVER == CP_t::MIP::HIGHS, "options: set_mip_solver" );
    std::ostringstream os; F.display( os );
    MINLCP_CHECK( os.str().find( "FSBP" ) != std::string::npos, "options: display" );
    MINLCP_CHECK( CP_t::Options::name( CP_t::Options::RSBP ) == "RSBP", "options: strategy name" );
  }
  {
    // unbounded variable; invalid strategy
    mc::FFGraph DAG; mc::FFVar X[2]; X[0].set( &DAG ); X[1].set( &DAG );
    CP_t CP; set_options( CP );
    CP.set_dag( &DAG ); CP.add_var( X[0], -2., 2. ); CP.add_var( X[1] );
    CP.add_ctr( mc::BASE_OPT::GE, X[1]-sqr(X[0]) );
    CP.setup();
    MINLCP_CHECK( CP.presolve( nullptr, nullptr, nul ) == CP_t::UNBOUNDED, "status: unbounded variable after presolve" );
    MINLCP_CHECK( CP.solve( nul ) == CP_t::UNBOUNDED && CP.open_nodes().empty(), "status: no search with an unbounded variable" );
    CP.options.STRATEGY = 7;
    bool thrown = false;
    try{ CP.presolve( nullptr, nullptr, nul ); } catch( CP_t::Exceptions const& e ){ thrown = ( e.ierr() == CP_t::Exceptions::STRATEGY ); }
    MINLCP_CHECK( thrown, "status: unknown strategy refused" );
  }

  ////////////////////////////////////////////////////////////////////
  // 9. Square system with solutions on the edge of the presolved box: kinematics of a robot arm,
  //    8 equations with 16 solutions, 8 of them with x0 one unit in the last place inside the lower
  //    bound that the presolve leaves. The boxes shrink to widths of 1e-13 and less in x0 and x1,
  //    which the relaxations must stand: secant cuts over such ranges, and sparse Chebyshev models
  //    in which these variables turn into constants. Needs outward rounding, hence an interval
  //    library
#if defined(MC__USE_PROFIL) || defined(MC__USE_BOOST) || defined(MC__USE_FILIB)
  {
    typedef mc::MINLPBND<I>::Options BOPT;
    // (x0,...,x3,|x4|,|x5|,x6,x7 for x5 > 0): x4 has either sign, and x5 and x7 change sign together
    double const base[4][8] = {
      { 0.67155426181888689,  0.74095537884064999,  0.95189274884098007, -0.30643138661691099,
        0.9638107654871332,   0.2665873371544613,   0.40464138892195461, -0.9144754487526231 },
      { 0.67155426181888689,  0.74095537884064999, -0.65159061099759263, -0.75857081123635639,
        0.9625450188622103,   0.2711219036956385,  -0.43757756374663193, -0.8991806691124772 },
      { 0.16443166585432717, -0.98638847685096709, -0.94706369154164594, -0.32104573531431635,
        0.9982331646550725,   0.05941842292352606,  0.41103315674716234, -0.9116203947117806 },
      { 0.16443166585432717, -0.98638847685096709,  0.71845260102760256, -0.69557591970731159,
        0.9979643839704326,   0.06377372755700264, -0.52780910528354585, -0.8493630250839642 } };
    struct Config{ std::string name; int strategy; std::set<BOPT::RELAX> meth; };
    for( auto const& cfg : std::vector<Config>{ { "set 9, FSBP with DRL",   CP_t::Options::FSBP, { BOPT::DRL } },
                                                { "set 9, RSBP with DRL",   CP_t::Options::RSBP, { BOPT::DRL } },
                                                { "set 9, FSBP with SCDRL", CP_t::Options::FSBP, { BOPT::SCDRL } },
                                                { "set 9, RSBP with SCDRL", CP_t::Options::RSBP, { BOPT::SCDRL } } } )
    {
      mc::FFGraph DAG; mc::FFVar X[8]; for( auto& Xi : X ) Xi.set( &DAG );
      CP_t CP; set_options( CP, cfg.strategy, 1e-6 );
      CP.options.BRANCHVAR          = mc::SBPSLV<I>::Options::RGREL;
      CP.options.NODEMEAS           = mc::SBPSLV<I>::Options::RELMEANLEN;
      CP.options.MINLPBND.OBBTMAX   = 10;
      CP.options.MINLPBND.OBBTTHRES = 1e-1;
      CP.options.MINLPBND.OBBTBKOFF = 1e-7;
      CP.options.MINLPBND.RELAXMETH = cfg.meth; CP.options.MINLPBND.SCMODPROP = 2;
      CP.set_dag( &DAG );
      for( auto& Xi : X ) CP.add_var( Xi, -1., 1. );
      CP.add_ctr( mc::BASE_OPT::EQ, 4.731e-3*X[0]*X[2]-0.3578*X[1]*X[2]-0.1238*X[0]+X[6]-1.637e-3*X[1]-0.9338*X[3]-0.3571 );
      CP.add_ctr( mc::BASE_OPT::EQ, 0.2238*X[0]*X[2]+0.7623*X[1]*X[2]+0.2638*X[0]-X[6]-0.07745*X[1]-0.6734*X[3]-0.6022 );
      CP.add_ctr( mc::BASE_OPT::EQ, X[5]*X[7]+0.3578*X[0]+4.731e-3*X[1] );
      CP.add_ctr( mc::BASE_OPT::EQ, -0.7623*X[0]+0.2238*X[1]+0.3461 );
      CP.add_ctr( mc::BASE_OPT::EQ, sqr(X[0])+sqr(X[1])-1. );
      CP.add_ctr( mc::BASE_OPT::EQ, sqr(X[2])+sqr(X[3])-1. );
      CP.add_ctr( mc::BASE_OPT::EQ, sqr(X[4])+sqr(X[5])-1. );
      CP.add_ctr( mc::BASE_OPT::EQ, sqr(X[6])+sqr(X[7])-1. );
      CP.setup(); CP.presolve( nullptr, nullptr, nul );
      MINLCP_CHECK( CP.solve( nul ) == CP_t::SUCCESSFUL, cfg.name << ": solve" );
      auto const C = CP.clusters();
      MINLCP_CHECK( C.size() == 16 && CP.stats.failed == 0,
                    cfg.name << ": " << C.size() << " clusters for 16 solutions, " << CP.stats.failed << " assessments failed" );
      unsigned nenc = 0;
      for( auto const& b : base ) for( double const s4 : { -1., 1. } ) for( double const s5 : { -1., 1. } ){
        double const x[8] = { b[0], b[1], b[2], b[3], s4*b[4], s5*b[5], b[6], s5*b[7] };
        for( auto const& B : C ){
          bool in = true;
          for( unsigned i=0; i<8 && in; i++ ) in = ( x[i] >= mc::Op<I>::l(B[i]) - 1e-9 && x[i] <= mc::Op<I>::u(B[i]) + 1e-9 );
          if( in ){ ++nenc; break; }
        }
      }
      MINLCP_CHECK( nenc == 16, cfg.name << ": " << nenc << " of the 16 solutions in a cluster" );
    }
  }
#endif

  std::cout << "check_MINLCP: " << nok << " ok, " << nfail << " failed" << std::endl;
  return nfail? 1: 0;
}
