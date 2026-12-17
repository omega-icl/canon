// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Checks of mc::MINLGO: global search on small models with known optima, for each strategy:
//  - status SUCCESSFUL, incumbent feasible in the model, incumbent value and best bound on either
//    side of the global optimum f*, gap within the convergence tolerances
//  - NCVX (which needs GUROBI) refused with another MIP solver; calls out of order refused
//  - a model that holds an FFDAGEXT operation, as it was given or after the elimination of
//    variables (REDUCE): solved by FSBB; a valid bound from PWREF, whose gap may stay open
//  - statistics and time limit of one solve, not of the earlier solves of the same object
//  - linear and mixed-integer linear models, also given through an FFDAGEXT operation
//  - infeasible models, a model with parameters, a maximization, a mixed-integer model, and
//    the branch-and-bound strategies on several threads
//  - PWREF on a pooling problem whose local solutions violate the bounds slightly (relative
//    feasibility test), and with the refinement options
//  - options: defaults by strategy, copies, option file (keys of the earlier versions, solver
//    selection, strategy reset, errors)
// Usage: check_MINLGO [GUROBI|CPLEX|HIGHS] [NCVX|PWREF|FSBB|RSBB]
//                     [MA27|MA57|MA77|MA86|MA97|PARDISO|WSMP|MUMPS|PARDISOMKL|SPRAL]
// (default: first MIP solver compiled in, all the strategies it can run, and the default linear
// solver of IPOPT if that is the local NLP solver)
// Returns 0 if all checks pass, 1 otherwise, 77 if the MIP solver is not compiled in.
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <set>
#include <sstream>
#include <vector>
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
#include "minlgo.hpp"

typedef mc::MINLGO<I> GO;
typedef GO::Options   OPT;
typedef mc::MIPSLV<I> MIP;

static int nfail = 0, nok = 0;
#define MINLGO_CHECK(cond,msg) do{ std::ostringstream _os; _os << msg; \
  if(cond){ ++nok; std::cout << "  ok   " << _os.str() << std::endl; } \
  else { ++nfail; std::cout << "  FAIL " << _os.str() << std::endl; } }while(0)

static MIP::SOLVER_TYPE solver = MIP::Options().SOLVER;
static int ipopt_linmeth = -1; // linear solver of IPOPT, -1 for its default

// Test model: definition, objective sense (1: min; -1: max), global optimum, and the objective
// value and largest constraint violation at a point for checking the incumbent
struct Problem
{
  std::string name;
  std::function<void(GO&,mc::FFGraph&)> build;
  double sense;
  double fstar;
  std::function<double(std::vector<double> const&)> fobj;
  std::function<double(std::vector<double> const&)> viol;
  std::vector<double> par = {};
};

static void setopt( GO& M, int const strategy )
{
  M.options.reset( strategy );
  M.options.set_mip_solver( solver );
  M.options.DISPLEVEL                  = 0;
  M.options.CVATOL                     = 1e-4;
  M.options.CVRTOL                     = 1e-4;
  M.options.TIMELIMIT                  = 120.;
  M.options.PRETIMELIMIT               = 60.;
  M.options.MINLPSLV.DISPLEVEL         = 0;
  M.options.MINLPSLV.NLPSLV.DISPLEVEL  = 0;
  M.options.MINLPSLV.MIPSLV.DISPLEVEL  = 0;
  M.options.MINLPBND.DISPLEVEL         = M.options.MINLPPRE.DISPLEVEL        = 0;
  M.options.MINLPBND.MIPSLV.DISPLEVEL  = M.options.MINLPPRE.MIPSLV.DISPLEVEL = 0;
#ifdef CANON__USE_IPOPT
  if( ipopt_linmeth >= 0 )
    M.options.MINLPSLV.NLPSLV.IPOPT.LINMETH = (mc::NLPSLV_IPOPT::Options::LINEAR_SOLVER)ipopt_linmeth;
#endif
}

// Solve a model with a strategy and check the outcome against the global optimum
static void solve( Problem const& P, int const strategy, std::function<void(GO&)> const& tune=nullptr,
                   std::string const& tag="" )
{
  std::string const what = P.name + ", " + OPT::name( strategy ) + tag;
  try{
    mc::FFGraph DAG; GO M; std::ostringstream os;
    P.build( M, DAG );
    setopt( M, strategy );
    if( tune ) tune( M );
    M.setup();
    int const pre = M.presolve( nullptr, nullptr, P.par.empty()? nullptr: P.par.data(), os );
    if( pre != GO::SUCCESSFUL ){
      MINLGO_CHECK( false, what << ": presolve status " << pre );
      return;
    }
    int const stat = M.optimize( os );
    double const finc = M.get_incumbent_value(), fbnd = M.get_best_bound();
    auto const& x = M.get_incumbent().x;
    double const tol = 1e-5 * ( 1. + std::fabs( P.fstar ) ),
                 gap = 1.5 * std::max( M.options.CVATOL, M.options.CVRTOL * std::fabs( P.fstar ) );
    bool const feas = !x.empty() && P.viol( x ) <= 1e-4 && std::fabs( P.fobj( x ) - finc ) <= 10.*tol;
    // a search that did not complete: unresolved nodes and time used, to tell a limit from failed nodes
    std::ostringstream diag;
    if( stat != GO::SUCCESSFUL )
      diag << " (" << M.unresolved_nodes() << " unresolved nodes, " << std::fixed << std::setprecision(1)
           << M.stats.to_time( M.stats.walltime_all ) << " s of " << M.options.TIMELIMIT << ")";
    MINLGO_CHECK( stat == GO::SUCCESSFUL && M.get_status() == GO::SUCCESSFUL && feas
        && P.sense * ( finc - P.fstar ) >= -10.*tol   // incumbent no better than the optimum (within the feasibility tolerance)
        && P.sense * ( fbnd - P.fstar ) <=  tol       // bound no worse than the optimum
        && P.sense * ( finc - fbnd ) <= gap,          // gap closed
           what << ": status " << stat << ", incumbent " << std::setprecision(8) << finc << ", bound " << fbnd
                << ", f* = " << P.fstar << ( feas? ", incumbent feasible": ", incumbent NOT feasible or absent" )
                << diag.str() );
  }
  catch( GO::Exceptions& e ){ MINLGO_CHECK( false, what << ": exception " << e.what() ); }
  catch( MIP::Exceptions& e ){ MINLGO_CHECK( false, what << ": exception " << e.what() ); }
  catch( std::exception const& e ){ MINLGO_CHECK( false, what << ": exception " << e.what() ); }
  catch( ... ){ MINLGO_CHECK( false, what << ": unknown exception" ); }
}

// Write an option file
static std::string optfile( std::string const& name, std::string const& text )
{
  std::string const path = ( std::filesystem::temp_directory_path() / name ).string();
  std::ofstream f( path ); f << text;
  return path;
}

int main( int argc, char** argv )
{
  int only = -1;
  static const char* lname[] = { "MA27", "MA57", "MA77", "MA86", "MA97", "PARDISO", "WSMP", "MUMPS", "PARDISOMKL", "SPRAL" };
  for( int a=1; a<argc; ++a ){
    if(      !std::strcmp( argv[a], "GUROBI" ) ) solver = MIP::GUROBI;
    else if( !std::strcmp( argv[a], "CPLEX"  ) ) solver = MIP::CPLEX;
    else if( !std::strcmp( argv[a], "HIGHS"  ) ) solver = MIP::HIGHS;
    else{
      bool known = false;
      for( int s=OPT::NCVX; s<=OPT::RSBB; ++s ) if( OPT::name( s ) == argv[a] ){ only = s; known = true; }
      for( int i=0; i<10; ++i ) if( !std::strcmp( argv[a], lname[i] ) ){ ipopt_linmeth = i; known = true; }
      if( !known ){ std::cerr << "Unknown argument " << argv[a] << std::endl; return 2; }
    }
  }

  // Branch-and-bound on several threads: Ipopt older than 3.14 cannot run MUMPS in several threads
  bool parallel = true;
#ifdef CANON__USE_IPOPT
 #if !defined(IPOPT_VERSION_MAJOR) || !defined(IPOPT_VERSION_MINOR) || IPOPT_VERSION_MAJOR < 3 || ( IPOPT_VERSION_MAJOR == 3 && IPOPT_VERSION_MINOR < 14 )
  if( mc::NLPSLV::Options().SOLVER == mc::NLPSLV::IPOPT && ipopt_linmeth == mc::NLPSLV_IPOPT::Options::MUMPS ) parallel = false;
 #endif
#endif
  if( !MIP::available( solver ) ){
    std::cout << "MIP solver " << MIP::name( solver ) << " not compiled in" << std::endl;
    return 77;
  }
  std::cout << "MIP solver: " << MIP::name( solver ) << ", NLP solver: "
            << mc::NLPSLV::name( mc::NLPSLV::Options().SOLVER ) << std::endl;

  ////////////////////////////////////////////////////////////////////////////////////////////
  std::vector<Problem> probs;

  probs.push_back( { "HS071", []( GO& M, mc::FFGraph& DAG ){
    std::vector<mc::FFVar> P(4); for( auto& p: P ) p.set( &DAG );
    M.set_dag( &DAG ); M.set_var( 4, P.data(), 1, 5, 0 );
    M.set_obj( mc::BASE_OPT::MIN, (P[0]*P[3])*(P[0]+P[1]+P[2])+P[2] );
    M.add_ctr( mc::BASE_OPT::GE, (P[0]*P[3])*P[1]*P[2]-25 );
    M.add_ctr( mc::BASE_OPT::EQ, sqr(P[0])+sqr(P[1])+sqr(P[2])+sqr(P[3])-40 );
  }, 1., 17.014017289,
  []( std::vector<double> const& p ){ return p[0]*p[3]*(p[0]+p[1]+p[2])+p[2]; },
  []( std::vector<double> const& p ){ return std::max( 25.-p[0]*p[1]*p[2]*p[3], std::fabs( p[0]*p[0]+p[1]*p[1]+p[2]*p[2]+p[3]*p[3]-40. ) ); } } );

  probs.push_back( { "QLIN", []( GO& M, mc::FFGraph& DAG ){
    mc::FFVar x( &DAG ), y( &DAG );
    M.set_dag( &DAG ); M.add_var( x, -1, 2 ); M.add_var( y, -1, 2 );
    M.set_obj( mc::BASE_OPT::MIN, pow(x,4) - y );
    M.add_ctr( mc::BASE_OPT::LE, pow(x,4)*y - 1 );
  }, 1., -2.,
  []( std::vector<double> const& p ){ return std::pow(p[0],4)-p[1]; },
  []( std::vector<double> const& p ){ return std::pow(p[0],4)*p[1]-1.; } } );

  // Maximization: x* = (6, 2/3); (1, 4) is another local solution
  probs.push_back( { "MAXBIL", []( GO& M, mc::FFGraph& DAG ){
    mc::FFVar x( &DAG ), y( &DAG );
    M.set_dag( &DAG ); M.add_var( x, 0, 6 ); M.add_var( y, 0, 4 );
    M.set_obj( mc::BASE_OPT::MAX, x + y );
    M.add_ctr( mc::BASE_OPT::LE, x*y - 4 );
  }, -1., 6.+4./6.,
  []( std::vector<double> const& p ){ return p[0]+p[1]; },
  []( std::vector<double> const& p ){ return p[0]*p[1]-4.; } } );

  // Mixed-integer: n integer in [0,3]; the optimum is computed by enumeration below
  auto const fint = []( double x, double n ){ return (x-1.5)*(x-1.5) + (n-1.6)*(n-1.6) - 0.5*x*n + std::exp(0.3*x); };
  double fintstar = 1e30;
  for( int n=0; n<=3; ++n )
    for( int k=0; k<=40000; ++k ){
      double const x = 4e-4*k/4.;
      if( x + n <= 4.5 ) fintstar = std::min( fintstar, fint( x, n ) );
    }
  probs.push_back( { "MIXINT", []( GO& M, mc::FFGraph& DAG ){
    mc::FFVar x( &DAG ), n( &DAG );
    M.set_dag( &DAG ); M.add_var( x, 0, 4 ); M.add_var( n, 0, 3, 1 );
    M.set_obj( mc::BASE_OPT::MIN, sqr(x-1.5) + sqr(n-1.6) - 0.5*x*n + exp(0.3*x) );
    M.add_ctr( mc::BASE_OPT::LE, x + n - 4.5 );
  }, 1., fintstar,
  [=]( std::vector<double> const& p ){ return fint( p[0], p[1] ); },
  []( std::vector<double> const& p ){ return std::max( p[0]+p[1]-4.5, std::fabs( p[1]-std::round(p[1]) ) ); } } );

  // Parameter p = 1: min (x-p)^2 + y s.t. x*y >= 1, i.e. min (x-1)^2 + 1/x
  double fparstar = 1e30;
  for( int k=0; k<=150000; ++k ){ double const x = 0.5 + 1e-5*k; fparstar = std::min( fparstar, (x-1.)*(x-1.) + 1./x ); }
  probs.push_back( { "PARAM", []( GO& M, mc::FFGraph& DAG ){
    mc::FFVar x( &DAG ), y( &DAG ), p( &DAG );
    M.set_dag( &DAG ); M.add_var( x, 0.5, 2 ); M.add_var( y, 0.5, 4 ); M.add_par( p );
    M.set_obj( mc::BASE_OPT::MIN, sqr(x-p) + y );
    M.add_ctr( mc::BASE_OPT::GE, x*y - 1 );
  }, 1., fparstar,
  []( std::vector<double> const& p ){ return (p[0]-1.)*(p[0]-1.) + p[1]; },
  []( std::vector<double> const& p ){ return 1.-p[0]*p[1]; }, { 1. } } );

  // Linear models: the local solver solves them with the MIP solver alone, and the NLP solver
  // tests the points and runs the local searches of the global search all the same.
  // LP: max x + 2y s.t. x + y <= 5, y - x <= 2 on [0,4]^2, at (1.5, 3.5)
  probs.push_back( { "LP", []( GO& M, mc::FFGraph& DAG ){
    mc::FFVar x( &DAG ), y( &DAG );
    M.set_dag( &DAG ); M.add_var( x, 0, 4 ); M.add_var( y, 0, 4 );
    M.set_obj( mc::BASE_OPT::MAX, x + 2*y );
    M.add_ctr( mc::BASE_OPT::LE, x + y - 5 ); M.add_ctr( mc::BASE_OPT::LE, y - x - 2 );
  }, -1., 8.5,
  []( std::vector<double> const& p ){ return p[0]+2.*p[1]; },
  []( std::vector<double> const& p ){ return std::max( p[0]+p[1]-5., p[1]-p[0]-2. ); } } );

  // MILP: min x - 2n s.t. x + n <= 4.5, x in [0.5,4], n integer in [0,3], at (0.5, 3)
  probs.push_back( { "MILP", []( GO& M, mc::FFGraph& DAG ){
    mc::FFVar x( &DAG ), n( &DAG );
    M.set_dag( &DAG ); M.add_var( x, 0.5, 4 ); M.add_var( n, 0, 3, 1 );
    M.set_obj( mc::BASE_OPT::MIN, x - 2*n );
    M.add_ctr( mc::BASE_OPT::LE, x + n - 4.5 );
  }, 1., -5.5,
  []( std::vector<double> const& p ){ return p[0]-2.*p[1]; },
  []( std::vector<double> const& p ){ return std::max( p[0]+p[1]-4.5, std::fabs( p[1]-std::round(p[1]) ) ); } } );

  // LPEXT: the LP above with its three functions in one FFDAGEXT operation
  probs.push_back( { "LPEXT", []( GO& M, mc::FFGraph& DAG ){
    std::vector<mc::FFVar> X( 2 ); for( auto& x: X ) x.set( &DAG );
    M.set_dag( &DAG ); M.add_var( X[0], 0, 4 ); M.add_var( X[1], 0, 4 );
    mc::DAGEXT<I> EXT( &DAG, X, { X[0] + 2*X[1], X[0] + X[1] - 5, X[1] - X[0] - 2 } );
    mc::FFDAGEXT<I> Op;
    std::vector<mc::FFVar> F = Op( X, &EXT );
    M.set_obj( mc::BASE_OPT::MAX, F[0] );
    M.add_ctr( mc::BASE_OPT::LE, F[1] ); M.add_ctr( mc::BASE_OPT::LE, F[2] );
  }, -1., 8.5,
  []( std::vector<double> const& p ){ return p[0]+2.*p[1]; },
  []( std::vector<double> const& p ){ return std::max( p[0]+p[1]-5., p[1]-p[0]-2. ); } } );

  // Pooling problem (Haverly 2): the local solver returns the optimum -600 with bounds violated
  // by about 1.5e-5, beyond FEASTOL = 1e-5 but within the relative tolerance FEASREL
  // Pooling problems (Haverly 2 and 3). Haverly 2: the local solver returns the optimum -600 with
  // bounds violated by about 1.5e-5, beyond FEASTOL = 1e-5 but within the relative tolerance
  // FEASREL. Haverly 3: with the multilinear elimination of RSBB, p = (3A+B)/(Px+Py) where Px+Py
  // can vanish; refused with MINLPBND.ELIMGSBND (on with RSBB), and otherwise relaxations that fail where it does
  auto const haverly = []( int const v ){
    double const costA = ( v == 3? 13.: 6. ), xmax = ( v == 2? 600.: 100. );
    return Problem{ "HAVERLY" + std::to_string( v ), [=]( GO& M, mc::FFGraph& DAG ){
      std::vector<mc::FFVar> X(9); for( auto& x: X ) x.set( &DAG );
      auto &A = X[0], &B = X[1], &Cx = X[2], &Cy = X[3], &Px = X[4], &Py = X[5], &x = X[6], &y = X[7], &p = X[8];
      M.set_dag( &DAG );
      for( unsigned i=0; i<6; ++i ) M.add_var( X[i], 0, 800 );
      M.add_var( x, 0, xmax ); M.add_var( y, 0, 200 ); M.add_var( p, 1, 3 );
      M.set_obj( mc::BASE_OPT::MIN, costA*A + 16*B + 10*(Cx+Cy) - 9*x - 15*y );
      M.add_ctr( mc::BASE_OPT::EQ, Px + Py - A - B );
      M.add_ctr( mc::BASE_OPT::EQ, x - Px - Cx );
      M.add_ctr( mc::BASE_OPT::EQ, y - Py - Cy );
      M.add_ctr( mc::BASE_OPT::EQ, p*(Px+Py) - 3*A - B );
      M.add_ctr( mc::BASE_OPT::LE, p*Px + 2*Cx - 2.5*x );
      M.add_ctr( mc::BASE_OPT::LE, p*Py + 2*Cy - 1.5*y );
    }, 1., ( v == 2? -600.: -400. ),
    [=]( std::vector<double> const& w ){ return costA*w[0] + 16*w[1] + 10*(w[2]+w[3]) - 9*w[6] - 15*w[7]; },
    [=]( std::vector<double> const& w ){
      double const ub[9] = { 800, 800, 800, 800, 800, 800, xmax, 200, 3 }, lb[9] = { 0, 0, 0, 0, 0, 0, 0, 0, 1 };
      double e = 0.;
      for( unsigned i=0; i<9; ++i ) e = std::max( { e, lb[i]-w[i], w[i]-ub[i] } );
      return std::max( { e, std::fabs( w[4]+w[5]-w[0]-w[1] ), std::fabs( w[6]-w[4]-w[2] ), std::fabs( w[7]-w[5]-w[3] ),
                         std::fabs( w[8]*(w[4]+w[5])-3*w[0]-w[1] ), w[8]*w[4]+2*w[2]-2.5*w[6], w[8]*w[5]+2*w[3]-1.5*w[7] } ); } };
  };
  Problem const haverly2 = haverly( 2 ), haverly3 = haverly( 3 );

  ////////////////////////////////////////////////////////////////////////////////////////////
  std::cout << "\n=== GLOBAL SEARCH" << std::endl;
  for( int strategy=OPT::NCVX; strategy<=OPT::RSBB; ++strategy ){
    if( only >= 0 && only != strategy ) continue;
    if( strategy == OPT::NCVX && solver != MIP::GUROBI ) continue; // refusal checked below
    for( auto const& P : probs ) solve( P, strategy );
  }

  ////////////////////////////////////////////////////////////////////////////////////////////
  std::cout << "\n=== VARIANTS" << std::endl;
  if( only < 0 || only == OPT::PWREF ){
    solve( probs[0], OPT::PWREF, []( GO& M ){ M.options.PRESOLVE = 2; }, " with PRESOLVE = 2" );
    solve( probs[0], OPT::PWREF, []( GO& M ){ M.options.PRESOLVE = 0; M.options.CVATOL = M.options.CVRTOL = 1e-3; },
           " with PRESOLVE = 0, tolerances 1e-3" );
    // NLP solver of the local search, selected with set_nlp_solver: every one compiled in that takes constraints
    for( int s=mc::NLPSLV::SNOPT; s<=mc::NLPSLV::SLSQP; ++s ){
      auto const slv = (mc::NLPSLV::SOLVER_TYPE)s;
      if( !mc::NLPSLV::available( slv ) ) continue;
      solve( probs[0], OPT::PWREF, [slv]( GO& M ){ M.options.set_nlp_solver( slv ); },
             " with set_nlp_solver( " + mc::NLPSLV::name( slv ) + " )" );
    }
    solve( probs[0], OPT::PWREF, []( GO& M ){ M.options.REFORM = 4; M.options.REDCUTS = 1; }, " with REFORM = 4, REDCUTS = 1" );
    solve( probs[0], OPT::PWREF, []( GO& M ){ M.options.CUTINC = true; M.options.BKPTINC = true; }, " with CUTINC, BKPTINC" );
    solve( probs[0], OPT::PWREF, []( GO& M ){ M.options.MINLPBND.MIPSLV.SAFEBND = M.options.MINLPPRE.MIPSLV.SAFEBND = MIP::NOSAFE; },
           " without safe bounds" );
    solve( probs[0], OPT::PWREF, []( GO& M ){ M.options.BKPTINC = false; M.options.MINLPBND.OBBTCONT = false; },
           " without BKPTINC, bound tightening on the relaxation with partitions" );
    solve( probs[0], OPT::PWREF, []( GO& M ){ M.options.MINLPBND.BKPTDELTA = 10.; M.options.MINLPBND.BKPTVARS = M.options.MINLPBND.MODELVARS; },
           " with BKPTDELTA = 10, BKPTVARS = MODELVARS" );
    solve( probs[0], OPT::PWREF, []( GO& M ){ M.options.MINLPBND.BKPTVARS = M.options.MINLPBND.ORIGVARS; M.options.MAXITER = 30; },
           " with BKPTVARS = ORIGVARS" );
    solve( haverly2, OPT::PWREF, []( GO& M ){ M.options.MAXITER = 20; } );
    solve( haverly2, OPT::PWREF, []( GO& M ){ M.options.MAXITER = 20; M.options.PRESOLVE = 0; }, " with PRESOLVE = 0" );
  }
  if( !parallel )
    std::cout << "        branch-and-bound on 2 threads with IPOPT and MUMPS: run on one thread (MUMPS is not thread-safe in this Ipopt version)" << std::endl;
  if( only < 0 || only == OPT::FSBB ){
    solve( probs[0], OPT::FSBB, []( GO& M ){ M.options.SBBTHREADS = 2; }, " on 2 threads" );
    solve( probs[3], OPT::FSBB, []( GO& M ){ M.options.SBBTHREADS = 2; }, " on 2 threads" );
    // The model as it is read (REFORM = -1; the default 0 rewrites it without auxiliary variables)
    solve( probs[0], OPT::FSBB, []( GO& M ){ M.options.REFORM = -1; }, " with REFORM = -1, the model as it is read" );
    solve( probs[3], OPT::FSBB, []( GO& M ){ M.options.REFORM = -1; }, " with REFORM = -1, the model as it is read" );
    // Strong branching in the first levels of the tree: on every variable; at every depth on two
    // variables at most, with no bound tightening in the children bounded; on 2 threads
    solve( probs[0], OPT::FSBB, []( GO& M ){ M.options.STGBCHDEPTH = 3; }, " with strong branching" );
    solve( probs[0], OPT::FSBB, []( GO& M ){ M.options.STGBCHDEPTH = 100; M.options.STGBCHVMAX = 2; M.options.STGBCHDRMAX = 0; },
           " with strong branching at every depth on 2 variables, no bound tightening" );
    solve( probs[3], OPT::FSBB, []( GO& M ){ M.options.PRESOLVE = 0; M.options.STGBCHDEPTH = 3; }, " with strong branching, no presolve" );
    solve( probs[0], OPT::FSBB, []( GO& M ){ M.options.STGBCHDEPTH = 3; M.options.SBBTHREADS = 2; }, " with strong branching on 2 threads" );
    // Branching variables from the violation scores: shares by width, in equal parts, on 2 threads,
    // with strong branching on the best two
    solve( probs[0], OPT::FSBB, []( GO& M ){ M.options.BCHVAR = OPT::VIOL; }, " with BCHVAR = VIOL" );
    solve( probs[0], OPT::FSBB, []( GO& M ){ M.options.BCHVAR = OPT::RGREL; }, " with BCHVAR = RGREL" );
    solve( probs[3], OPT::FSBB, []( GO& M ){ M.options.BCHVAR = OPT::RGREL; M.options.SBBTHREADS = 2; }, " with BCHVAR = RGREL on 2 threads" );
    solve( probs[0], OPT::FSBB, []( GO& M ){ M.options.BCHVAR = OPT::VIOL; M.options.BCHVIOLSPLIT = OPT::UNIFORM; },
           " with BCHVAR = VIOL, BCHVIOLSPLIT = UNIFORM" );
    solve( probs[3], OPT::FSBB, []( GO& M ){ M.options.BCHVAR = OPT::VIOL; M.options.SBBTHREADS = 2; }, " with BCHVAR = VIOL on 2 threads" );
    solve( probs[0], OPT::FSBB, []( GO& M ){ M.options.BCHVAR = OPT::VIOL; M.options.STGBCHDEPTH = 3; M.options.STGBCHVMAX = 2; },
           " with BCHVAR = VIOL, strong branching on 2 variables" );
    // Reliability branching: reliability 4 on 8 candidates; reliability 1, product scores; with the
    // violation scores; on 2 threads
    solve( probs[0], OPT::FSBB, []( GO& M ){ M.options.BCHRELIAB = 4; M.options.STGBCHVMAX = 8; }, " with reliability branching" );
    solve( probs[3], OPT::FSBB, []( GO& M ){ M.options.BCHRELIAB = 1; M.options.BCHSCORE = OPT::PRODUCT; }, " with reliability branching, product scores" );
    solve( probs[0], OPT::FSBB, []( GO& M ){ M.options.BCHRELIAB = 4; M.options.BCHVAR = OPT::VIOL; }, " with reliability branching, BCHVAR = VIOL" );
    solve( probs[3], OPT::FSBB, []( GO& M ){ M.options.BCHRELIAB = 4; M.options.SBBTHREADS = 2; }, " with reliability branching on 2 threads" );
    solve( probs[0], OPT::FSBB, []( GO& M ){ M.options.MINLPBND.RELAXMETH = { M.options.MINLPBND.DRL, M.options.MINLPBND.SCDRL };
                                               M.options.MINLPBND.SCMODPROP = 3; }, " with DRL+SCDRL" );
    // Chebyshev-derived cuts on their own: the ranges of the functions are those of each node
    solve( probs[0], OPT::FSBB, []( GO& M ){ M.options.MINLPBND.RELAXMETH = { M.options.MINLPBND.SCDRL };
                                               M.options.MINLPBND.SCMODPROP = 2; }, " with SCDRL alone" );
    solve( probs[0], OPT::FSBB, []( GO& M ){ M.options.MINLPBND.RELAXMETH = { M.options.MINLPBND.SCQ };
                                               M.options.MINLPBND.SCMODPROP = 2; }, " with SCQ alone" );
    solve( haverly2, OPT::FSBB );
    solve( haverly3, OPT::FSBB );
    // Elimination of variables before a search in the space of the remaining ones: with FSBB,
    // through the linear constraints only
    solve( haverly2, OPT::FSBB, []( GO& M ){ M.options.REDUCE = 2; }, " with REDUCE = 2" );
  }
  if( only < 0 || only == OPT::RSBB ){
    solve( probs[0], OPT::RSBB, []( GO& M ){ M.options.SBBTHREADS = 2; }, " on 2 threads" );
    solve( haverly2, OPT::RSBB );
    solve( haverly3, OPT::RSBB );
    solve( haverly3, OPT::RSBB, []( GO& M ){ M.options.MINLPBND.ELIMGSBND = false; M.options.PRESOLVE = 0; },
           " without the invertibility check in the elimination, nor presolve" );
    // Branching variables from the violation scores of the results of the reduced-space operation
    solve( haverly2, OPT::RSBB, []( GO& M ){ M.options.BCHVAR = OPT::VIOL; }, " with BCHVAR = VIOL" );
    solve( haverly3, OPT::RSBB, []( GO& M ){ M.options.BCHVAR = OPT::VIOL; M.options.SBBTHREADS = 2; }, " with BCHVAR = VIOL on 2 threads" );
    // Choice among eliminations of as many variables (MINLPBND.ELIMLINPREF): Py, which enters a bilinear
    // term, could go through the balance Px+Py = A+B, or A or B through p(Px+Py) = 3A+B, after which
    // the search does not converge within the time limit; A or B through the balance does. With Px
    // kept, the selection without the preference is Py through the balance with HiGHS (and with CPLEX
    // without any variable kept); with A, or B and Cx, kept, the selection of the earlier two-pass
    // elimination (linear inversions first) went wrong. V0...V8 are A, B, Cx, Cy, Px, Py, x, y, p
    solve( haverly2, OPT::RSBB, []( GO& M ){ M.options.MINLPBND.ELIMVARKEEP = { "V4" }; }, " with Px kept from elimination" );
    solve( haverly2, OPT::RSBB, []( GO& M ){ M.options.MINLPBND.ELIMVARKEEP = { "V1", "V2" }; }, " with B and Cx kept from elimination" );
    solve( haverly2, OPT::RSBB, []( GO& M ){ M.options.MINLPBND.ELIMVARKEEP = { "V0" }; }, " with A kept from elimination" );
  }
  if( ( only < 0 || only == OPT::NCVX ) && solver == MIP::GUROBI )
    solve( probs[0], OPT::NCVX, []( GO& M ){ M.options.MINLPBND.POLY.DCCUTS = M.options.MINLPBND.SCPOLY.DCCUTS = 1; }, " with DC cuts" );

  // One object for several searches: options reset to another strategy, then setup again
  if( only < 0 ){
    mc::FFGraph DAG; GO M; std::ostringstream os;
    probs[0].build( M, DAG );
    bool ok = true, counted = true; std::ostringstream res, cnt;
    for( int strategy : { OPT::PWREF, OPT::FSBB, OPT::PWREF } ){
      setopt( M, strategy ); M.setup();
      int stat = M.presolve( nullptr, nullptr, nullptr, os );
      if( stat == GO::SUCCESSFUL ) stat = M.optimize( os );
      // relaxations counted with PWREF, nodes with FSBB, and nothing left of the search before
      cnt << " " << OPT::name( strategy ) << " " << M.iterations() << "/" << M.nodes();
      if( strategy == OPT::PWREF? ( M.iterations() < 1 || M.nodes() != 0 ): ( M.iterations() != 0 || M.nodes() < 1 ) ) counted = false;
      res << " " << OPT::name( strategy ) << " " << M.get_incumbent_value() << "/" << M.get_best_bound();
      if( stat != GO::SUCCESSFUL || std::fabs( M.get_incumbent_value() - probs[0].fstar ) > 1e-4
       || M.get_best_bound() > probs[0].fstar + 1e-4 || M.get_best_bound() < probs[0].fstar - 5e-3 ) ok = false;
    }
    // then a search whose local solver finds nothing: no incumbent left over from the earlier ones
    setopt( M, OPT::PWREF ); M.options.MAXITER = 1; M.options.MINLPSLV.NLPSLV.MAXITER = 0; M.options.MINLPSLV.MSLOC = 1;
    M.setup();
    int stat = M.presolve( nullptr, nullptr, nullptr, os );
    if( stat == GO::SUCCESSFUL ) stat = M.optimize( os );
    bool const clean = M.get_incumbent().x.empty()? M.get_incumbent_value() >= mc::BASE_OPT::INF: M.get_incumbent_value() >= probs[0].fstar - 1e-4;
    MINLGO_CHECK( ok && clean && M.get_best_bound() <= probs[0].fstar + 1e-4,
           "HS071, one object for PWREF, FSBB, PWREF (incumbent/bound):" << res.str() << "; then with a local solver stopped at once: status "
           << stat << ", incumbent " << M.get_incumbent_value() << ( M.get_incumbent().x.empty()? " (none)": "" ) );
    MINLGO_CHECK( counted && M.iterations() == 1 && M.nodes() == 0,
           "and their counters (relaxations/nodes):" << cnt.str() << "; then PWREF with MAXITER = 1: " << M.iterations() << "/" << M.nodes() );

    // The statistics are those of one solve, not of the four above: setup starts them anew, and
    // presolve starts from the time of the setup. The time limit is counted from them
    auto const elapsed = []( std::chrono::steady_clock::time_point const& t0 )
      { return std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count(); };
    auto const sec = [&M]( std::chrono::microseconds const& t ){ return M.stats.to_time( t ); };
    double const tprev = sec( M.stats.walltime_all );
    setopt( M, OPT::FSBB );
    auto t0 = std::chrono::steady_clock::now();
    M.setup();
    bool const anew = std::fabs( sec( M.stats.walltime_all ) - sec( M.stats.walltime_setup ) ) <= 1e-4 && M.stats.walltime_preproc.count() == 0
                   && M.stats.walltime_slvloc.count() == 0 && M.stats.walltime_slvrel.count() == 0;
    auto const tsetup = M.stats.walltime_setup;
    stat = M.presolve( nullptr, nullptr, nullptr, os );
    if( stat == GO::SUCCESSFUL ) stat = M.optimize( os );
    double const tall = sec( M.stats.walltime_all ), tel = elapsed( t0 );
    MINLGO_CHECK( stat == GO::SUCCESSFUL && tprev > 0. && anew && tall > 0. && tall <= tel + 1e-3,
           "HS071, a fifth solve on that object: statistics started anew by setup, total " << std::fixed << std::setprecision(3)
           << tall << " s for " << tel << " s elapsed (" << tprev << " s for the solve before)" << std::defaultfloat );
    stat = M.presolve( nullptr, nullptr, nullptr, os );
    MINLGO_CHECK( stat == GO::SUCCESSFUL && M.stats.walltime_setup == tsetup
        && std::fabs( sec( M.stats.walltime_all ) - sec( tsetup ) - sec( M.stats.walltime_preproc ) ) <= 1e-3,
           "HS071, presolve again without setup: a new solve, with the time of the setup kept ("
           << std::fixed << std::setprecision(3) << sec( M.stats.walltime_all ) << " s in total)" << std::defaultfloat );
  }

  ////////////////////////////////////////////////////////////////////////////////////////////
  std::cout << "\n=== REFUSALS AND INFEASIBLE MODELS" << std::endl;
  {
    // NCVX with a MIP solver other than GUROBI
    for( int s=MIP::GUROBI; s<=MIP::HIGHS; ++s ){
      auto const slv = (MIP::SOLVER_TYPE)s;
      if( slv == MIP::GUROBI || !MIP::available( slv ) ) continue;
      mc::FFGraph DAG; GO M; std::ostringstream os;
      probs[1].build( M, DAG ); setopt( M, OPT::NCVX ); M.options.set_mip_solver( slv );
      M.setup();
      int const pre = M.presolve( nullptr, nullptr, nullptr, os );
      bool refused = false; std::string msg;
      try{ M.optimize( os ); }
      catch( GO::Exceptions& e ){ refused = ( e.ierr() == GO::Exceptions::SOLVER ); msg = e.what(); }
      MINLGO_CHECK( pre == GO::SUCCESSFUL && refused && msg.find( "NCVX" ) != std::string::npos && msg.find( MIP::name( slv ) ) != std::string::npos,
             "NCVX refused with " << MIP::name( slv ) << " after a successful presolve: " << msg );
    }

    // A model that holds an FFDAGEXT operation, with a strategy that does not branch: the relaxation
    // of the operation is valid, but is made from the ranges of its operands, which the breakpoints
    // of PWREF do not refine. PWREF then returns the incumbent and a valid bound, with the gap
    // closed (SUCCESSFUL) or not (INTERRUPTED) -- whether the operation comes from the elimination
    // of variables in presolve (REDUCE) or from the model -- and displays no warning: the bound of
    // a model with external operations may stall, as documented. With AUX among its relaxation
    // methods, the expression tree of the operation is expanded in the relaxation, and the MIP
    // solver of NCVX is given its terms
    auto const valid = []( GO& M, int const stat, double const fstar ){
      // for a minimization: incumbent and bound on either side of the optimum, SUCCESSFUL only with the gap closed
      double const finc = M.get_incumbent_value(), fbnd = M.get_best_bound(), tol = 1e-5 * ( 1. + std::fabs( fstar ) ),
                   gap = 1.5 * std::max( M.options.CVATOL, M.options.CVRTOL * std::fabs( fstar ) );
      return ( stat == GO::SUCCESSFUL || stat == GO::INTERRUPTED ) && finc >= fstar - 10.*tol && fbnd <= fstar + tol
          && ( stat != GO::SUCCESSFUL || finc - fbnd <= gap );
    };
    auto const quiet = []( std::ostringstream const& os ){ return os.str().find( "WARNING" ) == std::string::npos; };
    if( only < 0 || only == OPT::PWREF ){
      mc::FFGraph DAG; GO M; std::ostringstream os;
      haverly2.build( M, DAG ); setopt( M, OPT::PWREF ); M.options.REDUCE = 2; M.options.DISPLEVEL = 1;
      M.options.MINLPBND.DISPLEVEL = 1; // the elimination displays the variables that remain
      M.setup();
      int stat = M.presolve( nullptr, nullptr, nullptr, os );
      bool const pre = ( stat == GO::SUCCESSFUL ), elim = ( os.str().find( "# INDEPENDENT VARIABLES:" ) != std::string::npos );
      if( pre ) stat = M.optimize( os );
      MINLGO_CHECK( pre && elim && valid( M, stat, haverly2.fstar ) && quiet( os ),
             "HAVERLY2, PWREF with REDUCE = 2: variables eliminated in presolve, no warning, status " << stat
             << ", incumbent " << M.get_incumbent_value() << ", valid bound " << M.get_best_bound() );
      // nothing to eliminate: REDUCE is of no consequence
      mc::FFGraph DAG0; GO M0; std::ostringstream os0;
      probs[0].build( M0, DAG0 ); setopt( M0, OPT::PWREF ); M0.options.REDUCE = 2; M0.options.DISPLEVEL = 1;
      M0.setup();
      stat = M0.presolve( nullptr, nullptr, nullptr, os0 );
      if( stat == GO::SUCCESSFUL ) stat = M0.optimize( os0 );
      MINLGO_CHECK( stat == GO::SUCCESSFUL && valid( M0, stat, probs[0].fstar ) && quiet( os0 ),
             "HS071, PWREF with REDUCE = 2, no variable to eliminate: status " << stat << ", incumbent " << M0.get_incumbent_value()
             << ", bound " << M0.get_best_bound() );
    }
    // min (x-2)^2 + (y-1)^2 + 0.3 x y s.t. x y <= 2, with the two functions in one FFDAGEXT operation
    {
      auto const build = []( GO& M, mc::FFGraph& DAG, bool const aux ){
        std::vector<mc::FFVar> X( 2 ); for( auto& x: X ) x.set( &DAG );
        M.set_dag( &DAG ); M.add_var( X[0], 0.5, 4 ); M.add_var( X[1], 0.5, 4 );
        mc::DAGEXT<I> EXT( &DAG, X, { sqr(X[0]-2.) + sqr(X[1]-1.) + 0.3*X[0]*X[1], X[0]*X[1] - 2. } );
        mc::FFDAGEXT<I> Op;
        if( aux ) Op.options.RELAX = { Op.options.AUX };
        std::vector<mc::FFVar> F = Op( X, &EXT );
        M.set_obj( mc::BASE_OPT::MIN, F[0] ); M.add_ctr( mc::BASE_OPT::LE, F[1] );
      };
      // the objective is convex, and its stationary point satisfies the constraint: x y = 1.36
      double const yopt = 1.4/1.955, xopt = 2. - 0.15*yopt,
                   fopt = (xopt-2.)*(xopt-2.) + (yopt-1.)*(yopt-1.) + 0.3*xopt*yopt;
      for( int strategy : { OPT::FSBB, OPT::PWREF } ){
        if( only >= 0 && only != strategy ) continue;
        mc::FFGraph DAG; GO M; std::ostringstream os;
        build( M, DAG, false ); setopt( M, strategy ); M.options.DISPLEVEL = 1; M.setup();
        int stat = M.presolve( nullptr, nullptr, nullptr, os );
        bool const pre = ( stat == GO::SUCCESSFUL );
        if( pre ) stat = M.optimize( os );
        MINLGO_CHECK( pre && valid( M, stat, fopt ) && quiet( os ) && ( strategy == OPT::PWREF || stat == GO::SUCCESSFUL ),
               "model given with an FFDAGEXT operation, " << OPT::name( strategy ) << ": no warning, status " << stat
               << ", incumbent " << M.get_incumbent_value() << ", valid bound " << M.get_best_bound() << " for the optimum " << fopt );
      }
      // the same with AUX, then NCVX (GUROBI) without and with AUX: the latter closes the gap
      for( auto const& [strategy,aux] : { std::make_pair( (int)OPT::PWREF, true ), std::make_pair( (int)OPT::NCVX, false ), std::make_pair( (int)OPT::NCVX, true ) } ){
        if( ( only >= 0 && only != strategy ) || ( strategy == OPT::NCVX && solver != MIP::GUROBI ) ) continue;
        mc::FFGraph DAG; GO M; std::ostringstream os;
        build( M, DAG, aux ); setopt( M, strategy ); M.options.DISPLEVEL = 1; M.setup();
        int stat = M.presolve( nullptr, nullptr, nullptr, os );
        bool const pre = ( stat == GO::SUCCESSFUL );
        if( pre ) stat = M.optimize( os );
        MINLGO_CHECK( pre && valid( M, stat, fopt ) && quiet( os ) && ( !( strategy == OPT::NCVX && aux ) || stat == GO::SUCCESSFUL ),
               "model given with an FFDAGEXT operation relaxed " << ( aux? "with": "without" ) << " AUX, " << OPT::name( strategy )
               << ": no warning, status " << stat
               << ", incumbent " << M.get_incumbent_value() << ", valid bound " << M.get_best_bound() << " for the optimum " << fopt );
      }
    }

    // Limit on the relaxations of PWREF and NCVX (MAXITER). PWREF: 1 stops the search after the
    // first relaxation, not converged, and 0 is no limit. NCVX: 0 is taken as 1, its single relaxation
    if( only < 0 || only == OPT::PWREF ){
      int stat[2]; unsigned iter[2]; double fbnd[2];
      for( unsigned k=0; k<2; ++k ){
        mc::FFGraph DAG; GO M; std::ostringstream os;
        probs[0].build( M, DAG ); setopt( M, OPT::PWREF ); M.options.MAXITER = 1-k; M.setup();
        stat[k] = M.presolve( nullptr, nullptr, nullptr, os );
        if( stat[k] == GO::SUCCESSFUL ) stat[k] = M.optimize( os );
        iter[k] = M.iterations(); fbnd[k] = M.get_best_bound();
      }
      MINLGO_CHECK( stat[0] == GO::INTERRUPTED && iter[0] == 1 && fbnd[0] <= probs[0].fstar - 1e-2
                 && stat[1] == GO::SUCCESSFUL && iter[1] >= 2 && std::fabs( fbnd[1] - probs[0].fstar ) <= 5e-3,
             "HS071, PWREF with MAXITER = 1: status " << stat[0] << " after " << iter[0] << " relaxation, bound " << fbnd[0]
             << "; with MAXITER = 0, no limit: status " << stat[1] << " after " << iter[1] << " relaxations, bound " << fbnd[1] );
    }
    if( ( only < 0 || only == OPT::NCVX ) && solver == MIP::GUROBI ){
      mc::FFGraph DAG; GO M; std::ostringstream os;
      probs[0].build( M, DAG ); setopt( M, OPT::NCVX ); M.options.MAXITER = 0; M.setup();
      int stat = M.presolve( nullptr, nullptr, nullptr, os );
      if( stat == GO::SUCCESSFUL ) stat = M.optimize( os );
      MINLGO_CHECK( stat == GO::SUCCESSFUL && M.iterations() == 1 && std::fabs( M.get_best_bound() - probs[0].fstar ) <= 5e-3,
             "HS071, NCVX with MAXITER = 0, taken as 1: status " << stat << " after " << M.iterations() << " relaxation, bound " << M.get_best_bound() );
    }

    // NLP solver that is not compiled in
    for( int s=mc::NLPSLV::SNOPT; s<=mc::NLPSLV::TORCH; ++s ){
      auto const slv = (mc::NLPSLV::SOLVER_TYPE)s;
      if( mc::NLPSLV::available( slv ) ) continue;
      mc::FFGraph DAG; GO M;
      probs[1].build( M, DAG ); setopt( M, OPT::PWREF ); M.options.set_nlp_solver( slv );
      bool refused = false; std::string msg;
      try{ M.setup(); }
      catch( mc::NLPSLV::Exceptions& e ){ refused = true; msg = e.what(); }
      MINLGO_CHECK( refused, "set_nlp_solver( " << mc::NLPSLV::name( slv ) << " ), a solver not compiled in: refused at setup: " << msg );
    }

    // Calls out of order
    {
      mc::FFGraph DAG; GO M; std::ostringstream os;
      probs[1].build( M, DAG ); setopt( M, OPT::PWREF );
      bool r1 = false, r2 = false;
      try{ M.presolve( nullptr, nullptr, nullptr, os ); } catch( GO::Exceptions& e ){ r1 = ( e.ierr() == GO::Exceptions::SETUP ); }
      M.setup();
      try{ M.optimize( os ); } catch( GO::Exceptions& e ){ r2 = ( e.ierr() == GO::Exceptions::SETUP ); }
      MINLGO_CHECK( r1 && r2 && M.get_status() == GO::ABORTED, "presolve before setup and optimize before presolve refused; status ABORTED before any solve" );
    }

    // Missing parameter values
    {
      mc::FFGraph DAG; GO M; std::ostringstream os;
      probs[4].build( M, DAG ); setopt( M, OPT::PWREF ); M.setup();
      bool refused = false;
      try{ M.presolve( nullptr, nullptr, nullptr, os ); } catch( GO::Exceptions& e ){ refused = ( e.ierr() == GO::Exceptions::PARAM ); }
      MINLGO_CHECK( refused, "presolve without the parameter values refused" );
    }

    // Invalid strategy
    {
      mc::FFGraph DAG; GO M; std::ostringstream os;
      probs[1].build( M, DAG ); setopt( M, OPT::PWREF ); M.setup(); M.presolve( nullptr, nullptr, nullptr, os );
      M.options.STRATEGY = 7;
      bool refused = false;
      try{ M.optimize( os ); } catch( GO::Exceptions& e ){ refused = ( e.ierr() == GO::Exceptions::STRATEGY ); }
      MINLGO_CHECK( refused, "unknown strategy refused" );
    }

    // Infeasible models: by bound propagation, and by the relaxation
    for( int strategy : { OPT::PWREF, OPT::FSBB } ){
      if( only >= 0 && only != strategy ) continue;
      mc::FFGraph DAG; GO M; std::ostringstream os;
      mc::FFVar x( &DAG ), y( &DAG );
      M.set_dag( &DAG ); M.add_var( x, 0, 1 ); M.add_var( y, 0, 1 );
      M.set_obj( mc::BASE_OPT::MIN, x + y );
      M.add_ctr( mc::BASE_OPT::GE, x*y - 2 );
      setopt( M, strategy ); M.setup();
      int stat = M.presolve( nullptr, nullptr, nullptr, os );
      if( stat == GO::SUCCESSFUL ) stat = M.optimize( os );
      MINLGO_CHECK( stat == GO::INFEASIBLE && M.get_incumbent().x.empty(),
             "x*y >= 2 on the unit box, " << OPT::name( strategy ) << ": status INFEASIBLE, no incumbent" );
    }
    for( int strategy : { OPT::PWREF, OPT::FSBB } ){
      if( only >= 0 && only != strategy ) continue;
      mc::FFGraph DAG; GO M; std::ostringstream os;
      mc::FFVar x( &DAG ), y( &DAG );
      M.set_dag( &DAG ); M.add_var( x, -1, 1 ); M.add_var( y, -1, 1 );
      M.set_obj( mc::BASE_OPT::MIN, x - y );
      M.add_ctr( mc::BASE_OPT::GE, sqr(x) + sqr(y) - 1.5 );   // feasible near the corners only
      M.add_ctr( mc::BASE_OPT::LE, sqr(x) + sqr(y) - 1.2 );   // which this one excludes
      setopt( M, strategy ); M.options.PRESOLVE = 0; M.setup();
      int stat = M.presolve( nullptr, nullptr, nullptr, os );
      if( stat == GO::SUCCESSFUL ) stat = M.optimize( os );
      MINLGO_CHECK( stat == GO::INFEASIBLE && M.get_incumbent().x.empty(),
             "1.5 <= x^2+y^2 <= 1.2, " << OPT::name( strategy ) << ": status INFEASIBLE, no incumbent" );
    }

    // Reduction constraints: REDCUTS set in the code gives the order of the search and its sign the
    // divisions, as when it is read from an option file. Model 1 has one reduction constraint at
    // order 2, x1*y*(x1 + x2 - 1), and none at order 1; model 2 has one with a division,
    // (FT*x1 + FT*x2 - FT)/FT, and none without. The optimum is the same with and without them
    if( only < 0 || only == OPT::FSBB ){
      // found: 1 reduction constraint, 0 none detected, -1 no search
      struct RED { int stat, found; double finc, fbnd; };
      auto run = [&]( int const model, int const redcuts ){
        mc::FFGraph DAG; GO M; std::ostringstream os;
        if( model == 1 ){
          mc::FFVar x1( &DAG ), x2( &DAG ), y( &DAG );
          M.set_dag( &DAG ); M.add_var( x1, 0.1, 2 ); M.add_var( x2, 0.1, 2 ); M.add_var( y, 0.1, 2 );
          M.set_obj( mc::BASE_OPT::MIN, y - x1 );
          M.add_ctr( mc::BASE_OPT::EQ, x1 + x2 - 1 );
          M.add_ctr( mc::BASE_OPT::GE, x1*x1*y + 2*x1*x2*y - x1*y - 0.2 );
        }
        else{
          mc::FFVar FT( &DAG ), F1( &DAG ), F2( &DAG ), x1( &DAG ), x2( &DAG );
          M.set_dag( &DAG );
          for( auto const& v : { FT, F1, F2, x1, x2 } ) M.add_var( v, 0.1, 10 );
          M.set_obj( mc::BASE_OPT::MIN, F1 + F2 - 2*FT );
          M.add_ctr( mc::BASE_OPT::EQ, x1*FT - F1 ); M.add_ctr( mc::BASE_OPT::EQ, x2*FT - F2 );
          M.add_ctr( mc::BASE_OPT::EQ, x1*FT + x2*FT - FT );
        }
        setopt( M, OPT::FSBB ); M.options.REDCUTS = redcuts; M.options.MINLPBND.DISPLEVEL = 1; M.setup();
        int stat = M.presolve( nullptr, nullptr, nullptr, os );
        if( stat == GO::SUCCESSFUL ) stat = M.optimize( os );
        std::string const out = os.str();
        int const found = out.find( "# 1 REDUCTION CONSTRAINT\n" ) != std::string::npos? 1:
                          out.find( "# SEARCHING REDUCTION CONSTRAINTS\n# NONE DETECTED\n" ) != std::string::npos? 0: -1;
        return RED{ stat, found, M.get_incumbent_value(), M.get_best_bound() };
      };
      auto solved = [&]( RED const& r, double const fopt ){
        return r.stat == GO::SUCCESSFUL && std::fabs( r.finc - fopt ) <= 2e-4*( 1. + std::fabs( fopt ) ) && r.fbnd <= fopt + 1e-5*( 1. + std::fabs( fopt ) ); };
      // model 1: y = 0.2/(x1 (1-x1)) at the optimum
      double fopt1 = 1e30;
      for( int k=0; k<=80000; ++k ){
        double const x = 0.1 + 1e-5*k, y = 0.2/(x*(1.-x));
        if( y <= 2. ) fopt1 = std::min( fopt1, y - x );
      }
      RED const r10 = run( 1, 0 ), r11 = run( 1, 1 ), r12 = run( 1, 2 );
      MINLGO_CHECK( r10.found == -1 && r11.found == 0 && r12.found == 1 && solved( r10, fopt1 ) && solved( r11, fopt1 ) && solved( r12, fopt1 ),
             "REDCUTS set in the code, model 1: no search with 0, none found with 1, one reduction constraint with 2; incumbents "
             << r10.finc << ", " << r11.finc << ", " << r12.finc << " for the optimum " << fopt1 );
      RED const r20 = run( 2, 0 ), r21 = run( 2, 1 ), r2m1 = run( 2, -1 );
      MINLGO_CHECK( r20.found == -1 && r21.found == 0 && r2m1.found == 1 && solved( r20, -10. ) && solved( r21, -10. ) && solved( r2m1, -10. ),
             "REDCUTS set in the code, model 2: none found with 1, one reduction constraint with -1 (divisions); incumbents "
             << r20.finc << ", " << r21.finc << ", " << r2m1.finc << " for the optimum -10" );
    }

    // Bound of the nodes fathomed within the tolerances: the reported bound is below the incumbent
    if( only < 0 || only == OPT::FSBB ){
      mc::FFGraph DAG; GO M; std::ostringstream os;
      probs[0].build( M, DAG ); setopt( M, OPT::FSBB ); M.options.CVATOL = M.options.CVRTOL = 1e-2; M.options.PRESOLVE = 0;
      M.setup(); M.presolve( nullptr, nullptr, nullptr, os );
      int const stat = M.optimize( os );
      MINLGO_CHECK( stat == GO::SUCCESSFUL && M.get_best_bound() <= probs[0].fstar + 1e-5
          && M.get_best_bound() < M.get_incumbent_value() - 1e-6
          && M.get_incumbent_value() - M.get_best_bound() <= 1.5e-2 * std::fabs( probs[0].fstar ),
             "HS071, FSBB with tolerances 1e-2: bound " << M.get_best_bound() << " of the nodes fathomed within the tolerances, below the incumbent "
             << M.get_incumbent_value() );
    }

    // No variable wide enough to branch on at the root: left unresolved, its bound kept
    if( only < 0 || only == OPT::FSBB ){
      mc::FFGraph DAG; GO M; std::ostringstream os;
      probs[0].build( M, DAG ); setopt( M, OPT::FSBB ); M.options.SBBMINDIAM = 1.;
      M.setup(); M.presolve( nullptr, nullptr, nullptr, os );
      int const stat = M.optimize( os );
      MINLGO_CHECK( stat == GO::INTERRUPTED && M.unresolved_nodes() == 1 && M.get_best_bound() <= probs[0].fstar + 1e-5
          && M.get_best_bound() < M.get_incumbent_value() - 1e-3,
             "HS071, FSBB with SBBMINDIAM = 1 (no branching): status " << stat << ", " << M.unresolved_nodes()
             << " unresolved node, incumbent " << M.get_incumbent_value() << ", bound " << M.get_best_bound() );
      MINLGO_CHECK( M.nodes() == 1 && M.iterations() == 0, "and one node explored: " << M.nodes() );
    }

    // Strong branching: the children bounded are counted apart from the nodes. Among all the variables
    // (BCHVAR = RGREL): with the violation scores, a node may keep a single candidate, which strong
    // branching does not bound
    if( only < 0 || only == OPT::FSBB ){
      unsigned nodes[2], probes[2]; int stat[2];
      for( unsigned k=0; k<2; k++ ){
        mc::FFGraph DAG; GO M; std::ostringstream os;
        probs[0].build( M, DAG ); setopt( M, OPT::FSBB ); M.options.STGBCHDEPTH = 3*k; M.options.BCHVAR = OPT::RGREL;
        M.setup(); M.presolve( nullptr, nullptr, nullptr, os );
        stat[k] = M.optimize( os ); nodes[k] = M.nodes(); probes[k] = M.probes();
      }
      MINLGO_CHECK( stat[0] == GO::SUCCESSFUL && stat[1] == GO::SUCCESSFUL && !probes[0] && probes[1] > 0 && !( probes[1] % 2 )
          && nodes[0] > 1 && nodes[1] > 1,
             "HS071, FSBB: no child bounded without strong branching, " << probes[1] << " with it at depths below 3 (" << nodes[0]
             << " and " << nodes[1] << " nodes)" );
    }

    // Reliability branching on -x6*x7 + 0.1*x0*x1 s.t. x0+...+x7 = 10 on [0,10]^8, without presolve
    // nor bound tightening: strong branching at every depth bounds both children of every candidate
    // at every node; reliability branching (reliability 1) stops once every candidate is observed,
    // and explores no more nodes than branching on the widest variable (BCHVAR = RGREL in the three)
    if( only < 0 || only == OPT::FSBB ){
      unsigned nodes[3], probes[3]; int stat[3]; double finc[3], fbnd[3];
      for( unsigned k=0; k<3; k++ ){
        mc::FFGraph DAG; GO M; std::ostringstream os;
        std::vector<mc::FFVar> X( 8 ); for( auto& x : X ) x.set( &DAG );
        M.set_dag( &DAG ); for( auto const& x : X ) M.add_var( x, 0., 10. );
        M.set_obj( mc::BASE_OPT::MIN, -X[6]*X[7] + 0.1*X[0]*X[1] );
        mc::FFVar S = X[0]; for( unsigned i=1; i<8; i++ ) S += X[i];
        M.add_ctr( mc::BASE_OPT::EQ, S - 10. );
        setopt( M, OPT::FSBB ); M.options.PRESOLVE = 0; M.options.MINLPBND.OBBTMAX = 0; M.options.BCHVAR = OPT::RGREL;
        if( k == 1 ) M.options.STGBCHDEPTH = 100;
        if( k == 2 ) M.options.BCHRELIAB = 1;
        M.setup(); M.presolve( nullptr, nullptr, nullptr, os );
        stat[k] = M.optimize( os ); nodes[k] = M.nodes(); probes[k] = M.probes();
        finc[k] = M.get_incumbent_value(); fbnd[k] = M.get_best_bound();
      }
      bool ok = true;
      for( unsigned k=0; k<3; k++ )
        ok = ok && stat[k] == GO::SUCCESSFUL && std::fabs( finc[k] + 25. ) < 1e-6 && fbnd[k] <= -25. + 1e-6;
      MINLGO_CHECK( ok && !probes[0] && probes[2] > 0 && probes[2] < probes[1] && nodes[2] <= nodes[0],
             "-x6*x7 + 0.1*x0*x1 with 4 linear variables, FSBB: " << nodes[0] << " nodes branching on the widest variable; "
             << nodes[1] << " nodes and " << probes[1] << " children bounded with strong branching at every depth; " << nodes[2]
             << " nodes and " << probes[2] << " children bounded with reliability branching; optimum -25 and bound valid with all" );
    }

    // Branching variables from the violation scores: min -x6*x7 s.t. x0+...+x7 = 10 on [0,10]^8,
    // without presolve nor bound tightening. The widest variable is any of them; x0 to x5 are in no
    // nonlinear operation, and BCHVAR = VIOL only branches on x6 or x7 (read from the display)
    if( only < 0 || only == OPT::FSBB ){
      unsigned nodes[2]; int stat[2]; double finc[2], fbnd[2]; std::set<unsigned> bvar[2];
      for( unsigned k=0; k<2; k++ ){
        mc::FFGraph DAG; GO M; std::ostringstream os;
        std::vector<mc::FFVar> X( 8 ); for( auto& x : X ) x.set( &DAG );
        M.set_dag( &DAG ); for( auto const& x : X ) M.add_var( x, 0., 10. );
        M.set_obj( mc::BASE_OPT::MIN, -X[6]*X[7] );
        mc::FFVar S = X[0]; for( unsigned i=1; i<8; i++ ) S += X[i];
        M.add_ctr( mc::BASE_OPT::EQ, S - 10. );
        setopt( M, OPT::FSBB ); M.options.PRESOLVE = 0; M.options.MINLPBND.OBBTMAX = 0;
        M.options.DISPLEVEL = 1; M.options.SBBDISPFREQ = 0.;
        M.options.BCHVAR = ( k? OPT::VIOL: OPT::RGREL );
        M.setup(); M.presolve( nullptr, nullptr, nullptr, os );
        stat[k] = M.optimize( os ); nodes[k] = M.nodes();
        finc[k] = M.get_incumbent_value(); fbnd[k] = M.get_best_bound();
        std::string const out = os.str();
        for( size_t pos = out.find( "BRANCH" ); pos != std::string::npos; pos = out.find( "BRANCH", pos+6 ) )
          if( pos+6 < out.size() && std::isdigit( out[pos+6] ) ) bvar[k].insert( std::stoul( out.substr( pos+6 ) ) );
      }
      MINLGO_CHECK( stat[0] == GO::SUCCESSFUL && stat[1] == GO::SUCCESSFUL && std::fabs( finc[0] + 25. ) < 1e-6 && std::fabs( finc[1] + 25. ) < 1e-6
          && fbnd[0] <= -25. + 1e-6 && fbnd[1] <= -25. + 1e-6 && nodes[1] < nodes[0] && !bvar[1].empty()
          && std::all_of( bvar[1].begin(), bvar[1].end(), []( unsigned const i ){ return i == 6 || i == 7; } )
          && std::any_of( bvar[0].begin(), bvar[0].end(), []( unsigned const i ){ return i < 6; } ),
             "-x6*x7 with 6 linear variables, FSBB: " << nodes[0] << " nodes with BCHVAR = RGREL, branching on x0..x5 too; " << nodes[1]
             << " with BCHVAR = VIOL, on x6 or x7 only; optimum -25 and bound valid with both" );
    }

    // Integer variables in no nonlinear operation: min -x7*x8 + 0.5*b + 0.3*c s.t. x1+...+x8 = 10 + 2*b,
    // x1 + x2 >= 1 - c on [0,10]^8, b and c binary (the first two variables), without presolve nor
    // bound tightening; optimum -35.2 with b = c = 1. The first constraint ties b to x7 and x8, which
    // are in a nonlinear operation; the second ties c to x1 and x2, which are not. With the widest
    // variable relative to its root range (BCHVAR = RGREL), b is branched on
    // with BCHINT = ALL and TIED (the default), c is not with TIED; neither with NLIN; b with SAFEALL,
    // where the relaxations relax the integer variables, whatever BCHINT
    if( only < 0 || only == OPT::FSBB ){
      std::string what; bool ok = true;
      for( unsigned k=0; k<4; k++ ){
        mc::FFGraph DAG; GO M; std::ostringstream os;
        std::vector<mc::FFVar> X( 10 ); for( auto& x : X ) x.set( &DAG );
        M.set_dag( &DAG ); M.add_var( X[0], 0., 1., 1 ); M.add_var( X[1], 0., 1., 1 );
        for( unsigned i=2; i<10; i++ ) M.add_var( X[i], 0., 10. );
        M.set_obj( mc::BASE_OPT::MIN, -X[8]*X[9] + 0.5*X[0] + 0.3*X[1] );
        mc::FFVar S = X[2]; for( unsigned i=3; i<10; i++ ) S += X[i];
        M.add_ctr( mc::BASE_OPT::EQ, S - 10. - 2.*X[0] );
        M.add_ctr( mc::BASE_OPT::GE, X[2] + X[3] + X[1] - 1. );
        setopt( M, OPT::FSBB ); M.options.PRESOLVE = 0; M.options.MINLPBND.OBBTMAX = 0;
        M.options.DISPLEVEL = 1; M.options.SBBDISPFREQ = 0.; M.options.BCHVAR = OPT::RGREL;
        if( k == 0 ) M.options.BCHINT = OPT::ALL;
        if( k == 2 ) M.options.BCHINT = OPT::NLIN;
        if( k == 3 ){ M.options.BCHINT = OPT::NLIN; M.options.MINLPBND.MIPSLV.SAFEBND = MIP::SAFEALL; }
        M.setup(); M.presolve( nullptr, nullptr, nullptr, os );
        int const stat = M.optimize( os );
        std::string const out = os.str();
        auto branched = [&]( unsigned const i ){
          std::string const tag = "BRANCH" + std::to_string( i );
          for( size_t pos = out.find( tag ); pos != std::string::npos; pos = out.find( tag, pos+1 ) )
            if( pos + tag.size() >= out.size() || !std::isdigit( out[pos+tag.size()] ) ) return true;
          return false; };
        bool const bchb = branched( 0 ), bchc = branched( 1 );
        bool const okk = stat == GO::SUCCESSFUL && std::fabs( M.get_incumbent_value() + 35.2 ) < 1e-4 && M.get_best_bound() <= -35.2 + 1e-5
                      && M.get_incumbent().x.size() == 10 && M.get_incumbent().x[0] == 1. && M.get_incumbent().x[1] == 1.
                      && ( k == 2? !bchb && !bchc: k == 1? bchb && !bchc: bchb );
        ok = ok && okk;
        what += std::string( k == 0? "ALL": k == 1? "; TIED": k == 2? "; NLIN": "; NLIN with SAFEALL" )
              + ( bchb? ": b branched on": ": b not branched on" ) + ( bchc? ", c branched on": ", c not branched on" )
              + ", " + std::to_string( M.nodes() ) + " nodes"
              + ( okk? "": " (FAILED: status " + std::to_string( stat ) + ", incumbent " + std::to_string( M.get_incumbent_value() )
                           + ", bound " + std::to_string( M.get_best_bound() ) + ")" );
      }
      MINLGO_CHECK( ok, "-x7*x8 + 0.5*b + 0.3*c, b tied to x7 and x8, c to linear variables only, FSBB: " << what
                    << "; optimum -35.2 with b = c = 1 and bound valid in each" );
    }

    // Integer variables in the selection by violation: min -x*y + 10*b s.t. x <= 10*b, x + y <= 8 on
    // x in [0,10], y in [0,4], b binary (the first variable), without presolve nor bound tightening;
    // optimum -6 with b = 1, x = y = 4. b is in no nonlinear operation, hence in no violated one: it
    // is not branched on with BCHVIOLINT = ZERO (the default) while x*y is violated; without score
    // (FIRST) it stays a candidate and is branched on at the root, as the first of the widest
    // variables; scored by probing (PROBE, PROBEALL), it is too -- b = 0 leaves x no width, which
    // removes as much of the violation scores as bisecting x
    if( only < 0 || only == OPT::FSBB ){
      std::string what; bool ok = true;
      for( unsigned k=0; k<4; k++ ){
        mc::FFGraph DAG; GO M; std::ostringstream os;
        std::vector<mc::FFVar> X( 3 ); for( auto& x : X ) x.set( &DAG );
        M.set_dag( &DAG ); M.add_var( X[0], 0., 1., 1 ); M.add_var( X[1], 0., 10. ); M.add_var( X[2], 0., 4. );
        M.set_obj( mc::BASE_OPT::MIN, -X[1]*X[2] + 10.*X[0] );
        M.add_ctr( mc::BASE_OPT::LE, X[1] - 10.*X[0] );
        M.add_ctr( mc::BASE_OPT::LE, X[1] + X[2] - 8. );
        setopt( M, OPT::FSBB ); M.options.PRESOLVE = 0; M.options.MINLPBND.OBBTMAX = 0;
        M.options.DISPLEVEL = 1; M.options.SBBDISPFREQ = 0.;
        M.options.BCHVAR = OPT::VIOL;
        M.options.BCHVIOLINT = ( k == 0? OPT::ZERO: k == 1? OPT::FIRST: k == 2? OPT::PROBE: OPT::PROBEALL );
        M.setup(); M.presolve( nullptr, nullptr, nullptr, os );
        int const stat = M.optimize( os );
        std::string const out = os.str();
        bool bchb = false;
        for( size_t pos = out.find( "BRANCH0" ); !bchb && pos != std::string::npos; pos = out.find( "BRANCH0", pos+1 ) )
          bchb = ( pos + 7 >= out.size() || !std::isdigit( out[pos+7] ) );
        bool const okk = stat == GO::SUCCESSFUL && std::fabs( M.get_incumbent_value() + 6. ) < 1e-4 && M.get_best_bound() <= -6. + 1e-5
                      && M.get_incumbent().x.size() == 3 && M.get_incumbent().x[0] == 1. && ( k? bchb: !bchb );
        ok = ok && okk;
        what += std::string( k == 0? "ZERO": k == 1? "; FIRST": k == 2? "; PROBE": "; PROBEALL" )
              + ( bchb? ": b branched on": ": b not branched on" ) + ", " + std::to_string( M.nodes() ) + " nodes"
              + ( okk? "": " (FAILED: status " + std::to_string( stat ) + ", incumbent " + std::to_string( M.get_incumbent_value() )
                           + ", bound " + std::to_string( M.get_best_bound() ) + ")" );
      }
      MINLGO_CHECK( ok, "-x*y + 10*b with x <= 10*b, FSBB, BCHVAR = VIOL, BCHVIOLINT = " << what << "; optimum -6 with b = 1 and bound valid in each" );
    }

    // Interruption by the iteration limit: an incumbent and a valid bound
    if( only < 0 || only == OPT::FSBB ){
      mc::FFGraph DAG; GO M; std::ostringstream os;
      probs[0].build( M, DAG ); setopt( M, OPT::FSBB ); M.options.MAXITER = 3; M.options.MINLPBND.OBBTMAX = 0;
      M.options.CVATOL = M.options.CVRTOL = 1e-9;
      M.setup(); M.presolve( nullptr, nullptr, nullptr, os );
      int const stat = M.optimize( os );
      MINLGO_CHECK( stat == GO::INTERRUPTED && !M.get_incumbent().x.empty() && M.get_best_bound() <= probs[0].fstar + 1e-5
          && M.get_incumbent_value() >= probs[0].fstar - 1e-4,
             "HS071, FSBB stopped after 3 nodes: status INTERRUPTED, incumbent " << M.get_incumbent_value() << ", bound " << M.get_best_bound() );
      M.interrupt(); // no effect once the search is over
    }
  }

  ////////////////////////////////////////////////////////////////////////////////////////////
  std::cout << "\n=== OPTIONS" << std::endl;
  {
    OPT O;
    MINLGO_CHECK( O.STRATEGY == OPT::FSBB && O.MAXITER == 0 && O.REFORM == 0 && !O.MINLPBND.POLIMG.ALLOW_QUAD
        && GO().options.STRATEGY == OPT::FSBB,
           "defaults: strategy FSBB, no node limit, the model rewritten without auxiliary variables (REFORM 0), linear relaxations" );
    OPT N( OPT::NCVX );
    MINLGO_CHECK( N.STRATEGY == OPT::NCVX && N.MAXITER == 1 && N.REFORM == 2 && N.MINLPBND.POLIMG.ALLOW_QUAD
        && !N.MINLPBND.POLIMG.ALLOW_NLIN.empty() && !N.MINLPPRE.POLIMG.ALLOW_QUAD,
           "NCVX: one iteration, quadratization, quadratic and nonlinear terms retained in the relaxations but not in presolve" );
    MINLGO_CHECK( O.REDCUTS == 1 && OPT( OPT::PWREF ).REDCUTS == 1 && OPT( OPT::RSBB ).REDCUTS == 0 && N.REDCUTS == 0,
           "defaults: reduction constraints of order 1 with FSBB and PWREF, none with NCVX and RSBB" );
    MINLGO_CHECK( OPT( OPT::PWREF ).MINLPBND.MIPSLV.POOLSIZE == 10 && O.MINLPBND.MIPSLV.POOLSIZE == 1 && N.MINLPBND.MIPSLV.POOLSIZE == 1
        && OPT( OPT::RSBB ).MINLPBND.MIPSLV.POOLSIZE == 1,
           "defaults: local searches of PWREF from up to 10 solutions of a relaxation (MINLPBND.MIPSLV.POOLSIZE), 1 with the other strategies" );
    MINLGO_CHECK( O.MINLPBND.MIPSLV.SAFEBND == MIP::SAFELP && O.MINLPPRE.MIPSLV.SAFEBND == MIP::SAFELP && O.MINLPSLV.MIPSLV.SAFEBND == MIP::NOSAFE,
           "defaults: safe bounds SAFELP in the bounders, none in the local solver" );
    MINLGO_CHECK( O.MINLPSLV.NLPSLV.FEASREL == 1e-7 && O.MINLPBND.BKPTDELTA == 0. && O.MINLPBND.BKPTVARS == O.MINLPBND.ALLVARS
        && !O.BKPTINC && O.MINLPBND.OBBTCONT,
           "defaults: relative feasibility tolerance 1e-7 for the local solutions, breakpoints at the relaxation point on all image variables" );
    MINLGO_CHECK( O.SBBMINDIAM == 1e-8 && !O.MINLPBND.ELIMGSBND,
           "defaults: minimum relative width 1e-8 of a branching variable, no invertibility check in the elimination" );
    MINLGO_CHECK( O.STGBCHDEPTH == 0 && O.STGBCHVMAX == 0 && O.STGBCHDRMAX == 1 && O.STGBCHRTOL == 1e-6 && O.STGBCHATOL == 1e-9,
           "defaults: no strong branching; every variable, one round of bound tightening, tolerances 1e-6 and 1e-9 with it" );
    MINLGO_CHECK( O.BCHVAR == OPT::VIOL && O.BCHVIOLRTOL == 1e-1 && O.BCHVIOLSPLIT == OPT::WIDTH && O.BCHINT == OPT::TIED && O.BCHVIOLINT == OPT::FIRST,
           "defaults: branching from the violation scores, tolerance 0.1, shares by width, the integer variables in no nonlinear operation without score; on the integer variables in a nonlinear operation or tied to one by a constraint" );
    MINLGO_CHECK( O.BCHRELIAB == 0 && O.BCHLOOKAHEAD == 4 && O.BCHSCORE == OPT::WEIGHTED,
           "defaults: no reliability branching; lookahead 4 with it; weighted scores" );
    O.reset( OPT::PWREF );
    MINLGO_CHECK( O.STRATEGY == OPT::PWREF && O.MAXITER == 10 && O.BKPTINC && O.MINLPBND.OBBTCONT && O.MINLPPRE.OBBTCONT,
           "reset( PWREF ): breakpoint at the incumbent, bound tightening on the continuous relaxation" );
    O.reset( OPT::RSBB );
    MINLGO_CHECK( O.STRATEGY == OPT::RSBB && O.MAXITER == 0 && O.REFORM == 0 && O.REDUCE == 2 && !O.MINLPBND.POLIMG.ALLOW_QUAD
        && O.MINLPBND.POLIMG.ALLOW_NLIN.empty() && O.MINLPBND.SELIM.ELIMMLIN && O.MINLPBND.ELIMGSBND && O.BCHVAR == OPT::RGREL,
           "reset( RSBB ): no iteration limit, elimination with invertibility check, linear relaxations, widest variable relative to its root range" );

    // Copies
    O.CVRTOL = 0.0123; O.MINLPBND.OBBTMAX = 7; O.MINLPSLV.MSLOC = 3;
    OPT C( O ), D;
    D = O;
    MINLGO_CHECK( C.STRATEGY == OPT::RSBB && C.CVRTOL == 0.0123 && C.MINLPBND.OBBTMAX == 7 && C.MINLPSLV.MSLOC == 3
        && D.STRATEGY == OPT::RSBB && D.CVRTOL == 0.0123 && D.MINLPBND.OBBTMAX == 7 && D.MINLPSLV.MSLOC == 3,
           "copy and assignment of the options, strategy included" );

    // Keys set the copy they were declared for, not the object it was copied from
    std::ostringstream err;
    bool const okc = C.read( optfile( "check_MINLGO_c.opt", "CVRTOL = 0.5\n[MINLPBND]\nOBBTMAX = 9\n" ), err );
    MINLGO_CHECK( okc && C.CVRTOL == 0.5 && C.MINLPBND.OBBTMAX == 9 && O.CVRTOL == 0.0123 && O.MINLPBND.OBBTMAX == 7,
           "option file read into a copy changes the copy only" );

    // Solver in all places
    for( int s=MIP::GUROBI; s<=MIP::HIGHS; ++s ){
      auto const slv = (MIP::SOLVER_TYPE)s;
      O.set_mip_solver( slv );
      MINLGO_CHECK( O.MINLPBND.MIPSLV.SOLVER == slv && O.MINLPPRE.MIPSLV.SOLVER == slv && O.MINLPSLV.MIPSLV.SOLVER == slv
          && (int)O.MINLPBND.POLY.SQUAD.MIPSLV.SOLVER == s && (int)O.MINLPBND.SRED.MIPSLV.SOLVER == s && (int)O.MINLPBND.SELIM.MIPSLV.SOLVER == s
          && (int)O.MINLPBND.SCPOLY.SQUAD.MIPSLV.SOLVER == s && (int)O.MINLPPRE.POLY.SQUAD.MIPSLV.SOLVER == s,
             "set_mip_solver( " << MIP::name( slv ) << " ): bounders, local solver and reformulations" );
    }
    for( int s=mc::NLPSLV::SNOPT; s<=mc::NLPSLV::TORCH; ++s ){
      auto const slv = (mc::NLPSLV::SOLVER_TYPE)s;
      O.set_nlp_solver( slv );
      MINLGO_CHECK( O.MINLPSLV.NLPSLV.SOLVER == slv && O.MINLPSLV.MIPSLV.SOLVER == MIP::HIGHS && O.MINLPBND.MIPSLV.SOLVER == MIP::HIGHS,
             "set_nlp_solver( " << mc::NLPSLV::name( slv ) << " ): local solver, MIP solvers unchanged" );
    }
  }
  {
    // Option file with the keys of the earlier versions
    std::string const old =
      "GAMSEXPORT    = \nPRESOLVE      = 2\nPRETIMELIMIT  = 33\nREFORM        = 4\nCVATOL        = 1e-6\nCVRTOL        = 1e-7\n"
      "FEASTOL       = 2e-5\nREDCUTS       = -2\nCORRINC       = 0\nINIINC        = 0\nCUTINC        = 1\nBKPTINC       = 1\n"
      "MAXITER       = 15\nTIMELIMIT     = 99\nDISPLEVEL     = 2\nLOGFILE       = \n\n[MINLPBND]\n"
      "PREOBBTLIN       = 0\nPREOBBTCONT      = 0\nPREOBBTMAX       = 4\nPREOBBTTHRES     = 6e-2\nPREOBBTBKOFF     = 2e-7\nPREOBBTMIG       = 2e-6\n"
      "PREMIPPRESOLVE   = 2\nPREMIPWARMSTART  = 1\nPREMIPRELGAP     = 2e-5\nPREMIPABSGAP     = 3e-5\nPREMIPOBBT       = 2\nPREMIPHEURISTICS = 1e-1\n"
      "PREMIPNUMERIC    = 3\nPREMIPSCALE      = 1\nPREMIPDISPLEVEL  = 1\nPREMIPOUTPUTFILE = pre.lp\nPREMIPMAXTHREAD  = 2\n"
      "RETAINQUAD        = 0\nRETAINDISJ        = 0\nRETAINNLIN        = 2\nOBBTLIN          = 1\nOBBTCONT         = 0\nOBBTMAX          = 6\n"
      "OBBTTHRES        = 7e-2\nOBBTBKOFF        = 3e-7\nOBBTMIG          = 3e-6\nMIPPRESOLVE      = 0\nMIPRELGAP        = 4e-5\nMIPABSGAP        = 5e-5\n"
      "MIPOBBT          = 1\nMIPQCPEQFACTOR   = 0\nMIPFUNCNONLINEAR = 0\nMIPFUNCMAXVAL    = 1e5\nMIPPWLRELGAP     = 1e-4\nMIPHEURISTICS    = 2e-1\n"
      "MIPNUMERIC       = 1\nMIPSCALE         = 2\nMIPDISPLEVEL     = 1\nMIPOUTPUTFILE    = canon.lp\nMIPMAXTHREAD     = 3\n"
      "BCHPRIM          = 1\nCPMAX            = 5\nCPTHRES          = 1e-3\nPOLYORDER        = 0\nPOLYOPTIM        = 1\nPOLYREDUC        = 1\n"
      "POLYPSDCUTS      = 2\nLINCTRSEP        = 0\nAGGREGLQ         = 0\nSANDWICHRTOL     = 1e-2\nSANDWICHMAX      = 7\n\n[MINLPSLV]\n"
      "MAXITER          = 21\nCPMAX            = 11\nCPTHRES          = 1e-2\nMSLOC            = 5\nDISPLEVEL        = 0\n"
      "NLPFEASTOL       = 1e-8\nNLPOPTIMTOL      = 1e-6\nNLPMAXITER       = 150\nNLPDISPLEVEL     = 1\nNLPMAXTHREAD     = 2\n"
      "MIPRELGAP        = 1e-2\nMIPABSGAP        = 1e-4\nMIPHEURISTICS    = 3e-1\nMIPNUMERIC       = 2\nMIPSCALE         = 0\n"
      "MIPDISPLEVEL     = 1\nMIPOUTPUTFILE    = oa.lp\nMIPMAXTHREAD     = 4\n";
    OPT O; std::ostringstream err;
    bool const ok = O.read( optfile( "check_MINLGO_old.opt", old ), err );
    auto const& B = O.MINLPBND; auto const& P = O.MINLPPRE; auto const& L = O.MINLPSLV;
    MINLGO_CHECK( ok && O.STRATEGY == OPT::FSBB && O.PRESOLVE == 2 && O.PRETIMELIMIT == 33. && O.REFORM == 4 && O.CVATOL == 1e-6 && O.CVRTOL == 1e-7
        && O.FEASTOL == 2e-5 && O.REDCUTS == -2 && !O.CORRINC && !O.INIINC && O.CUTINC && O.BKPTINC && O.MAXITER == 15 && O.TIMELIMIT == 99.
        && O.DISPLEVEL == 2 && O.logfile().empty() && O.GAMSEXPORT.empty(),
           "earlier option file: general keys" << ( ok? "": " -- " + err.str() ) );
    MINLGO_CHECK( P.OBBTLIN == 0 && !P.OBBTCONT && P.OBBTMAX == 4 && P.OBBTTHRES == 6e-2 && P.OBBTBKOFF == 2e-7 && P.OBBTMIG == 2e-6
        && P.MIPSLV.MIPRELGAP == 2e-5 && P.MIPSLV.MIPABSGAP == 3e-5 && P.MIPSLV.DISPLEVEL == 1 && P.MIPSLV.OUTPUTFILE == "pre.lp" && P.MIPSLV.THREADS == 2
        && P.CPMAX == 5 && P.CPTHRES == 1e-3 && !P.LINCTRSEP && !P.POLIMG.AGGREG_LQ && P.POLIMG.SANDWICH_RTOL == 1e-2 && P.POLIMG.SANDWICH_MAXCUT == 7
        && P.POLY.SQUAD.ORDER == OPT().MINLPPRE.POLY.SQUAD.ORDER && !P.POLY.SQUADOPTIM,
           "earlier option file: presolve keys, and the keys of the bounder that also apply in presolve -- not those of the"
           " quadratisation (POLYORDER, POLYOPTIM), which the presolve does not perform" );
    MINLGO_CHECK( !B.POLIMG.ALLOW_QUAD && B.POLIMG.ALLOW_DISJ.empty() && B.POLIMG.ALLOW_NLIN.count( mc::FFOp::FABS ) && B.POLIMG.ALLOW_NLIN.count( mc::FFOp::EXP )
        && B.OBBTLIN == 1 && !B.OBBTCONT && B.OBBTMAX == 6 && B.OBBTTHRES == 7e-2 && B.OBBTBKOFF == 3e-7 && B.OBBTMIG == 3e-6
        && B.MIPSLV.MIPRELGAP == 4e-5 && B.MIPSLV.MIPABSGAP == 5e-5 && B.MIPSLV.DISPLEVEL == 1 && B.MIPSLV.OUTPUTFILE == "canon.lp" && B.MIPSLV.THREADS == 3
        && B.BCHPRIM == 1 && B.CPMAX == 5 && B.CPTHRES == 1e-3 && B.POLY.SQUAD.ORDER == 0 && B.POLY.SQUADOPTIM && B.POLY.SQUAD.MIPFIXEDBASIS
        && B.POLY.SQUAD.REDUC && B.POLY.PSDCUTS == 2 && !B.LINCTRSEP && !B.POLIMG.AGGREG_LQ && B.POLIMG.SANDWICH_RTOL == 1e-2 && B.POLIMG.SANDWICH_MAXCUT == 7
        && B.SRED.ORDER == 2 && !B.SRED.NODIV,
           "earlier option file: bounder keys, incl. REDCUTS = -2 (order 2 with divisions)" );
    MINLGO_CHECK( L.MAXITER == 21 && L.CPMAX == 11 && L.CPTHRES == 1e-2 && L.MSLOC == 5 && L.DISPLEVEL == 0 && L.NLPSLV.FEASTOL == 1e-8
        && L.NLPSLV.OPTIMTOL == 1e-6 && L.NLPSLV.MAXITER == 150 && L.NLPSLV.DISPLEVEL == 1 && L.NLPSLV.MAXTHREAD == 2
        && L.MIPSLV.MIPRELGAP == 1e-2 && L.MIPSLV.MIPABSGAP == 1e-4 && L.MIPSLV.DISPLEVEL == 1 && L.MIPSLV.OUTPUTFILE == "oa.lp" && L.MIPSLV.THREADS == 4,
           "earlier option file: local solver keys" );
#ifdef CANON__USE_GUROBI
    MINLGO_CHECK( P.MIPSLV.GUROBI.PRESOLVE == 2 && P.MIPSLV.GUROBI.LPWARMSTART == 1 && P.MIPSLV.GUROBI.OBBT == 2 && P.MIPSLV.GUROBI.HEURISTICS == 1e-1
        && P.MIPSLV.GUROBI.NUMERICFOCUS == 3 && P.MIPSLV.GUROBI.SCALEFLAG == 1
        && B.MIPSLV.GUROBI.PRESOLVE == 0 && B.MIPSLV.GUROBI.OBBT == 1 && !B.MIPSLV.GUROBI.QCPEQFACTOR && B.MIPSLV.GUROBI.FUNCNONLINEAR == 0
        && B.MIPSLV.GUROBI.FUNCMAXVAL == 1e5 && B.MIPSLV.GUROBI.PWLRELGAP == 1e-4 && B.MIPSLV.GUROBI.HEURISTICS == 2e-1
        && B.MIPSLV.GUROBI.NUMERICFOCUS == 1 && B.MIPSLV.GUROBI.SCALEFLAG == 2
        && L.MIPSLV.GUROBI.HEURISTICS == 3e-1 && L.MIPSLV.GUROBI.NUMERICFOCUS == 2 && L.MIPSLV.GUROBI.SCALEFLAG == 0,
           "earlier option file: solver keys passed on to the GUROBI options" );
#endif
#ifdef CANON__USE_CPLEX
    MINLGO_CHECK( P.MIPSLV.CPLEX.PRESOLVE && P.MIPSLV.CPLEX.NUMERICFOCUS && !B.MIPSLV.CPLEX.PRESOLVE && B.MIPSLV.CPLEX.NUMERICFOCUS && L.MIPSLV.CPLEX.NUMERICFOCUS,
           "earlier option file: solver keys passed on to the CPLEX options" );
#endif
#ifdef CANON__USE_HIGHS
    MINLGO_CHECK( P.MIPSLV.HIGHS.PRESOLVE && P.MIPSLV.HIGHS.LPWARMSTART && !B.MIPSLV.HIGHS.PRESOLVE,
           "earlier option file: solver keys passed on to the HIGHS options" );
#endif
  }
  {
    // New keys: strategy (resets the other options first, wherever it stands in the file), solvers, safe bounds
    OPT O; std::ostringstream err;
    O.CVRTOL = 0.5; O.MINLPBND.OBBTMAX = 17;
    bool const ok = O.read( optfile( "check_MINLGO_new.opt",
      "MAXITER = 44\nSTRATEGY = fsbb\nMIPSOLVER = HIGHS\nSBBTHREADS = 3\nSBBMINDIAM = 1e-6\n"
      "STGBCHDEPTH = 4\nSTGBCHVMAX = 3\nSTGBCHDRMAX = 0\nSTGBCHRTOL = 1e-4\nSTGBCHATOL = 1e-7\nBCHVAR = rgrel\nBCHVIOLRTOL = 0.2\nBCHVIOLSPLIT = uniform\nBCHVIOLINT = probeall\nBCHINT = nlin\nBCHRELIAB = 6\nBCHLOOKAHEAD = 0\nBCHSCORE = product\n[MINLPBND]\nPREMIPSOLVER = cplex\nMIPSAFEBND = 2\nPREMIPSAFEBND = 0\n"
      "RELAXMETH = DRL, scdrl\nPOLYDCCUTS = 1\nPOLYDCTOL = 1e-9\nPOLYDCMAXRATIO = 20\nSCPOLYBASIS = 0\nSCPOLYSCALE = 0\nSCPOLYPRODUCT = 1\n"
      "SCPOLYQUADBASIS = 0\nSCPOLYORDER = 1\nSCPOLYREDUC = 1\nSCPOLYPSDCUTS = 1\nSCPOLYDCCUTS = 2\nSCPOLYDCTOL = 1e-8\nSCPOLYDCMAXRATIO = 5\n"
      "NCOCUTS = 1\nREDELIM = 1\nREDDIVCHK = 0\nMIPFEASTOL = 1e-8\n"
      "BKPTDELTA = 8\nBKPTVARS = 2\nELIMGSBND = 1\nELIMLINPREF = 0\nELIMMAXDIAM = 1e6\n"
      "[MINLPSLV]\nNLPSOLVER = slsqp\nMIPSOLVER = gurobi\nMIPOPTIMTOL = 1e-8\nNLPFEASREL = 1e-6\n" ), err );
    auto const& B = O.MINLPBND;
    MINLGO_CHECK( ok && O.STRATEGY == OPT::FSBB && O.MAXITER == 44 && O.CVRTOL == 1e-3 && B.OBBTMAX == 2 && O.SBBTHREADS == 3
        && O.SBBMINDIAM == 1e-6 && O.STGBCHDEPTH == 4 && O.STGBCHVMAX == 3 && O.STGBCHDRMAX == 0 && O.STGBCHRTOL == 1e-4
        && O.STGBCHATOL == 1e-7 && O.BCHVAR == OPT::RGREL && O.BCHVIOLRTOL == 0.2 && O.BCHVIOLSPLIT == OPT::UNIFORM && O.BCHVIOLINT == OPT::PROBEALL && O.BCHINT == OPT::NLIN && O.BCHRELIAB == 6 && O.BCHLOOKAHEAD == 0 && O.BCHSCORE == OPT::PRODUCT && B.ELIMGSBND && !B.ELIMLINPREF && OPT().MINLPBND.ELIMLINPREF
        && B.ELIMMAXDIAM == 1e6 && OPT().MINLPBND.ELIMMAXDIAM == 1e10,
           "new option file: STRATEGY = fsbb resets the options (CVRTOL, OBBTMAX back to defaults), then the other keys apply (MAXITER = 44)"
           << ( ok? "": " -- " + err.str() ) );
    MINLGO_CHECK( B.MIPSLV.SOLVER == MIP::HIGHS && O.MINLPPRE.MIPSLV.SOLVER == MIP::CPLEX && O.MINLPSLV.MIPSLV.SOLVER == MIP::GUROBI
        && (int)B.POLY.SQUAD.MIPSLV.SOLVER == (int)MIP::HIGHS && O.MINLPSLV.NLPSLV.SOLVER == mc::NLPSLV::SLSQP,
           "new option file: MIPSOLVER in all places, overridden for presolve and for the local solver; NLP solver" );
    MINLGO_CHECK( B.MIPSLV.SAFEBND == MIP::SAFEALL && O.MINLPPRE.MIPSLV.SAFEBND == MIP::NOSAFE && B.MIPSLV.FEASTOL == 1e-8 && O.MINLPSLV.MIPSLV.OPTIMTOL == 1e-8
        && B.RELAXMETH.size() == 2 && B.RELAXMETH.count( B.DRL ) && B.RELAXMETH.count( B.SCDRL )
        && B.NCOCUTS && O.MINLPPRE.NCOCUTS && B.REDELIM && !B.REDDIVCHK,
           "new option file: safe bounds, tolerances, relaxation methods, NCO cuts, reduction constraints" );
    auto const& DB = OPT().MINLPBND; // defaults of the strategy
    MINLGO_CHECK( B.POLY.DCCUTS == 1 && B.POLY.DCTOL == 1e-9 && B.POLY.DCMAXRATIO == 20. && B.POLY.PSDCUTS == DB.POLY.PSDCUTS
        && B.SCPOLY.BASIS == B.SCPOLY.MONOM && !B.SCPOLY.SCALE && B.SCPOLY.PRODUCT == B.SCPOLY.MULTILINEAR
        && B.SCPOLY.SQUAD.BASIS == B.SCPOLY.SQUAD.MONOM && B.SCPOLY.SQUAD.ORDER == 1 && B.SCPOLY.SQUAD.REDUC && B.SCPOLY.PSDCUTS == 1
        && B.SCPOLY.DCCUTS == 2 && B.SCPOLY.DCTOL == 1e-8 && B.SCPOLY.DCMAXRATIO == 5.
        && DB.POLY.DCCUTS == 0 && DB.SCPOLY.DCCUTS == 0 && DB.SCPOLY.BASIS == DB.SCPOLY.CHEB && DB.SCPOLY.SQUAD.BASIS == DB.SCPOLY.SQUAD.CHEB
        && DB.SCPOLY.PRODUCT == DB.SCPOLY.BILINEAR,
           "new option file: keys of the polynomial relaxations, POLY... for the polynomial functions and SCPOLY... for the Chebyshev models, apart" );
    MINLGO_CHECK( B.BKPTDELTA == 8. && B.BKPTVARS == B.ORIGVARS && O.MINLPSLV.NLPSLV.FEASREL == 1e-6,
           "new option file: refinement keys BKPTDELTA, BKPTVARS, relative feasibility tolerance NLPFEASREL" );

    // NLP solver in all places with the key NLPSOLVER, as MIPSOLVER for the MIP solvers; the key of the local search
    // takes precedence, wherever the two stand in the file
    for( int s=mc::NLPSLV::SNOPT; s<=mc::NLPSLV::TORCH; ++s ){
      auto const slv = (mc::NLPSLV::SOLVER_TYPE)s;
      auto const other = slv == mc::NLPSLV::SLSQP? mc::NLPSLV::IPOPT: mc::NLPSLV::SLSQP;
      OPT N1, N2, N3; std::ostringstream en;
      N1.MINLPSLV.NLPSLV.SOLVER = N2.MINLPSLV.NLPSLV.SOLVER = N3.MINLPSLV.NLPSLV.SOLVER = other;
      bool const ok1 = N1.read( optfile( "check_MINLGO_nlp.opt", "NLPSOLVER = " + mc::NLPSLV::name( slv ) + "\nMAXITER = 7\n" ), en );
      bool const ok2 = N2.read( optfile( "check_MINLGO_nlp.opt", "NLPSOLVER = " + mc::NLPSLV::name( other ) + "\n[MINLPSLV]\nNLPSOLVER = " + mc::NLPSLV::name( slv ) + "\n" ), en );
      bool const ok3 = N3.read( optfile( "check_MINLGO_nlp.opt", "MINLPSLV.NLPSOLVER = " + mc::NLPSLV::name( slv ) + "\nNLPSOLVER = " + mc::NLPSLV::name( other ) + "\n" ), en );
      MINLGO_CHECK( ok1 && N1.MINLPSLV.NLPSLV.SOLVER == slv && N1.MAXITER == 7 && ok2 && N2.MINLPSLV.NLPSLV.SOLVER == slv && ok3 && N3.MINLPSLV.NLPSLV.SOLVER == slv,
             "option file: NLPSOLVER = " << mc::NLPSLV::name( slv ) << " selects the NLP solver in all places; MINLPSLV.NLPSOLVER takes precedence" << en.str() );
    }
    {
      namespace po = boost::program_options;
      char const* argn[] = { "prog", "--NLPSOLVER", "slsqp" };
      OPT N; N.MINLPSLV.NLPSLV.SOLVER = mc::NLPSLV::IPOPT; std::ostringstream en;
      po::variables_map clin;
      po::store( po::command_line_parser( 3, argn ).options( N.user_options() ).run(), clin );
      bool const okn = N.read( optfile( "check_MINLGO_nlp.opt", "NLPSOLVER = ipopt\nMAXITER = 7\n" ), en, &clin );
      std::ostringstream keys; keys << N.user_options();
      MINLGO_CHECK( okn && N.MINLPSLV.NLPSLV.SOLVER == mc::NLPSLV::SLSQP && N.MAXITER == 7 && keys.str().find( "--NLPSOLVER " ) != std::string::npos,
             "NLPSOLVER given besides the file overrides it, and is among the keys listed" << en.str() );
    }

    // Options from another source (e.g. a command line) take precedence over the file, strategy
    // included. They are parsed with the keys of the options they are meant for
    namespace po = boost::program_options;
    char const* args[] = { "prog", "--STRATEGY", "PWREF", "--MAXITER", "5", "--MINLPBND.MIPSOLVER", "GUROBI" };
    OPT Q; std::ostringstream err2;
    po::variables_map cli;
    po::store( po::command_line_parser( 7, args ).options( Q.user_options() ).run(), cli );
    bool const ok2 = Q.read( optfile( "check_MINLGO_new.opt",
      "MAXITER = 44\nSTRATEGY = fsbb\nMIPSOLVER = HIGHS\nCVATOL = 1e-2\n" ), err2, &cli );
    MINLGO_CHECK( ok2 && Q.STRATEGY == OPT::PWREF && Q.MAXITER == 5 && Q.CVATOL == 1e-2 && Q.MINLPBND.MIPSLV.SOLVER == MIP::GUROBI
        && Q.MINLPPRE.MIPSLV.SOLVER == MIP::HIGHS,
           "options given besides the file override it: strategy PWREF, MAXITER = 5, GUROBI for the relaxations" << ( ok2? "": " -- " + err2.str() ) );
    OPT R; std::ostringstream err3;
    po::variables_map cli2;
    po::store( po::command_line_parser( 7, args ).options( R.user_options() ).run(), cli2 );
    bool const ok3 = R.set( cli2, err3 );
    MINLGO_CHECK( ok3 && R.STRATEGY == OPT::PWREF && R.MAXITER == 5 && R.MINLPBND.MIPSLV.SOLVER == MIP::GUROBI,
           "options set without a file" );

    // Errors: message and false, options usable afterwards
    std::vector<std::pair<std::string,std::string>> const bad = {
      { "NOSUCHKEY = 1\n", "unknown key" }, { "STRATEGY = XYZ\n", "unknown strategy" }, { "MIPSOLVER = XYZ\n", "unknown MIP solver" },
      { "[MINLPSLV]\nNLPSOLVER = XYZ\n", "unknown NLP solver" }, { "NLPSOLVER = XYZ\n", "unknown NLP solver in all places" },
      { "[MINLPBND]\nMIPSAFEBND = 5\n", "invalid safe bounds" },
      { "[MINLPBND]\nRELAXMETH = DRL,XYZ\n", "unknown relaxation method" }, { "MAXITER = abc\n", "invalid value" },
      { "[MINLPBND]\nBKPTVARS = 3\n", "invalid breakpoint variables" },
      { "BCHVAR = XYZ\n", "unknown branching variable selection" }, { "BCHINT = XYZ\n", "unknown integer variable selection" }, { "BCHVIOLSPLIT = XYZ\n", "unknown split of the violation" }, { "BCHVIOLINT = XYZ\n", "unknown integer rule of the violation" }, { "BCHSCORE = XYZ\n", "unknown score" },
      { "[MINLPBND]\nMONORDER = 1\n", "former key MONORDER" }, { "[MINLPBND]\nDCQUADCUTS = 1\n", "former key DCQUADCUTS" } };
    bool allbad = true; std::string which;
    for( auto const& [text,what] : bad ){
      OPT E; std::ostringstream e;
      if( E.read( optfile( "check_MINLGO_bad.opt", text ), e ) || e.str().find( "Error" ) == std::string::npos ){ allbad = false; which += " " + what; }
    }
    OPT E; std::ostringstream e;
    MINLGO_CHECK( allbad && !E.read( "/nonexistent/check_MINLGO.opt", e ) && e.str().find( "cannot open" ) != std::string::npos,
           "option file errors reported: missing file, unknown key, strategy, solvers, safe bounds, relaxation method, value, breakpoint variables, branching variable selection, integer variable selection, split of the violation, integer rule of the violation, former keys of the polynomial relaxations" << which );

    // Display
    std::ostringstream disp; O.display( disp );
    MINLGO_CHECK( disp.str().find( "FSBB" ) != std::string::npos && disp.str().find( "HIGHS / CPLEX / GUROBI" ) != std::string::npos
        && disp.str().find( "SLSQP" ) != std::string::npos, "display shows the strategy and the solvers" );
  }

  std::cout << std::endl << nok << " ok, " << nfail << " failed" << std::endl;
  return nfail? 1: 0;
}
