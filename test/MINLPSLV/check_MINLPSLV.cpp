// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

////////////////////////////////////////////////////////////////////////
// check_MINLPSLV.cpp
//
// Tests for mc::MINLPSLV<T> with its local NLP solver (mc::NLPSLV: SNOPT,
// IPOPT, SLSQP) and its MIP solver (mc::MIPSLV<T>: GUROBI, CPLEX, HIGHS)
// selected at run time through options.NLPSLV.SOLVER and
// options.MIPSLV.SOLVER:
//
//  - for every pair of usable NLP and MIP solvers: the documented MINLP by
//    outer approximation, with a parameter, and from a copy of the solver;
//  - for every usable NLP solver: MINLPs by branch-and-bound, serial and with
//    worker threads, and a continuous model (no MIP solver needed);
//  - for every usable MIP solver: a mixed-integer linear model (no NLP
//    solver needed);
//  - solvers changed on one object between two setups;
//  - statistics and time limit of one solve, not of the earlier solves of
//    the same object;
//  - a solver that is not compiled in, or that cannot handle the model
//    (TORCH), refused cleanly with the exception of mc::NLPSLV or
//    mc::MIPSLV, the object staying usable.
//
// Build flags (any subset):
//   -DCANON__USE_SNOPT  -DCANON__USE_IPOPT  -DCANON__USE_SLSQP  (TORCH: always, -I<canon>/extern/torch)
//   -DCANON__USE_GUROBI -DCANON__USE_CPLEX  -DCANON__USE_HIGHS
//   -DCANON__USE_SOBOL  (needed for the multistart local search)
//
// Usage: check_MINLPSLV [MA27|MA57|MA77|MA86|MA97|PARDISO|WSMP|MUMPS|PARDISOMKL|SPRAL]
// The argument sets IPOPT's linear solver (default: the class default, MA57).
// A solver that cannot run on this machine (IPOPT linear solver missing, no
// licence for a MIP solver) is skipped with a message.
// Returns the number of failed checks, or 77 if nothing could be tested.
////////////////////////////////////////////////////////////////////////

#include <chrono>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>
#include <cmath>
#include <cstring>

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

#include "minlpslv.hpp"

typedef mc::MINLPSLV<I> MINLP;
typedef MINLP::NLP      NLP;   // mc::NLPSLV
typedef MINLP::MIP      MIP;   // mc::MIPSLV<I>
typedef NLP::SOLVER_TYPE NLPS;
typedef MIP::SOLVER_TYPE MIPS;

static int nfail = 0;
[[maybe_unused]] static int ipopt_linmeth = -1;   // IPOPT linear solver from the command line (-1: class default)

static void check( bool ok, std::string const& what ){
  std::cout << ( ok? "  ok    ": "  FAIL  " ) << what << std::endl;
  nfail += !ok;
}
static bool near( double a, double b, double tol=1e-5 ){
  return std::fabs( a - b ) <= tol * ( 1. + std::fabs( b ) );
}
static std::string str( double v ){
  std::ostringstream o; o << std::setprecision(8) << v; return o.str();
}

// Whether calling f throws an exception EXC with error flag t
template <typename EXC, typename F>
static bool throws( int t, F&& f, bool disp=false ){
  try{ f(); }
  catch( EXC& e ){
    if( disp ) std::cout << "        " << e.what() << std::endl;
    return e.ierr() == t;
  }
  return false;
}

// Options for the tests, and the solvers nlp and mip
static void configure( MINLP& M, NLPS nlp, MIPS mip ){
  M.options.reset();
  M.options.DISPLEVEL     = 0;
  M.options.CVATOL        = M.options.CVRTOL = 1e-6;
  M.options.MSLOC         = 4;
  M.options.NLPSLV.SOLVER = nlp;
  M.options.MIPSLV.SOLVER = mip;
#ifdef CANON__USE_IPOPT
  if( ipopt_linmeth >= 0 ) M.options.NLPSLV.IPOPT.LINMETH = (mc::NLPSLV_IPOPT::Options::LINEAR_SOLVER)ipopt_linmeth;
#endif
}

// Documented example, with the constant 8 as parameter c if given:
//   min -6x-y  s.t.  0.3(x-c)^2+0.04(y-6)^4+0.1exp(2x)/y^4 <= 56,  1/x+1/y-sqrt(x)sqrt(y)+4 <= 0,
//   2x-5y+1 <= 0,  1 <= x,y <= 20,  y integer.   Optimum -56.981166 at (7.663529, 11) for c = 8
static void model_doc( MINLP& M, mc::FFGraph& DAG, bool param=false ){
  mc::FFVar X( &DAG ), Y( &DAG ), C( &DAG );
  M.set_dag( &DAG );
  M.add_var( X, 1, 20, 0 );
  M.add_var( Y, 1, 20, 1 );
  if( param ) M.add_par( C );
  M.set_obj( mc::BASE_OPT::MIN, -6*X-Y );
  if( param ) M.add_ctr( mc::BASE_OPT::LE, 0.3*pow(X-C,2)+0.04*pow(Y-6,4)+0.1*exp(2*X)/pow(Y,4)-56 );
  else        M.add_ctr( mc::BASE_OPT::LE, 0.3*pow(X-8,2)+0.04*pow(Y-6,4)+0.1*exp(2*X)/pow(Y,4)-56 );
  M.add_ctr( mc::BASE_OPT::LE, 1/X+1/Y-sqrt(X)*sqrt(Y)+4 );
  M.add_ctr( mc::BASE_OPT::LE, 2*X-5*Y+1 );
}
static bool optimum_doc( MINLP const& M, int flag ){
  auto const& inc = M.get_incumbent();
  return flag == MINLP::SUCCESSFUL && inc.x.size() == 2 && near( inc.f[0], -56.981166 )
      && near( inc.x[0], 7.663529 ) && near( inc.x[1], 11. );
}
static std::string value( MINLP const& M ){
  return M.get_incumbent().f.empty()? std::string( "none" ): str( M.get_incumbent().f[0] );
}

// Mixed-integer linear model: max 5x+4y s.t. 6x+4y <= 24, x+2y <= 6, x,y integer in [0,10].
// Optimum 20 at (4, 0)
static void model_milp( MINLP& M, mc::FFGraph& DAG ){
  mc::FFVar X( &DAG ), Y( &DAG );
  M.set_dag( &DAG );
  M.add_var( X, 0, 10, 1 );
  M.add_var( Y, 0, 10, 1 );
  M.set_obj( mc::BASE_OPT::MAX, 5*X+4*Y );
  M.add_ctr( mc::BASE_OPT::LE, 6*X+4*Y-24 );
  M.add_ctr( mc::BASE_OPT::LE, X+2*Y-6 );
}

// Convex MINLP with four integer variables, for a branch-and-bound tree of some size:
//   min sum_i (y_i-a_i)^2 + (z-0.5)^2  s.t.  y_1+y_2+y_3+y_4 <= 7,  y_i integer in [0,5],  z in [0,2],
// with a = (0.3, 1.7, 2.4, 3.6).  Optimum 0.70 at y = (0, 2, 2, 3), z = 0.5
static void model_tree( MINLP& M, mc::FFGraph& DAG ){
  double const a[4] = { 0.3, 1.7, 2.4, 3.6 };
  std::vector<mc::FFVar> Y( 4 );
  mc::FFVar Z( &DAG ), obj = sqr( Z-0.5 ), sum = 0.;
  M.set_dag( &DAG );
  for( unsigned i=0; i<4; i++ ){
    Y[i].set( &DAG );
    M.add_var( Y[i], 0, 5, 1 );
    obj += sqr( Y[i]-a[i] );
    sum += Y[i];
  }
  M.add_var( Z, 0, 2 );
  M.set_obj( mc::BASE_OPT::MIN, obj );
  M.add_ctr( mc::BASE_OPT::LE, sum-7 );
}
static bool optimum_tree( MINLP const& M, int flag ){
  auto const& inc = M.get_incumbent();
  return flag == MINLP::SUCCESSFUL && inc.x.size() == 5 && near( inc.f[0], 0.70, 1e-4 )
      && near( inc.x[0], 0., 1e-4 ) && near( inc.x[1], 2., 1e-4 ) && near( inc.x[2], 2., 1e-4 ) && near( inc.x[3], 3., 1e-4 )
      && near( inc.x[4], 0.5, 1e-3 );
}

// Models with variables that take no part in the master MIP, where they are free within their
// bounds: u in [3,4] and the integer w in [-6.5,-2.5] appear in no function (free), and the
// documented MINLP or the mixed-integer linear model is in the other two variables
static void model_free( MINLP& M, mc::FFGraph& DAG, bool linear ){
  mc::FFVar U( &DAG ), W( &DAG ), X( &DAG ), Y( &DAG );
  M.set_dag( &DAG );
  M.add_var( U, 3, 4 );
  M.add_var( W, -6.5, -2.5, 1 );
  if( linear ){
    M.add_var( X, 0, 10, 1 );
    M.add_var( Y, 0, 10, 1 );
    M.set_obj( mc::BASE_OPT::MAX, 5*X+4*Y );
    M.add_ctr( mc::BASE_OPT::LE, 6*X+4*Y-24 );
    M.add_ctr( mc::BASE_OPT::LE, X+2*Y-6 );
  }
  else{
    M.add_var( X, 1, 20, 0 );
    M.add_var( Y, 1, 20, 1 );
    M.set_obj( mc::BASE_OPT::MIN, -6*X-Y );
    M.add_ctr( mc::BASE_OPT::LE, 0.3*pow(X-8,2)+0.04*pow(Y-6,4)+0.1*exp(2*X)/pow(Y,4)-56 );
    M.add_ctr( mc::BASE_OPT::LE, 1/X+1/Y-sqrt(X)*sqrt(Y)+4 );
    M.add_ctr( mc::BASE_OPT::LE, 2*X-5*Y+1 );
  }
}
static bool optimum_free( MINLP const& M, int flag, bool linear ){
  auto const& inc = M.get_incumbent();
  if( flag != MINLP::SUCCESSFUL || inc.x.size() != 4 ) return false;
  bool const free_ok = inc.x[0] >= 3. && inc.x[0] <= 4. && inc.x[1] >= -6.5 && inc.x[1] <= -2.5 && inc.x[1] == std::round( inc.x[1] );
  return free_ok && ( linear? near( inc.f[0], 20. ) && near( inc.x[2], 4. ) && near( inc.x[3], 0. )
                            : near( inc.f[0], -56.981166 ) && near( inc.x[2], 7.663529 ) && near( inc.x[3], 11. ) );
}
static std::string point( MINLP const& M ){
  std::string s;
  for( double x : M.get_incumbent().x ) s += ( s.empty()? "": ", " ) + str( x );
  return s;
}

// Continuous model: min (x-2)^2+(y-1)^2 s.t. x+y <= 2, x,y in [0,3]. Optimum 0.5 at (1.5, 0.5)
static void model_nlp( MINLP& M, mc::FFGraph& DAG ){
  mc::FFVar X( &DAG ), Y( &DAG );
  M.set_dag( &DAG );
  M.add_var( X, 0, 3 );
  M.add_var( Y, 0, 3 );
  M.set_obj( mc::BASE_OPT::MIN, sqr(X-2)+sqr(Y-1) );
  M.add_ctr( mc::BASE_OPT::LE, X+Y-2 );
}

////////////////////////////////////////////////////////////////////////
// One NLP solver with one MIP solver
////////////////////////////////////////////////////////////////////////
static void test_pair( NLPS nlp, MIPS mip )
{
  std::cout << NLP::name( nlp ) << " with " << MIP::name( mip ) << std::endl;

  mc::FFGraph DAG;
  MINLP M;
  model_doc( M, DAG );
  configure( M, nlp, mip );
  M.options.LINMETH = MINLP::Options::CVX;
  auto const elapsed = []( std::chrono::steady_clock::time_point const& t0 )
    { return std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count(); };
  auto t0 = std::chrono::steady_clock::now();
  M.setup();
  double const tset = elapsed( t0 );
  t0 = std::chrono::steady_clock::now();
  int flag = M.optimize();
  double const tel1 = elapsed( t0 ), tall1 = M.stats.to_time( M.stats.walltime_all );
  check( optimum_doc( M, flag ) && M.local_solver().solver() == nlp && M.master_solver().solver() == mip,
         "documented MINLP, outer approximation (CVX): " + value( M ) + " (-56.981166 at 7.663529, 11)" );
  check( M.is_feasible( 1e-5 ), "incumbent feasible" );

  // The statistics are those of one solve, from which the time limit is counted: the time of a
  // solve counts once, and a second solve on the same setup starts from the time of the setup
  t0 = std::chrono::steady_clock::now();
  flag = M.optimize();
  double const tel2 = elapsed( t0 ), tall2 = M.stats.to_time( M.stats.walltime_all );
  check( optimum_doc( M, flag ) && tall1 > 0. && tall1 <= tset + tel1 + 1e-3 && tall2 > 0. && tall2 <= tset + tel2 + 1e-3,
         "solved twice on one setup: total time " + str( tall1 ) + " s then " + str( tall2 ) + " s, for a setup of "
         + str( tset ) + " s and solves of " + str( tel1 ) + " s and " + str( tel2 ) + " s" );

  mc::FFGraph DAGT;
  MINLP MT;
  model_tree( MT, DAGT );
  configure( MT, nlp, mip );
  MT.options.LINMETH = MINLP::Options::CVX;
  MT.setup();
  flag = MT.optimize();
  check( optimum_tree( MT, flag ), "convex MINLP with 4 integers, outer approximation (CVX): " + value( MT ) + " (0.70 at 0, 2, 2, 3, 0.5)" );

  // Copy of the solver, with its own DAG and solvers
  MINLP M2( M );
  flag = M2.optimize();
  check( optimum_doc( M2, flag ) && M2.local_solver().solver() == nlp && M2.master_solver().solver() == mip,
         "copy of the solver: " + value( M2 ) );

  // Variables that are in no cut of the master MIP get a value within their bounds
  mc::FFGraph DAGF;
  MINLP MF;
  model_free( MF, DAGF, false );
  configure( MF, nlp, mip );
  MF.options.LINMETH = MINLP::Options::CVX;
  MF.setup();
  flag = MF.optimize();
  check( optimum_free( MF, flag, false ), "documented MINLP with two free variables in [3,4] and {-6,...,-3}: " + value( MF ) + " at " + point( MF ) );

  // Penalty-based linearization
  M.options.LINMETH = MINLP::Options::PENAL;
  M.setup();
  flag = M.optimize();
  check( optimum_doc( M, flag ), "outer approximation (PENAL): " + value( M ) );

  // Parameter value given at the solve
  mc::FFGraph DAGP;
  MINLP MP;
  model_doc( MP, DAGP, true );
  configure( MP, nlp, mip );
  MP.options.LINMETH = MINLP::Options::CVX;
  MP.setup();
  double c = 8.;
  flag = MP.optimize( nullptr, nullptr, &c );
  check( optimum_doc( MP, flag ), "with the parameter c = 8: " + value( MP ) );
  check( throws<MINLP::Exceptions>( MINLP::Exceptions::PARAM, [&]{ MP.optimize(); } ), "missing parameter value: refused (MINLPSLV PARAM)" );
}

////////////////////////////////////////////////////////////////////////
// One NLP solver, with a MIP solver that may not be available
////////////////////////////////////////////////////////////////////////
static void test_nlp( NLPS nlp, MIPS mip )
{
  std::cout << NLP::name( nlp ) << ", MIP solver " << MIP::name( mip ) << ( MIP::available( mip )? "": " (not available)" ) << std::endl;

  // Branch-and-bound: NLP relaxations only
  {
    mc::FFGraph DAG;
    MINLP M;
    model_doc( M, DAG );
    configure( M, nlp, mip );
    M.options.SEARCHALG = MINLP::Options::BB;
    M.options.MAXITER   = 0;
    M.setup();
    int flag = M.optimize();
    check( optimum_doc( M, flag ), "documented MINLP, branch-and-bound: " + value( M ) );
  }

  // Branch-and-bound on a larger tree, serial and with worker threads: each worker solves with
  // its own copy of the MINLP solver, hence of the NLP solver
  {
    // Ipopt older than 3.14 cannot run MUMPS in several threads
    bool parallel = true;
#ifdef CANON__USE_IPOPT
 #if !defined(IPOPT_VERSION_MAJOR) || !defined(IPOPT_VERSION_MINOR) || IPOPT_VERSION_MAJOR < 3 || ( IPOPT_VERSION_MAJOR == 3 && IPOPT_VERSION_MINOR < 14 )
    if( nlp == NLP::IPOPT && ipopt_linmeth == mc::NLPSLV_IPOPT::Options::MUMPS ) parallel = false;
 #endif
#endif
    for( unsigned nthreads : { 1, 2, 4 } ){
      if( nthreads > 1 && !parallel ){
        std::cout << "        branch-and-bound with " << nthreads << " threads not run: MUMPS is not thread-safe in this Ipopt version\n";
        continue;
      }
      mc::FFGraph DAG;
      MINLP M;
      model_tree( M, DAG );
      configure( M, nlp, mip );
      M.options.SEARCHALG  = MINLP::Options::BB;
      M.options.MAXITER    = 0;
      M.options.SBBTHREADS = nthreads;
      M.setup();
      int flag = M.optimize();
      check( optimum_tree( M, flag ) && M.local_solver().solver() == nlp,
             "convex MINLP with 4 integers, branch-and-bound with " + std::to_string( nthreads ) + " thread(s): " + value( M ) + " (0.70 at 0, 2, 2, 3, 0.5)" );
    }
  }

  // Continuous model: no MIP solver needed
  {
    mc::FFGraph DAG;
    MINLP M;
    model_nlp( M, DAG );
    configure( M, nlp, mip );
    M.setup();
    int flag = M.optimize();
    auto const& inc = M.get_incumbent();
    check( flag == MINLP::SUCCESSFUL && inc.x.size() == 2 && near( inc.f[0], 0.5, 1e-4 ) && near( inc.x[0], 1.5, 1e-3 ) && near( inc.x[1], 0.5, 1e-3 ),
           "continuous model: " + value( M ) + " (0.5 at 1.5, 0.5)" );
  }
}

////////////////////////////////////////////////////////////////////////
// One MIP solver, with an NLP solver that may not be available
////////////////////////////////////////////////////////////////////////
static void test_mip( NLPS nlp, MIPS mip )
{
  std::cout << MIP::name( mip ) << ", NLP solver " << NLP::name( nlp ) << ( NLP::available( nlp )? "": " (not available)" ) << std::endl;
  mc::FFGraph DAG;
  MINLP M;
  model_milp( M, DAG );
  configure( M, nlp, mip );
  M.setup();
  int flag = M.optimize();
  auto const& inc = M.get_incumbent();
  check( flag == MINLP::SUCCESSFUL && inc.x.size() == 2 && near( inc.f[0], 20. ) && near( inc.x[0], 4. ) && near( inc.x[1], 0. ),
         "mixed-integer linear model: " + value( M ) + " (20 at 4, 0)" );

  mc::FFGraph DAGF;
  MINLP MF;
  model_free( MF, DAGF, true );
  configure( MF, nlp, mip );
  MF.setup();
  flag = MF.optimize();
  check( optimum_free( MF, flag, true ), "with two free variables in [3,4] and {-6,...,-3}: " + value( MF ) + " at " + point( MF ) );
}

////////////////////////////////////////////////////////////////////////
// Solvers that are not compiled in, or cannot handle the model
////////////////////////////////////////////////////////////////////////
static void test_refused( std::vector<NLPS> const& nlps, std::vector<MIPS> const& mips )
{
  NLPS const nlp0 = nlps.empty()? NLP::Options().SOLVER: nlps.front();
  MIPS const mip0 = mips.empty()? MIP::Options().SOLVER: mips.front();

  for( int s = NLP::SNOPT; s <= NLP::TORCH; s++ ){
    NLPS const nlp = (NLPS)s;
    if( NLP::available( nlp ) && nlp != NLP::TORCH ) continue;
    mc::FFGraph DAG;
    MINLP M;
    model_doc( M, DAG );
    configure( M, nlp, mip0 );
    if( !NLP::available( nlp ) ){
      std::cout << "NLP solver " << NLP::name( nlp ) << ": not available in this build\n";
      check( throws<NLP::Exceptions>( NLP::Exceptions::UNAVAILABLE, [&]{ M.setup(); }, true ), "setup refused (NLPSLV UNAVAILABLE)" );
    }
    else{
      std::cout << "NLP solver " << NLP::name( nlp ) << ": no general constraints\n";
      check( throws<NLP::Exceptions>( NLP::Exceptions::UNSUPPORTED, [&]{ M.setup(); }, true ), "setup refused (NLPSLV UNSUPPORTED)" );
    }
    check( throws<MINLP::Exceptions>( MINLP::Exceptions::SETUP, [&]{ M.optimize(); } ) && M.get_incumbent().x.empty(),
           "optimize refused (MINLPSLV SETUP), no incumbent" );
    if( nlps.empty() || mips.empty() ) continue;
    M.options.NLPSLV.SOLVER = nlp0;
    M.options.LINMETH = MINLP::Options::CVX;
    M.setup();
    int const flag = M.optimize();
    check( optimum_doc( M, flag ), "then solved with " + NLP::name( nlp0 ) + " on the same object: " + value( M ) );
    // Selected again over a model that is set up: the former setup is not used
    M.options.NLPSLV.SOLVER = nlp;
    check( throws<NLP::Exceptions>( NLP::available( nlp )? NLP::Exceptions::UNSUPPORTED: NLP::Exceptions::UNAVAILABLE, [&]{ M.setup(); } )
           && throws<MINLP::Exceptions>( MINLP::Exceptions::SETUP, [&]{ M.optimize(); } ),
           "selected again after that: setup refused, then optimize refused" );
  }

  for( int s = MIP::GUROBI; s <= MIP::HIGHS; s++ ){
    MIPS const mip = (MIPS)s;
    if( MIP::available( mip ) || nlps.empty() ) continue;
    std::cout << "MIP solver " << MIP::name( mip ) << ": not available\n";
    mc::FFGraph DAG;
    MINLP M;
    model_doc( M, DAG );
    configure( M, nlp0, mip );
    M.options.LINMETH = MINLP::Options::CVX;
    M.setup();
    check( throws<MIP::Exceptions>( MIP::Exceptions::UNAVAILABLE, [&]{ M.optimize(); }, true ) && M.get_incumbent().x.empty(),
           "outer approximation refused at optimize (MIPSLV UNAVAILABLE), no incumbent" );
    mc::FFGraph DAGL;
    MINLP ML;
    model_milp( ML, DAGL );
    configure( ML, nlp0, mip );
    ML.setup();
    check( throws<MIP::Exceptions>( MIP::Exceptions::UNAVAILABLE, [&]{ ML.optimize(); } ) && ML.get_incumbent().x.empty(),
           "mixed-integer linear model refused at optimize" );
    if( mips.empty() ) continue;
    M.options.MIPSLV.SOLVER = mip0;
    int const flag = M.optimize();
    check( optimum_doc( M, flag ), "then solved with " + MIP::name( mip0 ) + " on the same object, without a new setup: " + value( M ) );
  }
}

////////////////////////////////////////////////////////////////////////
// Every pair of solvers in turn on one object
////////////////////////////////////////////////////////////////////////
static void test_change( std::vector<NLPS> const& nlps, std::vector<MIPS> const& mips )
{
  std::cout << "Documented MINLP with every pair of solvers on one object\n";
  mc::FFGraph DAG;
  MINLP M;
  model_doc( M, DAG );
  bool same = true;
  for( NLPS nlp : nlps )
    for( MIPS mip : mips ){
      configure( M, nlp, mip );
      M.options.LINMETH = MINLP::Options::CVX;
      M.setup();
      int flag = M.optimize();
      std::cout << "  " << std::left << std::setw(7) << NLP::name( nlp ) << std::setw(8) << MIP::name( mip )
                << "status " << flag << "  " << value( M ) << std::endl;
      same = same && optimum_doc( M, flag ) && M.local_solver().solver() == nlp && M.master_solver().solver() == mip;
    }
  check( same, "same optimum with " + std::to_string( nlps.size() ) + " NLP x " + std::to_string( mips.size() ) + " MIP solver(s)" );

  // The NLP solver is the one selected at setup
  if( nlps.size() > 1 ){
    M.options.NLPSLV.SOLVER = nlps.front();
    int flag = M.optimize();
    check( optimum_doc( M, flag ) && M.local_solver().solver() == nlps.back(),
           "options.NLPSLV.SOLVER changed without a new setup: still solved with " + NLP::name( nlps.back() ) );
  }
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
  std::cout << "\nMIP solvers:";
  for( int s = MIP::GUROBI; s <= MIP::HIGHS; s++ )
    std::cout << "  " << MIP::name( (MIPS)s ) << ( MIP::available( (MIPS)s )? " [on]": " [off]" );
  std::cout << std::endl;

  // NLP solvers that handle general constraints and run on this machine
  std::vector<NLPS> nlps;
  for( int s = NLP::SNOPT; s <= NLP::SLSQP; s++ ){
    NLPS const nlp = (NLPS)s;
    if( !NLP::available( nlp ) ) continue;
    mc::FFGraph DAG;
    MINLP M;
    model_nlp( M, DAG );
    configure( M, nlp, MIP::Options().SOLVER );
    bool usable = false;
    try{ M.setup(); usable = ( M.optimize() == MINLP::SUCCESSFUL ); }
    catch( NLP::Exceptions& e ){ std::cout << "        " << e.what() << std::endl; }
    if( usable ) nlps.push_back( nlp );
    else std::cout << NLP::name( nlp ) << ": SKIPPED, cannot solve a model on this machine"
                   << ( nlp == NLP::IPOPT? " (linear solver not in this Ipopt build?)": "" ) << std::endl;
  }

  // MIP solvers that can start a model on this machine
  std::vector<MIPS> mips;
  for( int s = MIP::GUROBI; s <= MIP::HIGHS; s++ ){
    MIPS const mip = (MIPS)s;
    if( !MIP::available( mip ) ) continue;
    MIP P;
    P.options.SOLVER = mip;
    try{ P.reset(); mips.push_back( mip ); }
    catch( MIP::Exceptions& e ){
      std::cout << MIP::name( mip ) << ": SKIPPED, cannot start a model\n        " << e.what() << std::endl;
    }
  }

  // A solver of the other kind for the tests that need one only: one that is not available
  // if any, to show that it is not needed
  NLPS nlp_other = nlps.empty()? NLP::Options().SOLVER: nlps.front();
  for( int s = NLP::SNOPT; s <= NLP::TORCH; s++ ) if( !NLP::available( (NLPS)s ) ){ nlp_other = (NLPS)s; break; }
  MIPS mip_other = mips.empty()? MIP::Options().SOLVER: mips.front();
  for( int s = MIP::GUROBI; s <= MIP::HIGHS; s++ ) if( !MIP::available( (MIPS)s ) ){ mip_other = (MIPS)s; break; }

  for( NLPS nlp : nlps )
    for( MIPS mip : mips ) test_pair( nlp, mip );
  for( NLPS nlp : nlps ) test_nlp( nlp, mip_other );
  for( MIPS mip : mips ) test_mip( nlp_other, mip );
  test_refused( nlps, mips );
  if( !nlps.empty() && !mips.empty() ) test_change( nlps, mips );

  if( nlps.empty() && mips.empty() ){
    std::cout << ( nfail? "FAILED: " + std::to_string( nfail ): std::string( "SKIPPED: no solver to test" ) ) << std::endl;
    return nfail? nfail: 77;
  }
  std::cout << ( nfail? "FAILED: " + std::to_string( nfail ): std::string( "PASSED" ) ) << std::endl;
  return nfail;
}
