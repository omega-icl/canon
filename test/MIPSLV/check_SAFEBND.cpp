// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Checks of the safe bounds of mc::MIPSLV (mc::MIPSLV::Options::SAFEBND) on random
// linear programs with coefficients over six orders of magnitude, against the optimum of the
// same model solved at the tightest tolerances:
//  - feasible LP: the bound is proven, on the safe side of the optimum, and close to it
//  - infeasible LP: infeasibility is proven
//  - MIP: SAFELP backs off the solver's bound; SAFEALL bounds the continuous relaxation
//  - an objective floor is returned when tighter
//  - LP with wide variable ranges (up to 1e7): the bound stays close to the optimum
//  - LP with variables unbounded on one or both sides: the bound is proven and on the safe side;
//    the number of models where it is not close to the optimum is reported
//  - NOSAFE is the default of mc::MIPSLV, SAFELP that of mc::MINLPBND (see check_MINLPBND)
// Usage: check_SAFEBND [GUROBI|CPLEX|HIGHS] [number of models]
// Returns 0 if all checks pass, 1 otherwise, 77 if the MIP solver is not compiled in.
#include <cstdlib>
#include <cstring>
#include <random>

#ifdef MC__USE_BOOST
 #include "mcboost.hpp"
 typedef boost::numeric::interval_lib::save_state<boost::numeric::interval_lib::rounded_transc_opp<double>> T_boost_round;
 typedef boost::numeric::interval_lib::checking_base<double> T_boost_check;
 typedef boost::numeric::interval_lib::policies<T_boost_round,T_boost_check> T_boost_policy;
 typedef boost::numeric::interval<double,T_boost_policy> I;
#else
 #include "interval.hpp"
 typedef mc::Interval I;
#endif
#include "mipslv.hpp"

static int nfail = 0, nok = 0;
#define CHECK(cond,msg) do{ if(cond) ++nok; else { ++nfail; std::cout << "  FAIL " << msg << std::endl; } }while(0)

typedef mc::MIPSLV<I> MIP;

struct Model
{
  unsigned n, m;
  std::vector<double> lb, ub, obj, rhs;
  std::vector<bool> integer;
  std::vector<std::vector<std::pair<unsigned,double>>> row;
  std::vector<int> type; // 0: EQ, 1: LE, 2: GE
  bool minimize;
};

static void build( MIP& S, Model const& M, bool const withint )
{
  S.reset();
  std::vector<MIP::Var> x( M.n );
  for( unsigned j=0; j<M.n; ++j )
    x[j] = S.add_variable( M.lb[j], M.ub[j], withint && M.integer[j]? MIP::INTEGER: MIP::CONTINUOUS );
  for( unsigned i=0; i<M.m; ++i ){
    MIP::Expr e;
    for( auto const& [j,a] : M.row[i] ) e.add( a, x[j] );
    S.add_constraint( e, M.type[i]==0? mc::BASE_OPT::EQ: M.type[i]==1? mc::BASE_OPT::LE: mc::BASE_OPT::GE, MIP::Expr( M.rhs[i] ) );
  }
  MIP::Expr o( 0.5 );
  for( unsigned j=0; j<M.n; ++j ) o.add( M.obj[j], x[j] );
  S.set_objective( o, M.minimize? mc::BASE_OPT::MIN: mc::BASE_OPT::MAX );
}

int main( int argc, char** argv )
{
  MIP::SOLVER_TYPE solver = MIP::Options().SOLVER;
  int nmod = 300;
  for( int a=1; a<argc; ++a ){
    if(      !std::strcmp( argv[a], "GUROBI" ) ) solver = MIP::GUROBI;
    else if( !std::strcmp( argv[a], "CPLEX"  ) ) solver = MIP::CPLEX;
    else if( !std::strcmp( argv[a], "HIGHS"  ) ) solver = MIP::HIGHS;
    else nmod = std::atoi( argv[a] );
  }
  if( !MIP::available( solver ) ){
    std::cout << "MIP solver " << MIP::name( solver ) << " not compiled in" << std::endl;
    return 77;
  }
  std::cout << "MIP solver: " << MIP::name( solver ) << std::endl;
  CHECK( MIP::Options().SAFEBND == MIP::NOSAFE, "NOSAFE is the default" );

  std::mt19937 gen( 11 );
  std::uniform_real_distribution<> U( 0., 1. );
  double maxgap = 0.;
  int nfeas = 0, ninf = 0, nmip = 0;
  for( int t=0; t<nmod; ++t ){
    // Random model, feasible at a point x0 unless a contradiction is added
    Model M;
    M.n = 2 + gen()%7; M.m = 1 + gen()%8; M.minimize = gen()%2;
    std::vector<double> x0( M.n );
    for( unsigned j=0; j<M.n; ++j ){
      double const c = std::round( 10.*U(gen) - 5. ), w = std::pow( 10., 3.*U(gen)-1. );
      M.lb.push_back( c - std::ceil(w) ); M.ub.push_back( c + std::ceil(w) );
      x0[j] = std::round( M.lb[j] + U(gen)*( M.ub[j]-M.lb[j] ) );
      M.obj.push_back( ( U(gen) < 0.2? 0.: ( 2.*U(gen)-1. ) * std::pow( 10., 4.*U(gen)-2. ) ) );
      M.integer.push_back( gen()%2 );
    }
    for( unsigned i=0; i<M.m; ++i ){
      std::vector<std::pair<unsigned,double>> r; double act = 0.;
      for( unsigned j=0; j<M.n; ++j ){
        if( U(gen) > 0.6 ) continue;
        double const a = ( 2.*U(gen)-1. ) * std::pow( 10., 6.*U(gen)-3. );
        r.push_back( { j, a } ); act += a * x0[j];
      }
      if( r.empty() ){ r.push_back( { 0, 1. } ); act = x0[0]; }
      int const ty = gen()%3;
      M.row.push_back( r ); M.type.push_back( ty );
      M.rhs.push_back( ty==0? act: ty==1? act + U(gen)*std::fabs(act): act - U(gen)*std::fabs(act) );
    }
    bool const infeasible = ( t%5 == 4 );
    if( infeasible ){
      // two rows that contradict each other: r >= b + d and r <= b - d
      auto const r = M.row[0]; double act = 0.; for( auto const& [j,a] : r ) act += a * x0[j];
      double const d = 1e-3 * ( 1. + std::fabs( act ) );
      M.row.push_back( r ); M.type.push_back( 2 ); M.rhs.push_back( act + d );
      M.row.push_back( r ); M.type.push_back( 1 ); M.rhs.push_back( act - d );
      M.type[0] = 1; M.rhs[0] = act + 10.*d; // keep row 0 loose
      M.m += 2;
    }
    std::string const tag = "model " + std::to_string( t );
    double const sgn = M.minimize? 1.: -1.;

    // Reference: solver's value at the tightest tolerances
    MIP R; R.options.SOLVER = solver; R.options.DISPLEVEL = 0; R.options.FEASTOL = R.options.OPTIMTOL = 1e-9;
    R.options.SAFEBND = MIP::NOSAFE;
    build( R, M, false ); R.solve();
    MIP S; S.options.SOLVER = solver; S.options.DISPLEVEL = 0; S.options.SAFEBND = MIP::SAFELP;
    build( S, M, false ); S.solve();

    if( infeasible ){
      ++ninf;
      CHECK( S.get_status() == MIP::INFEASIBLE && S.bound_proven(), tag+" infeasibility proven (status " << S.get_status() << ")" );
      continue;
    }
    if( R.get_status() != MIP::OPTIMAL ){ std::cout << "  " << tag << ": reference status " << R.get_status() << ", skipped\n"; continue; }
    ++nfeas;
    double const ref = R.get_objective();
    double const scale = 1. + std::fabs( ref );
    CHECK( S.get_status() == MIP::OPTIMAL && S.bound_proven(), tag+" bound proven (status " << S.get_status() << ")" );
    if( S.get_status() != MIP::OPTIMAL ) continue;
    double const bnd = S.get_objective_bound();
    CHECK( sgn*( bnd - ref ) <= 1e-7*scale, tag+" bound " << bnd << " on the safe side of " << ref );
    CHECK( sgn*( ref - bnd ) <= 1e-5*scale, tag+" bound " << bnd << " close to " << ref );
    maxgap = std::max( maxgap, sgn*( ref - bnd ) / scale );

    // Objective floor: returned when tighter than the bound of the solve, not otherwise
    S.set_objective_floor( bnd + sgn*1. ); S.solve();
    CHECK( std::fabs( S.get_objective_bound() - ( bnd + sgn*1. ) ) < 1e-12*scale && !S.bound_proven(), tag+" tighter floor returned" );
    S.set_objective_floor( bnd - sgn*1. ); S.solve();
    CHECK( S.get_objective_bound() == bnd && S.bound_proven(), tag+" looser floor ignored" );

    // MIP: SAFELP backs off the solver's bound, SAFEALL bounds the continuous relaxation
    // (only if an integer variable takes part in the model)
    bool hasint = false;
    for( unsigned j=0; j<M.n; ++j ){
      if( !M.integer[j] ) continue;
      if( M.obj[j] != 0. ) hasint = true;
      for( auto const& r : M.row ) for( auto const& [k,a] : r ) if( k == j && a != 0. ) hasint = true;
    }
    if( t%3 || !hasint ) continue;
    MIP RI; RI.options.SOLVER = solver; RI.options.DISPLEVEL = 0; RI.options.MIPRELGAP = 0.; RI.options.MIPABSGAP = 0.;
    RI.options.SAFEBND = MIP::NOSAFE;
    build( RI, M, true ); RI.solve();
    if( RI.get_status() != MIP::OPTIMAL ) continue;
    ++nmip;
    double const refi = RI.get_objective_bound(), scalei = 1. + std::fabs( refi );
    MIP SI; SI.options = RI.options; SI.options.SAFEBND = MIP::SAFELP;
    build( SI, M, true ); SI.solve();
    CHECK( SI.get_status() == MIP::OPTIMAL && !SI.bound_proven(), tag+" MIP bound not proven with SAFELP" );
    double const bndi = SI.get_objective_bound();
    CHECK( sgn*( bndi - refi ) < 0. && sgn*( refi - bndi ) <= 3e-6*scalei, tag+" MIP bound " << bndi << " backed off from " << refi );
    MIP SA; SA.options = RI.options; SA.options.SAFEBND = MIP::SAFEALL;
    build( SA, M, true ); SA.solve();
    CHECK( SA.get_status() == MIP::OPTIMAL && SA.bound_proven(), tag+" relaxed MIP bound proven with SAFEALL" );
    double const bnda = SA.get_objective_bound();
    CHECK( sgn*( bnda - ref ) <= 1e-7*scale && sgn*( ref - bnda ) <= 1e-5*scale, tag+" SAFEALL bound " << bnda << " is that of the relaxation " << ref );
  }

  // Wide and infinite variable ranges: the multipliers of the solver are dual feasible within its
  // tolerance only, which costs the bound the residual of a variable times the width of its
  // range. The bound is to stay close to the optimum nonetheless: the multipliers are repaired
  // (in mc::MIPSLV) and the LP is solved again with tighter tolerances if needed (SAFEPOLISH). Each
  // model is bounded: its objective is a combination of its rows, plus terms that point to the
  // finite bounds of the variables
  int nwide = 0, nunbnd = 0, nloose = 0;
  double maxgapw = 0.;
  for( int t=0; t<nmod; ++t ){
    Model M;
    M.n = 2 + gen()%7; M.m = 1 + gen()%8; M.minimize = gen()%2;
    std::vector<double> x0( M.n );
    std::vector<int> kind( M.n ); // 0: wide, 1: no upper bound, 2: no lower bound, 3: neither
    bool unbnd = false;
    for( unsigned j=0; j<M.n; ++j ){
      double const c = std::round( 10.*U(gen) - 5. ), w = std::ceil( std::pow( 10., 7.*U(gen) ) );
      kind[j] = ( t%2? gen()%4: 0 );
      if( kind[j] ) unbnd = true;
      M.lb.push_back( kind[j] >= 2? -1e30: c - w ); M.ub.push_back( kind[j] % 2? 1e30: c + w );
      x0[j] = c + std::round( ( 2.*U(gen)-1. ) * std::min( w, 10. ) );
      M.obj.push_back( 0. ); M.integer.push_back( false );
    }
    for( unsigned i=0; i<M.m; ++i ){
      std::vector<std::pair<unsigned,double>> r; double act = 0.;
      for( unsigned j=0; j<M.n; ++j ){
        if( U(gen) > 0.6 ) continue;
        double const a = ( 2.*U(gen)-1. ) * std::pow( 10., 4.*U(gen)-2. );
        r.push_back( { j, a } ); act += a * x0[j];
      }
      if( r.empty() ){ r.push_back( { 0, 1. } ); act = x0[0]; }
      int const ty = gen()%3;
      M.row.push_back( r ); M.type.push_back( ty );
      M.rhs.push_back( ty==0? act: ty==1? act + U(gen)*std::fabs(act): act - U(gen)*std::fabs(act) );
      // weight of the row in the objective (minimized): any sign for EQ, <= 0 for LE, >= 0 for GE
      double const y = ( U(gen) < 0.3? 0.: std::pow( 10., 2.*U(gen)-1. ) * ( ty==0? ( gen()%2? 1.: -1. ): ty==1? -1.: 1. ) );
      for( auto const& [j,a] : r ) M.obj[j] += a * y;
    }
    for( unsigned j=0; j<M.n; ++j ){
      // term of the variable in the objective (minimized): >= 0 without an upper bound, <= 0
      // without a lower bound, none without either
      if( kind[j] == 3 || U(gen) < 0.2 ) continue;
      double const s = std::pow( 10., 2.*U(gen)-1. );
      M.obj[j] += ( kind[j] == 1? s: kind[j] == 2? -s: ( gen()%2? s: -s ) );
    }
    if( !M.minimize ) for( auto& c : M.obj ) c = -c;
    std::string const tag = std::string( unbnd? "unbounded": "wide" ) + " model " + std::to_string( t );
    double const sgn = M.minimize? 1.: -1.;

    MIP R; R.options.SOLVER = solver; R.options.DISPLEVEL = 0; R.options.FEASTOL = R.options.OPTIMTOL = 1e-9;
    R.options.SAFEBND = MIP::NOSAFE;
    build( R, M, false ); R.solve();
    if( R.get_status() != MIP::OPTIMAL ){ std::cout << "  " << tag << ": reference status " << R.get_status() << ", skipped\n"; continue; }
    MIP S; S.options.SOLVER = solver; S.options.DISPLEVEL = 0; S.options.SAFEBND = MIP::SAFELP;
    build( S, M, false ); S.solve();
    ( unbnd? nunbnd: nwide )++;
    double const ref = R.get_objective();
    double const scale = 1. + std::fabs( ref );
    CHECK( S.get_status() == MIP::OPTIMAL && S.bound_proven(), tag+" bound proven (status " << S.get_status() << ")" );
    if( S.get_status() != MIP::OPTIMAL ) continue;
    double const bnd = S.get_objective_bound();
    CHECK( sgn*( bnd - ref ) <= 1e-7*scale, tag+" bound " << bnd << " on the safe side of " << ref );
    // closeness is not guaranteed with unbounded variables -- a degenerate LP may leave none
    if( unbnd && !( sgn*( ref - bnd ) <= 1e-5*scale ) ){
      ++nloose;
      continue;
    }
    CHECK( sgn*( ref - bnd ) <= 1e-5*scale, tag+" bound " << bnd << " close to " << ref );
    maxgapw = std::max( maxgapw, sgn*( ref - bnd ) / scale );
  }

  std::cout << nfeas << " feasible LPs (largest relative correction " << maxgap << "), " << ninf
            << " infeasible LPs, " << nmip << " MIPs\n"
            << nwide << " LPs with wide variable ranges, " << nunbnd << " with unbounded variables of which "
            << nloose << " without a close bound (largest relative correction otherwise " << maxgapw << ")\n"
            << nok << " ok, " << nfail << " failed" << std::endl;
  return nfail? 1: 0;
}
