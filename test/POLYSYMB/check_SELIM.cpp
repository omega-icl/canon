// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Checks of mc::SElimEnv, the elimination of variables through equality constraints that can be
// inverted:
//  - single constraints: the expression built for the eliminated variable satisfies the
//    constraint it was inverted from, at random points -- linear and multilinear terms,
//    quotients with the variable in the numerator, univariate operations
//  - a constraint that cannot be inverted for a variable is left alone
//  - systems of constraints: the eliminated variables, computed in the order of elimination
//    from the independent ones, satisfy all the constraints they were eliminated from
//  - weights and options: a variable with a negative weight is kept; multilinear and nonlinear
//    inversions are switched off by ELIMMLIN and ELIMNLIN
//  - options belong to the object
//  - a MIP solver that is not compiled in is reported by an exception
//  - the default basis of the sparse polynomials (a static option of mc::SPoly) is neither read
//    nor written: the same eliminations with the Chebyshev basis as the default
// Usage: check_SELIM [GUROBI|CPLEX|HIGHS]   (default: first MIP solver compiled in)
// Returns 0 if all checks pass, 1 otherwise, 77 if no MIP solver is compiled in.
#include <cstring>
#include <functional>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include "selim.hpp"

typedef mc::SElimEnv SELIM;
typedef SELIM::t_MIP MIP;
using mc::FFVar;

static int nfail = 0, nok = 0;
#define CHECK(cond,msg) do{ if(cond){ ++nok; std::cout << "  ok   " << msg << std::endl; } \
                            else { ++nfail; std::cout << "  FAIL " << msg << std::endl; } }while(0)

static MIP::SOLVER_TYPE solver = MIP::Options().SOLVER;

static void setopt( SELIM& SE )
{
  SE.options.MIPSLV.SOLVER    = solver;
  SE.options.MIPSLV.DISPLEVEL = 0;
}

// Largest residual of the constraints that variables were eliminated from, at random points of
// the independent variables in [1,2]: the eliminated variables are computed from their
// expressions in the order of elimination
static double residual( mc::FFGraph& DAG, SELIM const& SE, std::vector<FFVar>& X )
{
  std::mt19937 gen( 3 ); std::uniform_real_distribution<> U( 1., 2. );
  double worst = 0.;
  for( int t=0; t<20; ++t ){
    std::vector<double> x( X.size() ); for( auto& xi : x ) xi = U( gen );
    for( auto const& [pvar,pctr,pexpr] : SE.VarElim() ){
      unsigned i = 0; for( ; i<X.size(); ++i ) if( X[i].id() == pvar->id() ) break;
      DAG.eval( 1, pexpr, &x[i], X.size(), X.data(), x.data() );
    }
    for( auto const& [pvar,pctr,pexpr] : SE.VarElim() ){
      double res = 0.;
      DAG.eval( 1, pctr, &res, X.size(), X.data(), x.data() );
      if( !( std::fabs( res ) <= worst ) ) worst = std::fabs( res );
    }
  }
  return worst;
}

// One constraint f(X) = 0 in NX variables, with a positive weight on X[0] and the other variables
// kept by negative weights: X[0] is to be eliminated if <a>invertible</a>, and no variable otherwise
static void single( std::string const& name, unsigned const NX, std::function<FFVar(std::vector<FFVar>&)> f,
                    bool const invertible=true )
{
  mc::FFGraph DAG;
  std::vector<FFVar> X( NX ), F( 1 );
  for( auto& x : X ) x.set( &DAG );
  F[0] = f( X );
  SELIM SE( &DAG ); setopt( SE );
  std::map<FFVar,double,mc::lt_FFVar> wei;
  for( auto const& x : X ) wei[x] = -1.;
  wei[X[0]] = 1.;
  try{
    SE.process( F, wei );
    if( !invertible ){
      CHECK( SE.VarElim().empty(), name << ": no elimination" );
      return;
    }
    bool const elim0 = SE.VarElim().size() == 1 && std::get<0>( SE.VarElim().front() )->id() == X[0].id();
    double const res = elim0? residual( DAG, SE, X ): 1.;
    CHECK( elim0 && res < 1e-9, name << ": x0 eliminated, residual " << res );
  }
  catch( SELIM::Exceptions& e ){ ++nfail; std::cout << "  FAIL " << name << ": exception " << e.what() << std::endl; }
}

int main( int argc, char** argv )
{
  for( int a=1; a<argc; ++a ){
    if(      !std::strcmp( argv[a], "GUROBI" ) ) solver = MIP::GUROBI;
    else if( !std::strcmp( argv[a], "CPLEX"  ) ) solver = MIP::CPLEX;
    else if( !std::strcmp( argv[a], "HIGHS"  ) ) solver = MIP::HIGHS;
  }
  if( !MIP::available( solver ) ){
    std::cout << "MIP solver " << MIP::name( solver ) << " not compiled in" << std::endl;
    return 77;
  }
  std::cout << "MIP solver: " << MIP::name( solver ) << std::endl;

  std::cout << "\n=== SINGLE CONSTRAINTS" << std::endl;
  // documented example: the variable in the numerator of a quotient and in a product
  single( "3 x0 x2^2 / x1 - 2 x0 x1 - x0 - 1", 3, []( std::vector<FFVar>& X ){ return ( 3.*X[0]*sqr(X[2]) )/X[1] - 2.*X[0]*X[1] - X[0] - 1.; } );
  // numerator with a part independent of the eliminated variable
  single( "x0 + (1+x0)/x1 - 3", 2, []( std::vector<FFVar>& X ){ return X[0] + (1.+X[0])/X[1] - 3.; } );
  single( "x0 + (x2+x0)/x1 - 3", 3, []( std::vector<FFVar>& X ){ return X[0] + (X[2]+X[0])/X[1] - 3.; } );
  // quotient with a coefficient, and with a cofactor
  single( "x0 + 2 (1+x0)/x1 - 3", 2, []( std::vector<FFVar>& X ){ return X[0] + 2.*((1.+X[0])/X[1]) - 3.; } );
  single( "x0 + 2 x0/x1 - 3", 2, []( std::vector<FFVar>& X ){ return X[0] + 2.*(X[0]/X[1]) - 3.; } );
  single( "x0 + x2 ((1+x0)/x1) - 3", 3, []( std::vector<FFVar>& X ){ return X[0] + X[2]*((1.+X[0])/X[1]) - 3.; } );
  single( "x0 - (1+x0)/x1 - 3", 2, []( std::vector<FFVar>& X ){ return X[0] - (1.+X[0])/X[1] - 3.; } );
  // two quotients
  single( "(1+x0)/x1 + (2-x0)/x2 - 3", 3, []( std::vector<FFVar>& X ){ return (1.+X[0])/X[1] + (2.-X[0])/X[2] - 3.; } );
  // the variable in one term only
  single( "(1+x0)/x1 - 3", 2, []( std::vector<FFVar>& X ){ return (1.+X[0])/X[1] - 3.; } );
  single( "x1 x0 + x2 - 3", 3, []( std::vector<FFVar>& X ){ return X[1]*X[0] + X[2] - 3.; } );
  // quotient with a cofactor and a coefficient, the other variables in terms that cannot be inverted
  single( "x0 + 2 x2 ((1+x0)/(x1+cos(x1))) - 3 - sin(x2)", 3, []( std::vector<FFVar>& X ){ return X[0] + 2.*X[2]*((1.+X[0])/(X[1]+cos(X[1]))) - 3. - sin(X[2]); } );
  single( "x0 x2 - (x2 - x0 x1)/(x1+cos(x1)) - sin(x2)", 3, []( std::vector<FFVar>& X ){ return X[0]*X[2] - (X[2]-X[0]*X[1])/(X[1]+cos(X[1])) - sin(X[2]); } );
  single( "(1+x0)/(x1+cos(x1)) - 3 (2-x0)/(x2+cos(x2)) - 1", 3, []( std::vector<FFVar>& X ){ return (1.+X[0])/(X[1]+cos(X[1])) - 3.*((2.-X[0])/(X[2]+cos(X[2]))) - 1.; } );
  // the variable through univariate operations
  single( "exp(x0) x1 - 2", 2, []( std::vector<FFVar>& X ){ return exp(X[0])*X[1] - 2.; } );
  single( "sqrt(x0 + x1) - x2", 3, []( std::vector<FFVar>& X ){ return sqrt(X[0]+X[1]) - X[2]; } );
  single( "1/(x0 + x1) - x2", 3, []( std::vector<FFVar>& X ){ return 1./(X[0]+X[1]) - X[2]; } );
  single( "log(2 x0 + 1) - x1 - cos(x1)", 2, []( std::vector<FFVar>& X ){ return log(2.*X[0]+1.) - X[1] - cos(X[1]); } );
  // not linear in the variable, which is also in the quotient: no inverse
  single( "x0 (x0/(x1+cos(x1))) - 3", 2, []( std::vector<FFVar>& X ){ return X[0]*(X[0]/(X[1]+cos(X[1]))) - 3.; }, false );
  single( "x0 + cos(x0) - x1", 2, []( std::vector<FFVar>& X ){ return X[0] + cos(X[0]) - X[1]; }, false );

  std::cout << "\n=== SYSTEMS" << std::endl;
  {
    // Triangular system: x1 = x0 + 1, x2 x1 = 2, x3 = exp(x2) + x0: three variables eliminated
    mc::FFGraph DAG; std::vector<FFVar> X( 4 ); for( auto& x : X ) x.set( &DAG );
    std::vector<FFVar> F = { X[1] - X[0] - 1., X[2]*X[1] - 2., X[3] - exp( X[2] ) - X[0] };
    SELIM SE( &DAG ); setopt( SE );
    SE.process( F );
    double const res = residual( DAG, SE, X );
    CHECK( SE.VarElim().size() == 3 && SE.VarIndep().size() == 1 && res < 1e-9,
           "triangular system of 3 equations in 4 variables: " << SE.VarElim().size() << " eliminated, "
           << SE.VarIndep().size() << " independent, residual " << res );
    std::ostringstream os; os << SE;
    CHECK( os.str().find( "->" ) != std::string::npos, "eliminations displayed" );
    // a subset of the constraints
    SE.reset();
    SE.process( std::set<unsigned>( { 0, 2 } ), F );
    double const res2 = residual( DAG, SE, X );
    CHECK( SE.VarElim().size() == 2 && res2 < 1e-9, "subset of 2 equations: " << SE.VarElim().size() << " eliminated, residual " << res2 );
  }
  {
    // Mass balances of a mixer-splitter: x5 (x2 + a x3 + b x4) = x2 and two alike, x2 + x3 + x4 = 1
    mc::FFGraph DAG; std::vector<FFVar> X( 6 ); for( auto& x : X ) x.set( &DAG );
    std::vector<FFVar> F = { X[3]*( X[0] + 0.145*X[1] + 0.9895*X[2] ) - X[0],
                             X[4]*( 0.2937*X[0] + X[1] + 0.6463*X[2] ) - X[1],
                             X[5]*( 0.6191*X[0] + 0.2398*X[1] + X[2] ) - X[2],
                             X[0] + X[1] + X[2] - 1. };
    SELIM SE( &DAG ); setopt( SE );
    SE.process( F );
    double const res = residual( DAG, SE, X );
    CHECK( SE.VarElim().size() == 4 && SE.VarIndep().size() == 2 && res < 1e-9,
           "4 equations in 6 variables: " << SE.VarElim().size() << " eliminated, " << SE.VarIndep().size()
           << " independent, residual " << res );
  }

  std::cout << "\n=== WEIGHTS AND OPTIONS" << std::endl;
  {
    mc::FFGraph DAG; std::vector<FFVar> X( 3 ); for( auto& x : X ) x.set( &DAG );
    std::vector<FFVar> F = { X[1]*X[0] + X[2] - 3. };
    auto const eliminated = [&]( SELIM const& SE ){
      return SE.VarElim().empty()? -1: (int)std::get<0>( SE.VarElim().front() )->id().second; };
    {
      SELIM SE( &DAG ); setopt( SE );
      std::map<FFVar,double,mc::lt_FFVar> wei; wei[X[0]] = -1.; wei[X[1]] = -1.; wei[X[2]] = 1.;
      SE.process( F, wei );
      CHECK( eliminated( SE ) == 2 && residual( DAG, SE, X ) < 1e-9, "x1 x0 + x2 = 3, x0 and x1 kept by negative weights: x2 eliminated" );
    }
    {
      SELIM SE( &DAG ); setopt( SE );
      std::map<FFVar,double,mc::lt_FFVar> wei; wei[X[0]] = -1.; wei[X[1]] = -1.; wei[X[2]] = -1.;
      SE.process( F, wei );
      CHECK( SE.VarElim().empty(), "all variables kept by negative weights: no elimination" );
    }
    {
      SELIM SE( &DAG ); setopt( SE ); SE.options.ELIMMLIN = false;
      std::map<FFVar,double,mc::lt_FFVar> wei; wei[X[0]] = 10.; wei[X[1]] = 10.; wei[X[2]] = 1.;
      SE.process( F, wei );
      CHECK( eliminated( SE ) == 2, "ELIMMLIN off: x0 and x1 in a product not eliminated, x2 eliminated" );
      SELIM SE2( &DAG ); setopt( SE2 );
      SE2.process( F, wei );
      CHECK( eliminated( SE2 ) == 0 || eliminated( SE2 ) == 1, "ELIMMLIN on (default): x0 or x1 eliminated, as weighted" );
    }
    {
      std::vector<FFVar> G = { exp( X[0] )*X[1] - 2. - cos( X[1] ) };
      SELIM SE( &DAG ); setopt( SE ); SE.options.ELIMNLIN.clear();
      SE.process( G );
      CHECK( SE.VarElim().empty(), "ELIMNLIN empty: exp(x0) x1 = 2 + cos(x1) not inverted" );
      SELIM SE2( &DAG ); setopt( SE2 );
      SE2.process( G );
      CHECK( eliminated( SE2 ) == 0 && residual( DAG, SE2, X ) < 1e-9, "ELIMNLIN default: x0 eliminated through exp" );
      CHECK( SE.options.ELIMNLIN.empty() && !SE2.options.ELIMNLIN.empty(), "options belong to the object" );
    }
  }

  std::cout << "\n=== MIP SOLVER" << std::endl;
  {
    mc::FFGraph DAG; std::vector<FFVar> X( 2 ); for( auto& x : X ) x.set( &DAG );
    std::vector<FFVar> F = { X[0] + X[1] - 1. };
    bool tested = false;
    for( int s = MIP::GUROBI; s <= MIP::HIGHS; ++s ){
      if( MIP::available( (MIP::SOLVER_TYPE)s ) ) continue;
      SELIM SE( &DAG ); setopt( SE ); SE.options.MIPSLV.SOLVER = (MIP::SOLVER_TYPE)s;
      bool thrown = false;
      try{ SE.process( F ); }
      catch( SELIM::Exceptions& e ){ thrown = true; std::cout << "        " << e.what() << std::endl; }
      CHECK( thrown && SE.VarElim().empty(), MIP::name( (MIP::SOLVER_TYPE)s ) << " not compiled in: exception, no elimination" );
      tested = true; break;
    }
    if( !tested ) std::cout << "  all MIP solvers compiled in: nothing to refuse" << std::endl;
    SELIM SE( &DAG ); setopt( SE );
    SE.process( F ); SE.release_mip();
    CHECK( SE.VarElim().size() == 1, "x0 + x1 = 1 solved with " << MIP::name( solver ) << ", MIP solver released" );
  }

  std::cout << "\n=== DEFAULT BASIS OF THE SPARSE POLYNOMIALS" << std::endl;
  // The elimination works on polynomials in the monomial basis, whatever the default basis of the sparse
  // polynomials (a static option of mc::SPoly), which it neither reads nor writes
  {
    typedef mc::SLiftVar::t_poly t_poly;
    t_poly::options.BASIS = t_poly::Options::CHEB;   // as another part of a program may have left it
    single( "Chebyshev default: 3 x0 x2^2 / x1 - 2 x0 x1 - x0 - 1", 3, []( std::vector<FFVar>& X ){ return ( 3.*X[0]*sqr(X[2]) )/X[1] - 2.*X[0]*X[1] - X[0] - 1.; } );
    single( "Chebyshev default: x0 x1^3 + x2^2 x1 - 3", 3, []( std::vector<FFVar>& X ){ return X[0]*pow(X[1],3) + sqr(X[2])*X[1] - 3.; } );
    single( "Chebyshev default: (1+x0)/x1^2 + (2-x0)/x2 - 3", 3, []( std::vector<FFVar>& X ){ return (1.+X[0])/sqr(X[1]) + (2.-X[0])/X[2] - 3.; } );
    single( "Chebyshev default: x0 (x0/(x1+cos(x1))) - 3", 2, []( std::vector<FFVar>& X ){ return X[0]*(X[0]/(X[1]+cos(X[1]))) - 3.; }, false );
    // a system: x0 = x1^2 from the first constraint, x2 = x0 + 1 from the second
    {
      mc::FFGraph DAG;
      std::vector<FFVar> X( 3 ), F( 2 );
      for( auto& x : X ) x.set( &DAG );
      F[0] = sqr( X[1] ) - X[0]; F[1] = X[2] - X[0] - 1.;
      SELIM SE( &DAG ); setopt( SE ); SE.options.ELIMMLIN = true;
      SE.process( F );
      double const res = SE.VarElim().size() == 2? residual( DAG, SE, X ): 1.;
      CHECK( SE.VarElim().size() == 2 && res < 1e-9, "Chebyshev default: x1^2 - x0 = 0, x2 - x0 - 1 = 0: two variables eliminated, residual " << res );
    }
    CHECK( t_poly::options.BASIS == t_poly::Options::CHEB, "the default basis of the sparse polynomials is left as it was" );
    t_poly::options.BASIS = t_poly::Options::MONOM;
  }

  std::cout << "\n" << nok << " ok, " << nfail << " failed" << std::endl;
  return nfail? 1: 0;
}
