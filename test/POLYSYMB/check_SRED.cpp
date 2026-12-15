// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Checks of mc::SRed, the search for reduction constraints: polynomial constraints implied by
// the equality constraints of a model -- products of an equality constraint by a variable or a
// monomial -- that involve few new monomials, and through which monomials are linearized.
// For each model, the first NC polynomials are equality constraints and the others only supply
// their monomials:
//  - the reduction constraints found vanish at random points that satisfy the equality
//    constraints, which are parametrized by hand for each model
//  - they differ from the equality constraints themselves
//  - the number of linearized monomials is the one returned
//  - the same holds with the polynomials in DAG variables (mc::SPoly<FFVar const*,lt_FFVar>)
//  - a constraint divided by a variable (option NODIV off), no reduction constraint, the search
//    without the linearization step, and a subset of the equality constraints
//  - variables excluded from the dividers (option NODIVVAR): no constraint is divided by a
//    monomial that holds one of them, whatever the selection of the products, so that the
//    reduction constraints also hold at the feasible points where such a variable is zero; an
//    excluded variable is still used as a multiplier
//  - parameters (mc::SRed::set_parameter): variables treated like coefficients. The reduction
//    constraints hold at feasible points for all the values of the parameters and may have
//    parametric coefficients; terms with different parameters do not cancel; parameters are not
//    multipliers nor dividers; the monomials linearized have no parameter in their coefficients;
//    pruning gives the same reduction constraints; a parameter that is in no polynomial changes
//    nothing
//  - options belong to the object; a MIP solver that is not compiled in is reported
//  - the reduction constraints are polynomials in the monomial basis, whatever the default basis
//    of the sparse polynomials (a static option of mc::SPoly)
//  - selection of the products (orders 1 and 2): by default all the products that can take part
//    in a reduction constraint are used (exhaustive search); a selection by matching, by MIP and
//    by the linear relaxation of the MIP give the same reduction constraints, which are in the
//    span of those of the exhaustive search; so does the selection after pruning in these models
//  - an example where the selection after pruning misses a reduction constraint that the
//    exhaustive search, and the selection without pruning, find
//  - limits of a search: with more products than PRODMAX at the order asked, the search is made
//    at the highest order that has no more, or not at all; a search past TIMELIMIT is stopped
//  - orders in turn: a search at order 2 returns the reduction constraints of order 1 first; the
//    elimination of all the products is given up for a selection if it fills in beyond FILLMAX
// And for reduction orders 1 to 3, with index variables:
//  - the reduction constraints are linearly independent of each other and of the equality
//    constraints, involve no monomial outside the monomial set, and their number does not
//    grow with the order in these models
//  - replacing the linearized monomials by free variables leaves the degrees of freedom of the
//    equality constraints unchanged at feasible points (the monomials are implied), including
//    at points where a multiplier makes a reduction constraint lose a term
//  - with the option LINPRIO at DEGREE, as many monomials are linearized, of degrees at least as
//    high in total, and they are implied too; in the model PRIORITY the two priorities differ
//  - a model without nonlinear monomial has no reduction constraint, nor have constraints without a
//    variable, and a search can be repeated
//  - a large elimination (order 2, 8 linear constraints in 20 variables: about 1800 products and
//    1600 new monomials) returns reduction constraints that vanish at feasible points
// Usage: check_SRED [GUROBI|CPLEX|HIGHS]
// The search needs no solver by default. The argument selects the MIP solver for the checks of
// the selection by MIP and by its linear relaxation (default: first MIP solver compiled in),
// which are skipped if it is not compiled in.
// Returns 0 if all checks pass, 1 otherwise.
#include <cstring>
#include <functional>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include "ffunc.hpp"
#include "spoly.hpp"
#include "sred.hpp"

static int nfail = 0, nok = 0;
#define CHECK(cond,msg) do{ if(cond){ ++nok; std::cout << "  ok   " << msg << std::endl; } \
                            else { ++nfail; std::cout << "  FAIL " << msg << std::endl; } }while(0)

typedef mc::SRed<>::t_MIP MIP;
static MIP::SOLVER_TYPE solver = MIP::Options().SOLVER;

// A model: NX variables, polynomials of which the first NC are equality constraints, and a
// parametrization point( u ) of the points that satisfy them, from random numbers u in [1,2]
struct Model
{
  std::string name;
  unsigned NX, NC;
  bool nodiv; // option NODIV: constraints are multiplied by a variable, not divided
  std::function<std::vector<double>( std::vector<double> const& )> point;
  // feasible points of a special kind, if any (see the model)
  std::function<std::vector<double>( std::vector<double> const& )> special = nullptr;
};

// Polynomials of model m in the variables X, for any polynomial type
template <typename POL>
static std::vector<POL> polynomials( unsigned const m, std::vector<POL> const& X )
{
  switch( m ){
    // Component balances FT x1 = F1, FT x2 = F2, with FT x1 + FT x2 = FT: the last one divided by
    // FT gives x1 + x2 = 1
    case 0:{
      auto const &FT = X[0], &F1 = X[1], &F2 = X[2], &x1 = X[3], &x2 = X[4];
      return { x1*FT - F1, x2*FT - F2, x1*FT + x2*FT - FT };
    }
    // The same with x1 + x2 = 1: multiplied by FT, it gives FT x1 + FT x2 = FT
    case 1:{
      auto const &FT = X[0], &F1 = X[1], &F2 = X[2], &x1 = X[3], &x2 = X[4];
      return { x1*FT - F1, x2*FT - F2, x1 + x2 - 1. };
    }
    // X0 + X1 = 1, with X2 = X0^2 - X1^2: products of the linear constraint by X0 and X1
    case 2:
      return { X[0] + X[1] - 1., sqr(X[0]) - sqr(X[1]) - X[2] };
    // Four linear constraints in six variables, and a quadratic function of them
    case 3:
      return { X[0] + 2*X[2] + X[4] + X[5] - 1, 2*X[0] - X[1] + X[3] + 3*X[5] - 2,
               X[1] + 6*X[3] + 2*X[4] - 3*X[5] + 1, 2*X[0] + X[3] + 3*X[4] - 1,
               X[6] - X[0]*X[0] - X[1]*X[1] - 3*(X[3]*X[3]) - X[4]*X[4] - 2*(X[5]*X[5])
               - 2*(X[0]*X[3]) - X[0]*X[4] - 2*(X[0]*X[5]) - X[1]*X[3] + X[1]*X[4]
               - 2*(X[1]*X[5]) + X[2]*X[3] - 4*(X[2]*X[4]) - 3*(X[2]*X[5]) - 6*(X[3]*X[4])
               - 9*(X[3]*X[5]) - X[4]*X[5] };
    // X0 (X1+1) = X2 and X0 + X3 = 1, with the monomials X0 X1^2, X1 X2 and X1 X3 present: the
    // product of the first constraint by X1 holds one of its own monomials, X0 X1. With X0 X1 and
    // X1 X3 replaced by free variables, the first constraint would no longer hold where X1 = 1
    case 5:
      return { X[0]*X[1] + X[0] - X[2], X[0] + X[3] - 1., X[0]*X[1]*X[1] + X[1]*X[2] + X[1]*X[3] };
    // X0 + X1 X3 = 1 and X0 + X4 = 2, with the monomials X0 X2, X1 X2 X3 and X2 X4 present: their
    // products by X2 give two reduction constraints, X0 X2 + X1 X2 X3 = X2 and X0 X2 + X2 X4 = 2 X2.
    // Two monomials can be linearized: X0 X2 is in both, X1 X2 X3 has the highest degree
    case 6:
      return { X[0] + X[1]*X[3] - 1., X[0] + X[4] - 2., X[0]*X[2] + X[1]*X[2]*X[3] + X[2]*X[4] };
    // Alkylation process (tuncphd_29): five equality constraints, five other functions
    default:
      return { 1.22*X[3] - X[0] - X[4], 98e3*X[2]*X[10] - X[5], (X[1]+X[4])*X[11] - X[7],
               (X[3]*X[8] + 1e3*X[2])*X[10] - 1, X[0]*X[11] - 1,
               5.04*X[0] + 0.035*X[1] + 10*X[2] + 3.36*X[4] - 0.063*X[3]*X[6],
               35.82 - 0.222*X[9] - 0.9*X[8], -133 + 3*X[6] - 0.99*X[9],
               1.12*X[0] + 0.13167*X[0]*X[7] - 0.00667*X[0]*X[7]*X[7] - 0.99*X[3],
               57.425 + 1.098*X[7] - 0.038*X[7]*X[7] + 0.325*X[5] - 0.99*X[6] };
  }
}

static std::vector<Model> models()
{
  std::vector<Model> M;
  auto const balance = []( std::vector<double> const& u ){
    double const FT = u[0], x1 = u[1]/3.;
    return std::vector<double>{ FT, x1*FT, (1.-x1)*FT, x1, 1.-x1 }; };
  M.push_back( { "BALANCE (with division)", 5, 3, false, balance } );
  M.push_back( { "BALANCE (with multiplication)", 5, 3, true, balance } );
  M.push_back( { "QUAD1", 3, 1, true, []( std::vector<double> const& u ){
    double const x0 = u[0];
    return std::vector<double>{ x0, 1.-x0, x0*x0 - (1.-x0)*(1.-x0) }; } } );
  M.push_back( { "QUAD2", 7, 4, true, []( std::vector<double> const& u ){
    // the 2nd and 3rd constraints sum to 2 X0 + 7 X3 + 2 X4 = 1, which with the 4th gives
    // X4 = 6 X3: X3 and X5 are free, X0 from the 4th, X1 from the 3rd, X2 from the 1st
    double const x3 = u[0]/10., x4 = 6.*x3, x0 = ( 1. - x3 - 3.*x4 )/2., x5 = u[1];
    double const x1 = -1. - 6.*x3 - 2.*x4 + 3.*x5, x2 = ( 1. - x0 - x4 - x5 )/2.;
    return std::vector<double>{ x0, x1, x2, x3, x4, x5, 0. }; } } );
  M.push_back( { "TUNC29", 12, 5, true, []( std::vector<double> const& u ){
    std::vector<double> x( 12 );
    x[0] = u[0]; x[3] = u[1]; x[1] = u[2]; x[2] = u[3]/10.; x[8] = u[4]; x[6] = u[5]; x[9] = u[6];
    x[4] = 1.22*x[3] - x[0]; x[11] = 1./x[0]; x[7] = ( x[1] + x[4] )*x[11];
    x[10] = 1./( x[3]*x[8] + 1e3*x[2] ); x[5] = 98e3*x[2]*x[10];
    return x; } } );
  M.push_back( { "MONOM", 4, 2, true, []( std::vector<double> const& u ){
    return std::vector<double>{ u[0], u[1], u[0]*(u[1]+1.), 1.-u[0] }; },
    []( std::vector<double> const& u ){ // with X1 = 1
    return std::vector<double>{ u[0], 1., 2.*u[0], 1.-u[0] }; } } );
  M.push_back( { "PRIORITY", 5, 2, true, []( std::vector<double> const& u ){
    return std::vector<double>{ u[0], u[1], u[2], (1.-u[0])/u[1], 2.-u[0] }; } } );
  return M;
}

// Search for reduction constraints in the polynomials of type POL with variables X, and checks
template <typename KEY, typename COMP>
static void test( Model const& M, std::string const& kind, std::vector<mc::SPoly<KEY,COMP>> const& X,
                  std::vector<mc::SPoly<KEY,COMP>> const& F, std::vector<KEY> const& key )
{
  typedef mc::SPoly<KEY,COMP> POL;
  mc::SRed<KEY,COMP> SR;
  SR.options.MIPSLV.SOLVER = (typename mc::SRed<KEY,COMP>::t_MIP::SOLVER_TYPE)(int)solver;
  SR.options.MIPSLV.DISPLEVEL = 0;
  SR.options.NODIV = M.nodiv;
  std::string const tag = M.name + ", " + kind;
  try{
    SR.set_monomials( F.size(), F.data(), &POL::mapmon );
    unsigned const nred = SR.search_reductions( M.NC, F.data(), &POL::mapmon );
    std::ostringstream os; os << SR;
    CHECK( !SR.mip_failed() && !SR.RedCtr().empty() && nred == SR.ElimMon().size() && nred <= SR.RedCtr().size(),
           tag << ": " << SR.RedCtr().size() << " reduction constraint(s), " << nred << " linearized monomial(s)" );
    // at feasible points
    std::mt19937 gen( 7 ); std::uniform_real_distribution<> U( 1., 2. );
    double worst = 0., feas = 0.;
    for( int t=0; t<20; ++t ){
      std::vector<double> u( 8 ); for( auto& ui : u ) ui = U( gen );
      std::vector<double> const x = M.point( u );
      std::map<KEY,double,COMP> at; for( unsigned i=0; i<M.NX; ++i ) at[key[i]] = x[i];
      for( unsigned c=0; c<M.NC; ++c ) feas = std::max( feas, std::fabs( F[c].eval( at ) ) );
      for( auto const& red : SR.RedCtr() ){
        double mag = 0.; for( auto const& [mon,coef] : red.mapmon() ) mag += std::fabs( coef * mon.eval( at, POL::options.BASIS ) );
        worst = std::max( worst, std::fabs( red.eval( at ) ) / std::max( 1., mag ) );
      }
    }
    CHECK( feas < 1e-9 && worst < 1e-9, tag << ": reduction constraints vanish where the equality constraints hold (" << worst << ")" );
    // not the equality constraints themselves: a reduction constraint has a monomial of higher degree
    bool newctr = true;
    for( auto const& red : SR.RedCtr() ){
      bool same = false;
      for( unsigned c=0; c<M.NC && !same; ++c ){
        POL d1 = red - F[c], d2 = red + F[c];
        if( d1.mapmon().empty() || d2.mapmon().empty() ) same = true;
      }
      if( same ) newctr = false;
    }
    CHECK( newctr, tag << ": reduction constraints differ from the equality constraints" );
    if( kind == "index variables" ) std::cout << os.str();
  }
  catch( typename mc::SRed<KEY,COMP>::Exceptions& e ){ ++nfail; std::cout << "  FAIL " << tag << ": exception " << e.what() << std::endl; }
  catch( typename POL::Exceptions& e ){ ++nfail; std::cout << "  FAIL " << tag << ": polynomial exception " << e.what() << std::endl; }
}

// Numerical rank of a matrix, after scaling its rows to unit norm
static unsigned rank( arma::mat A )
{
  if( !A.n_rows || !A.n_cols ) return 0;
  for( unsigned i=0; i<A.n_rows; ++i ){
    double const nrm = arma::norm( A.row(i) );
    if( nrm > 0. ) A.row(i) /= nrm;
  }
  arma::vec const sv = arma::svd( A );
  unsigned rk = 0;
  for( unsigned i=0; i<sv.n_elem; ++i ) if( sv(i) > 1e-8 * std::max( 1., sv(0) ) ) ++rk;
  return rk;
}

// Coefficients of the polynomials P over their monomials
static arma::mat coefficients( std::vector<mc::SPoly<>> const& P )
{
  std::map< mc::SMon<>, unsigned, mc::lt_SMon<> > col;
  for( auto const& pol : P )
    for( auto const& [mon,coef] : pol.mapmon() )
      if( coef != 0. ) col.insert( std::make_pair( mon, col.size() ) );
  arma::mat A( P.size(), col.size(), arma::fill::zeros );
  for( unsigned i=0; i<P.size(); ++i )
    for( auto const& [mon,coef] : P[i].mapmon() )
      if( coef != 0. ) A( i, col[mon] ) = coef;
  return A;
}

// Jacobian of the polynomials P at x with respect to the variables and to the monomials in
// elim, each taken as an independent variable in place of the monomial
static arma::mat jacobian( std::vector<mc::SPoly<>> const& P, std::vector<double> const& x,
                           std::set< mc::SMon<>, mc::lt_SMon<> > const& elim )
{
  std::map< mc::SMon<>, unsigned, mc::lt_SMon<> > col;
  for( auto const& mon : elim ) col.insert( std::make_pair( mon, x.size() + col.size() ) );
  arma::mat J( P.size(), x.size() + elim.size(), arma::fill::zeros );
  for( unsigned i=0; i<P.size(); ++i )
    for( auto const& [mon,coef] : P[i].mapmon() ){
      auto it = col.find( mon );
      if( it != col.end() ){ J( i, it->second ) += coef; continue; }
      for( auto const& [var,ord] : mon.expr ){
        double d = coef * ord * std::pow( x[var], ord-1 );
        for( auto const& [var2,ord2] : mon.expr ) if( var2 != var ) d *= std::pow( x[var2], ord2 );
        J( i, var ) += d;
      }
    }
  return J;
}

// Degrees of freedom added, at the point x, by taking the monomials in elim as free variables
// in the equality constraints (the first NC polynomials of F) and the reduction constraints
static int freedom( std::vector<mc::SPoly<>> const& F, unsigned const NC, std::vector<mc::SPoly<>> const& red,
                    std::set< mc::SMon<>, mc::lt_SMon<> > const& elim, std::vector<double> const& x )
{
  std::vector<mc::SPoly<>> eq( F.begin(), F.begin()+NC ), all( eq );
  all.insert( all.end(), red.begin(), red.end() );
  int const dof0 = x.size() - rank( jacobian( eq, x, {} ) );
  int const dof1 = x.size() + elim.size() - rank( jacobian( all, x, elim ) );
  return dof1 - dof0;
}

// Properties of the reduction constraints and linearized monomials for reduction orders 1 to 3
static void consistency( Model const& M, unsigned const m )
{
  typedef mc::SPoly<> POL;
  std::vector<POL> X( M.NX ); for( unsigned i=0; i<M.NX; ++i ) X[i].var( i );
  std::vector<POL> const F = polynomials( m, X );
  std::vector<POL> const eq( F.begin(), F.begin()+M.NC );
  std::set< mc::SMon<>, mc::lt_SMon<> > setmon;
  for( auto const& pol : F ) for( auto const& [mon,coef] : pol.mapmon() ) setmon.insert( mon );
  unsigned nred1 = 0;
  for( unsigned order=1; order<=3; ++order ){
    mc::SRed<> SR;
    SR.options.MIPSLV.SOLVER = solver; SR.options.MIPSLV.DISPLEVEL = 0;
    SR.options.NODIV = M.nodiv; SR.options.ORDER = order;
    std::ostringstream tag; tag << M.name << ", order " << order;
    try{
      SR.set_monomials( F.size(), F.data(), &POL::mapmon );
      unsigned const nlin = SR.search_reductions( M.NC, F.data(), &POL::mapmon );
      std::vector<POL> const& red = SR.RedCtr();
      if( SR.mip_failed() ){
        std::cout << "        " << tag.str() << ": MIP model not solved, skipped" << std::endl;
        continue;
      }
      if( order == 1 ) nred1 = red.size();
      // linear independence, modulo the equality constraints
      std::vector<POL> all( eq ); all.insert( all.end(), red.begin(), red.end() );
      unsigned const rkeq = rank( coefficients( eq ) ), rkall = rank( coefficients( all ) );
      CHECK( rkall == rkeq + red.size(), tag.str() << ": " << red.size() << " reduction constraint(s), "
             << rkall - rkeq << " linearly independent of each other and of the equality constraints" );
      if( M.nodiv ){
        bool inset = true;
        for( auto const& pol : red ) for( auto const& [mon,coef] : pol.mapmon() )
          if( mon.tord > 1 && !setmon.count( mon ) ) inset = false;
        CHECK( inset && red.size() == nred1, tag.str() << ": no monomial outside the monomial set, as many reduction constraints as with order 1" );
      }
      // the linearized monomials are implied
      std::mt19937 gen( 11 ); std::uniform_real_distribution<> U( 1., 2. );
      int extra = 0, extras = 0;
      for( int t=0; t<5; ++t ){
        std::vector<double> u( 8 ); for( auto& ui : u ) ui = U( gen );
        extra = std::max( extra, freedom( F, M.NC, red, SR.ElimMon(), M.point( u ) ) );
        if( M.special ) extras = std::max( extras, freedom( F, M.NC, red, SR.ElimMon(), M.special( u ) ) );
      }
      CHECK( nlin == SR.ElimMon().size() && !extra && !extras, tag.str() << ": " << nlin << " linearized monomial(s), implied by the constraints"
             << " (degrees of freedom added: " << extra << ( M.special? ", at special points: " + std::to_string( extras ): std::string() ) << ")" );
      // priority to the monomials of highest degree: second search on the same object
      unsigned degcount = 0, degdegree = 0;
      for( auto const& mon : SR.ElimMon() ) degcount += mon.tord;
      SR.options.LINPRIO = mc::SRed<>::Options::DEGREE;
      unsigned const nlin2 = SR.search_reductions( M.NC, F.data(), &POL::mapmon );
      for( auto const& mon : SR.ElimMon() ) degdegree += mon.tord;
      std::mt19937 gen2( 11 );
      extra = extras = 0;
      for( int t=0; t<5; ++t ){
        std::vector<double> u( 8 ); for( auto& ui : u ) ui = U( gen2 );
        extra = std::max( extra, freedom( F, M.NC, SR.RedCtr(), SR.ElimMon(), M.point( u ) ) );
        if( M.special ) extras = std::max( extras, freedom( F, M.NC, SR.RedCtr(), SR.ElimMon(), M.special( u ) ) );
      }
      CHECK( nlin2 == nlin && SR.ElimMon().size() == nlin && degdegree >= degcount && !extra && !extras,
             tag.str() << ", highest degree first: " << nlin2 << " linearized monomial(s) of total degree " << degdegree
             << " (" << degcount << " by default), implied by the constraints" );
    }
    catch( mc::SRed<>::Exceptions& e ){ ++nfail; std::cout << "  FAIL " << tag.str() << ": exception " << e.what() << std::endl; }
  }
}

int main( int argc, char** argv )
{
  for( int a=1; a<argc; ++a ){
    if(      !std::strcmp( argv[a], "GUROBI" ) ) solver = MIP::GUROBI;
    else if( !std::strcmp( argv[a], "CPLEX"  ) ) solver = MIP::CPLEX;
    else if( !std::strcmp( argv[a], "HIGHS"  ) ) solver = MIP::HIGHS;
  }
  bool const havemip = MIP::available( solver );
  std::cout << "MIP solver: " << MIP::name( solver ) << ( havemip? "": " (not compiled in: selection by MIP not checked)" ) << std::endl;
  mc::SPoly<>::options.BASIS = mc::SPoly<>::Options::MONOM;
  mc::SPoly<mc::FFVar const*,mc::lt_FFVar>::options.BASIS = mc::SPoly<mc::FFVar const*,mc::lt_FFVar>::Options::MONOM;

  unsigned m = 0;
  for( auto const& M : models() ){
    std::cout << "\n=== " << M.name << std::endl;
    {
      std::vector<mc::SPoly<>> X( M.NX ); std::vector<unsigned> key( M.NX );
      for( unsigned i=0; i<M.NX; ++i ){ X[i].var( i ); key[i] = i; }
      test( M, "index variables", X, polynomials( m, X ), key );
    }
    {
      mc::FFGraph DAG; std::vector<mc::FFVar> V( M.NX );
      std::vector<mc::SPoly<mc::FFVar const*,mc::lt_FFVar>> X( M.NX ); std::vector<mc::FFVar const*> key( M.NX );
      for( unsigned i=0; i<M.NX; ++i ){ key[i] = &V[i].set( &DAG ); X[i].var( key[i] ); }
      test( M, "DAG variables", X, polynomials( m, X ), key );
    }
    ++m;
  }

  std::cout << "\n=== REDUCTION ORDERS 1 TO 3" << std::endl;
  m = 0;
  for( auto const& M : models() ) consistency( M, m++ );

  std::cout << "\n=== OPTIONS AND MIP SOLVER" << std::endl;
  {
    mc::SRed<> A, B;
    A.options.ORDER = 2; A.options.NODIV = false; A.options.MIPSLV.TIMELIMIT = 5.;
    CHECK( B.options.ORDER == 1 && B.options.NODIV && B.options.MIPSLV.TIMELIMIT == 600., "options belong to the object" );
    std::vector<mc::SPoly<>> X( 5 ), F; for( unsigned i=0; i<5; ++i ) X[i].var( i );
    // the balance model without division has no reduction constraint
    F = polynomials( 0, X );
    {
      mc::SRed<> SR; SR.options.MIPSLV.SOLVER = solver; SR.options.MIPSLV.DISPLEVEL = 0;
      SR.set_monomials( F.size(), F.data(), &mc::SPoly<>::mapmon );
      unsigned const nred = SR.search_reductions( 3, F.data(), &mc::SPoly<>::mapmon );
      CHECK( !SR.mip_failed() && !nred && SR.RedCtr().empty() && SR.ElimMon().empty(), "BALANCE without division: no reduction constraint" );
      // without the linearization step, the number of reduction constraints is returned
      std::vector<mc::SPoly<>> Y( 7 ); for( unsigned i=0; i<7; ++i ) Y[i].var( i );
      F = polynomials( 3, Y );
      mc::SRed<> SR2; SR2.options.MIPSLV.SOLVER = solver; SR2.options.MIPSLV.DISPLEVEL = 0;
      SR2.set_monomials( F.size(), F.data(), &mc::SPoly<>::mapmon );
      unsigned const nctr = SR2.search_reductions( 4, F.data(), &mc::SPoly<>::mapmon, false );
      CHECK( nctr == SR2.RedCtr().size() && nctr > 0 && SR2.ElimMon().empty(), "QUAD2 without linearization: " << nctr << " reduction constraints returned" );
      // a subset of the equality constraints
      mc::SRed<> SR3; SR3.options.MIPSLV.SOLVER = solver; SR3.options.MIPSLV.DISPLEVEL = 0;
      SR3.set_monomials( F.size(), F.data(), &mc::SPoly<>::mapmon );
      SR3.search_reductions( std::set<unsigned>( { 0, 3 } ), F.data(), &mc::SPoly<>::mapmon, false );
      CHECK( !SR3.RedCtr().empty() && SR3.RedCtr().size() < nctr, "QUAD2 with 2 of the 4 constraints: " << SR3.RedCtr().size() << " reduction constraints" );
    }
    F = polynomials( 2, X );
    bool tested = false;
    for( int s = MIP::GUROBI; s <= MIP::HIGHS; ++s ){
      if( MIP::available( (MIP::SOLVER_TYPE)s ) ) continue;
      mc::SRed<> SR; SR.options.MIPSLV.SOLVER = (MIP::SOLVER_TYPE)s; SR.options.MIPSLV.DISPLEVEL = 0;
      SR.options.SELECT = mc::SRed<>::Options::MIP; SR.options.ALLMAX = 0;
      SR.set_monomials( F.size(), F.data(), &mc::SPoly<>::mapmon );
      bool thrown = false; unsigned nred = 0;
      try{ nred = SR.search_reductions( 1, F.data(), &mc::SPoly<>::mapmon ); }
      catch( mc::SRed<>::Exceptions& e ){ thrown = true; std::cout << "        " << e.what() << std::endl; }
      CHECK( ( thrown || SR.mip_failed() ) && !nred, MIP::name( (MIP::SOLVER_TYPE)s ) << " not compiled in: reported with the selection by MIP, no reduction constraint" );
      SR.options.SELECT = mc::SRed<>::Options::MATCH;
      nred = SR.search_reductions( 1, F.data(), &mc::SPoly<>::mapmon );
      CHECK( nred == 1 && !SR.mip_failed(), "the same solver setting is ignored with the selection by matching" );
      tested = true; break;
    }
    if( !tested ) std::cout << "  all MIP solvers compiled in: nothing to refuse" << std::endl;
  }

  std::cout << "\n=== SELECTION OF THE PRODUCTS" << std::endl;
  {
    typedef mc::SPoly<> POL;
    typedef mc::SRed<>::Options OPT;
    {
      mc::SRed<> SR;
      CHECK( SR.options.SELECT == OPT::MATCH && SR.options.PRUNE && SR.options.ALLMAX == 500000 && SR.options.FILLMAX == 3.
             && !SR.options.MIPSLV.CONTRELAX,
             "by default: selection by matching, pruning, all the products up to 500000 and a fill-in of 3" );
    }
    // settings: name, SELECT, PRUNE, ALLMAX, CONTRELAX
    struct Setting{ std::string name; int select; bool prune; unsigned allmax; bool lp, mip; };
    std::vector<Setting> const settings = {
      { "exhaustive search",              OPT::MATCH, true,  2000, false, false },
      { "matching",                       OPT::MATCH, false, 0,    false, false },
      { "MIP",                            OPT::MIP,   false, 0,    false, true  },
      { "linear relaxation of the MIP",   OPT::MIP,   false, 0,    true,  true  },
      { "pruning and matching",           OPT::MATCH, true,  0,    false, false },
      { "pruning and MIP",                OPT::MIP,   true,  0,    false, true  } };
    unsigned im = 0;
    for( auto const& M : models() ){
      std::vector<POL> X( M.NX ); for( unsigned i=0; i<M.NX; ++i ) X[i].var( i );
      std::vector<POL> const F = polynomials( im++, X );
      std::vector<POL> const eq( F.begin(), F.begin()+M.NC );
      unsigned const rkeq = rank( coefficients( eq ) );
      for( unsigned order=1; order<=2; ++order ){
        std::vector<POL> ref; // reduction constraints of the exhaustive search
        std::ostringstream res; bool ok = true;
        for( auto const& S : settings ){
          if( S.mip && !havemip ) continue;
          mc::SRed<> SR;
          SR.options.MIPSLV.SOLVER = solver; SR.options.MIPSLV.DISPLEVEL = 0; SR.options.MIPSLV.CONTRELAX = S.lp;
          SR.options.NODIV = M.nodiv; SR.options.ORDER = order;
          SR.options.SELECT = S.select; SR.options.PRUNE = S.prune; SR.options.ALLMAX = S.allmax;
          SR.set_monomials( F.size(), F.data(), &POL::mapmon );
          SR.search_reductions( M.NC, F.data(), &POL::mapmon, false );
          if( SR.mip_failed() ){ res << ", " << S.name << " not solved"; continue; }
          std::vector<POL> const& red = SR.RedCtr();
          if( ref.empty() && S.allmax ) ref = red;
          // same number, and in the span of the constraints and of those of the exhaustive search
          std::vector<POL> all( eq ); all.insert( all.end(), ref.begin(), ref.end() );
          unsigned const rkref = rank( coefficients( all ) );
          all.insert( all.end(), red.begin(), red.end() );
          bool const same = ( red.size() == ref.size() && rank( coefficients( all ) ) == rkref && rkref == rkeq + ref.size()
                              && SR.exhaustive() == ( S.allmax > 0 ) );
          if( !same ) ok = false;
          res << ( res.str().empty()? "": ", " ) << red.size() << ( same? "": " (!)" );
        }
        CHECK( ok, M.name << ", order " << order << ": same reduction constraints with every selection (" << res.str() << ")" );
      }
    }

    // X0 + X1 + X2 = 1 and X2 + X3 = 1, with the monomials X2^2 and X2 X3 present. The product of
    // the second constraint by X2 is a reduction constraint by itself, X2^2 + X2 X3 = X2. The
    // pruning removes it, X2 being the leading variable of the first constraint: it is the
    // combination X2 f1 + X3 f1 - X0 f2 - X1 f2 + f2 - f1, in which the four new monomials X0 X2,
    // X1 X2, X0 X3, X1 X3 cancel. Four products for four new monomials: a selection, which counts
    // them, takes none, whereas the elimination of all four finds the reduction constraint
    std::vector<POL> X( 4 ); for( unsigned i=0; i<4; ++i ) X[i].var( i );
    std::vector<POL> const F = { X[0] + X[1] + X[2] - 1., X[2] + X[3] - 1., X[2]*X[2] + X[2]*X[3] };
    unsigned nred[3]; bool exh[3];
    for( int t=0; t<3; ++t ){
      mc::SRed<> SR;
      SR.options.PRUNE = ( t != 2 ); SR.options.ALLMAX = ( t? 0: 2000 );
      SR.set_monomials( F.size(), F.data(), &POL::mapmon );
      SR.search_reductions( 2, F.data(), &POL::mapmon, false );
      nred[t] = SR.RedCtr().size(); exh[t] = SR.exhaustive();
      if( !t ) std::cout << SR;
    }
    CHECK( nred[0] == 1 && exh[0] && nred[1] == 0 && !exh[1] && nred[2] == 1 && !exh[2],
           "reduction constraints: " << nred[0] << " by exhaustive search, " << nred[1] << " by matching after pruning, " << nred[2] << " by matching without pruning" );
  }

  std::cout << "\n=== PRIORITY OF THE MONOMIALS TO LINEARIZE" << std::endl;
  {
    typedef mc::SPoly<> POL;
    std::vector<POL> X( 5 ); for( unsigned i=0; i<5; ++i ) X[i].var( i );
    std::vector<POL> const F = polynomials( 6, X );
    mc::SMon<> const m02 = X[0].mapmon().cbegin()->first + X[2].mapmon().cbegin()->first,
                     m24 = X[2].mapmon().cbegin()->first + X[4].mapmon().cbegin()->first,
                     m123 = X[1].mapmon().cbegin()->first + X[2].mapmon().cbegin()->first + X[3].mapmon().cbegin()->first;
    mc::SRed<> SR; SR.options.MIPSLV.SOLVER = solver; SR.options.MIPSLV.DISPLEVEL = 0;
    CHECK( SR.options.LINPRIO == mc::SRed<>::Options::COUNT, "LINPRIO is COUNT by default" );
    SR.set_monomials( F.size(), F.data(), &POL::mapmon );
    SR.search_reductions( 2, F.data(), &POL::mapmon );
    auto elim = SR.ElimMon();
    CHECK( SR.RedCtr().size() == 2 && elim.size() == 2 && elim.count( m02 ) && elim.count( m24 ) && !elim.count( m123 ),
           "PRIORITY, most reduction constraints first: X0 X2 (in both) and X2 X4 linearized, X1 X2 X3 kept" );
    SR.options.LINPRIO = mc::SRed<>::Options::DEGREE;
    SR.search_reductions( 2, F.data(), &POL::mapmon );
    elim = SR.ElimMon();
    CHECK( SR.RedCtr().size() == 2 && elim.size() == 2 && elim.count( m123 ) && elim.count( m02 ) && !elim.count( m24 ),
           "PRIORITY, highest degree first: X1 X2 X3 and X0 X2 linearized, X2 X4 kept" );
    mc::SRed<> SR2; SR2.options = SR.options; SR.options.reset();
    CHECK( SR2.options.LINPRIO == mc::SRed<>::Options::DEGREE && SR.options.LINPRIO == mc::SRed<>::Options::COUNT, "LINPRIO assigned and reset with the options" );
  }

  std::cout << "\n=== LARGE ELIMINATION" << std::endl;
  {
    // 8 linear constraints in 20 variables, the first 8 columns unit upper triangular, and half
    // of the products of two variables present. At order 2, most of the products selected are
    // linearly dependent, and rounding errors must not turn into reduction constraints
    typedef mc::SPoly<> POL;
    unsigned const n = 20, k = 8;
    std::mt19937 gen( 1 );
    std::vector<POL> X( n ); for( unsigned i=0; i<n; ++i ) X[i].var( i );
    int const choice[5] = { 0, 0, 1, -1, 2 };
    std::vector<POL> F;
    for( unsigned i=0; i<k; ++i ){
      POL f = (double)( 1 + gen()%2 );
      for( unsigned j=0; j<n; ++j ){
        int const a = ( j == i? 1: ( j < i? 0: choice[gen()%5] ) );
        if( a ) f += (double)a * X[j];
      }
      F.push_back( f );
    }
    POL q = 0.;
    for( unsigned i=0; i<n; ++i ) for( unsigned j=i; j<n; ++j ) if( gen()%2 ) q += X[i]*X[j];
    F.push_back( q );
    std::vector< std::map<unsigned,double> > pts;
    for( int t=0; t<5; ++t ){
      std::map<unsigned,double> x;
      for( unsigned j=k; j<n; ++j ) x[j] = 1. + ( gen()%1000 )/1000.;
      for( int i=k-1; i>=0; --i ){
        double rhs = 0.;
        for( auto const& [mon,coef] : F[i].mapmon() ){
          if( !mon.tord ) rhs -= coef;
          else if( mon.expr.begin()->first != (unsigned)i ) rhs -= coef * x[mon.expr.begin()->first];
        }
        x[i] = rhs;
      }
      pts.push_back( x );
    }
    // without pruning and with a selection, the elimination is at its largest
    mc::SRed<> SR; SR.options.ORDER = 2; SR.options.PRUNE = false; SR.options.ALLMAX = 0;
    SR.set_monomials( F.size(), F.data(), &POL::mapmon );
    SR.search_reductions( k, F.data(), &POL::mapmon, false );
    {
      double worst = 0.; unsigned bad = 0;
      for( auto const& red : SR.RedCtr() ){
        double w = 0.;
        for( auto const& x : pts ){
          double mag = 0.;
          for( auto const& [mon,coef] : red.mapmon() ) mag += std::fabs( coef * mon.eval( x, POL::options.BASIS ) );
          w = std::max( w, std::fabs( red.eval( x ) ) / std::max( 1., mag ) );
        }
        worst = std::max( worst, w );
        if( w > 1e-9 ) ++bad;
      }
      std::vector<POL> all( F.begin(), F.begin()+k ); all.insert( all.end(), SR.RedCtr().begin(), SR.RedCtr().end() );
      unsigned const rk = rank( coefficients( all ) );
      CHECK( !SR.RedCtr().empty() && !bad && rk == k + SR.RedCtr().size(), "order 2, 8 linear constraints in 20 variables, selection without pruning: " << SR.RedCtr().size()
             << " reduction constraints, linearly independent, " << bad << " not vanishing at feasible points (largest relative value " << worst << ")" );
      // default settings: pruning, then all the products left
      mc::SRed<> SR2; SR2.options.ORDER = 2;
      SR2.set_monomials( F.size(), F.data(), &POL::mapmon );
      SR2.search_reductions( k, F.data(), &POL::mapmon, false );
      std::vector<POL> both( all ); both.insert( both.end(), SR2.RedCtr().begin(), SR2.RedCtr().end() );
      CHECK( SR2.exhaustive() && SR2.RedCtr().size() == SR.RedCtr().size() && rank( coefficients( both ) ) == rk,
             "same model, default settings: exhaustive search, " << SR2.RedCtr().size() << " reduction constraints with the same span" );
      // the elimination of all the products is given up if it fills in too much, for a selection of them
      mc::SRed<> SR3; SR3.options.ORDER = 2; SR3.options.FILLMAX = 0.5;
      SR3.set_monomials( F.size(), F.data(), &POL::mapmon );
      SR3.search_reductions( k, F.data(), &POL::mapmon, false );
      mc::SRed<> SR4; SR4.options.ORDER = 2; SR4.options.ALLMAX = 0;
      SR4.set_monomials( F.size(), F.data(), &POL::mapmon );
      SR4.search_reductions( k, F.data(), &POL::mapmon, false );
      auto const samepol = []( POL const& a, POL const& b ){
        POL d = a; d -= b;
        for( auto const& [mon,coef] : d.mapmon() ) if( std::fabs( coef ) > 1e-12 ) return false;
        return true;
      };
      bool same = ( SR3.RedCtr().size() == SR4.RedCtr().size() );
      for( unsigned i=0; same && i<SR3.RedCtr().size(); ++i ) same = samepol( SR3.RedCtr()[i], SR4.RedCtr()[i] );
      std::vector<POL> more( all ); more.insert( more.end(), SR3.RedCtr().begin(), SR3.RedCtr().end() );
      CHECK( !SR3.exhaustive() && !SR4.exhaustive() && same && !SR3.interrupted() && rank( coefficients( more ) ) == rk,
             "same model, FILLMAX at 0.5: the elimination of all the products is given up for the selection, with its "
             << SR3.RedCtr().size() << " reduction constraints" );
      // orders in turn: the search at order 2 returns the reduction constraints of order 1 first
      mc::SRed<> SR1; SR1.options.ORDER = 1;
      SR1.set_monomials( F.size(), F.data(), &POL::mapmon );
      SR1.search_reductions( k, F.data(), &POL::mapmon, false );
      bool first = ( SR1.RedCtr().size() <= SR2.RedCtr().size() && SR1.RedCtr().size() <= SR4.RedCtr().size() );
      for( unsigned i=0; first && i<SR1.RedCtr().size(); ++i )
        first = ( samepol( SR1.RedCtr()[i], SR2.RedCtr()[i] ) && samepol( SR1.RedCtr()[i], SR4.RedCtr()[i] ) );
      CHECK( first && SR1.order() == 1 && SR2.order() == 2, "same model: the " << SR1.RedCtr().size() << " reduction constraints of order 1 come first "
             "at order 2, with all the products and with the selection" );
    }
  }

  std::cout << "\n=== LIMITS OF A SEARCH" << std::endl;
  {
    // FT x1 = F1, FT x2 = F2 and x1 + x2 = 1: 5 variables and 3 constraints, hence 15 products at
    // order 1 and 60 at order 2
    typedef mc::SPoly<> POL;
    std::vector<POL> X( 5 ); for( unsigned i=0; i<5; ++i ) X[i].var( i );
    std::vector<POL> const F = { X[3]*X[0] - X[1], X[4]*X[0] - X[2], X[3] + X[4] - 1. };
    mc::SRed<> SR;
    SR.set_monomials( F.size(), F.data(), &POL::mapmon );
    SR.search_reductions( F.size(), F.data(), &POL::mapmon, false );
    unsigned const n1 = SR.RedCtr().size();
    CHECK( n1 && SR.order() == 1 && !SR.interrupted() && SR.options.PRODMAX == 5000000 && SR.options.TIMELIMIT == 600.,
           "PRODMAX is 5000000 and TIMELIMIT 600 s by default; search at order 1 made at order 1, not interrupted ("
           << n1 << " reduction constraint(s))" );
    unsigned const prodmax[5] = { 0, 60, 59, 15, 14 }, order[5] = { 2, 2, 1, 1, 0 };
    bool ok = true;
    for( unsigned k=0; k<5; ++k ){
      mc::SRed<> SR2; SR2.options.ORDER = 2; SR2.options.PRODMAX = prodmax[k];
      SR2.set_monomials( F.size(), F.data(), &POL::mapmon );
      SR2.search_reductions( F.size(), F.data(), &POL::mapmon, false );
      ok = ok && SR2.order() == order[k] && !SR2.interrupted() && SR2.RedCtr().size() == ( order[k]? n1: 0 );
    }
    CHECK( ok, "order 2 with PRODMAX at 0 (no limit), 60, 59, 15 and 14: search at order 2, 2, 1, 1, and none -- "
           "with the reduction constraints of that order" );
    SR.options.TIMELIMIT = -1.;
    unsigned const nlin = SR.search_reductions( F.size(), F.data(), &POL::mapmon );
    CHECK( !nlin && SR.interrupted() && !SR.order() && SR.RedCtr().empty() && SR.ElimMon().empty(),
           "time limit passed: search stopped, no order completed, no reduction constraint" );
    SR.options.TIMELIMIT = 600.;
    SR.search_reductions( F.size(), F.data(), &POL::mapmon, false );
    CHECK( !SR.interrupted() && SR.RedCtr().size() == n1, "the same object with the time limit restored: search made" );
  }

  std::cout << "\n=== VARIABLES EXCLUDED FROM THE DIVIDERS" << std::endl;
  {
    // Two streams, FA x1 + FA x2 = FA and FB y1 + FB y2 = FB: division by FA gives x1 + x2 = 1,
    // which does not hold at the feasible points with FA = 0. With FA in NODIVVAR only
    // y1 + y2 = 1 is returned, whatever the selection of the products
    typedef mc::SPoly<> POL;
    typedef mc::SRed<>::Options OPT;
    std::vector<POL> X( 6 ); for( unsigned i=0; i<6; ++i ) X[i].var( i );
    auto const &FA = X[0], &FB = X[1], &x1 = X[2], &x2 = X[3], &y1 = X[4], &y2 = X[5];
    std::vector<POL> const F = { x1*FA + x2*FA - FA, y1*FB + y2*FB - FB };
    // feasible point with FA = 0 and x1 + x2 different from 1
    std::map<unsigned,double> const at0 = { {0,0.}, {1,2.}, {2,0.3}, {3,0.3}, {4,0.4}, {5,0.6} };
    CHECK( std::fabs( F[0].eval( at0 ) ) < 1e-12 && std::fabs( F[1].eval( at0 ) ) < 1e-12, "STREAMS: the point with FA = 0 and x1 + x2 = 0.6 is feasible" );
    {
      mc::SRed<> A, B; A.options.NODIVVAR = { 0, 1 };
      OPT O( A.options ); B.options = O; A.options.reset();
      CHECK( mc::SRed<>().options.NODIVVAR.empty() && O.NODIVVAR.size() == 2 && B.options.NODIVVAR.size() == 2 && A.options.NODIVVAR.empty(),
             "NODIVVAR: empty by default, copied and assigned with the options, emptied by reset" );
    }
    struct Selection{ std::string name; int select; unsigned allmax; bool mip; };
    std::vector<Selection> const selections = { { "exhaustive search", OPT::MATCH, 2000, false }, { "matching", OPT::MATCH, 0, false },
                                                { "MIP", OPT::MIP, 0, true } };
    std::vector<std::set<unsigned>> const excluded = { {}, { 0 }, { 0, 1 }, { 2 } }; // none; FA; FA and FB; x1
    for( auto const& S : selections ){
      if( S.mip && !havemip ) continue;
      std::vector<unsigned> nred; std::vector<double> viol; bool solved = true;
      for( auto const& excl : excluded ){
        mc::SRed<> SR; SR.options.MIPSLV.SOLVER = solver; SR.options.MIPSLV.DISPLEVEL = 0;
        SR.options.NODIV = false; SR.options.NODIVVAR = excl; SR.options.SELECT = S.select; SR.options.ALLMAX = S.allmax;
        SR.set_monomials( F.size(), F.data(), &POL::mapmon );
        SR.search_reductions( F.size(), F.data(), &POL::mapmon, false );
        if( SR.mip_failed() ) solved = false;
        double worst = 0.;
        for( auto const& red : SR.RedCtr() ) worst = std::max( worst, std::fabs( red.eval( at0 ) ) );
        nred.push_back( SR.RedCtr().size() ); viol.push_back( worst );
      }
      CHECK( solved && nred[0] == 2 && viol[0] > 0.1 && nred[1] == 1 && viol[1] < 1e-12 && nred[2] == 0 && nred[3] == 2,
             "STREAMS, " << S.name << ": 2 reduction constraints with divisions, one violated by " << viol[0] << " where FA = 0; with FA in NODIVVAR, "
             << nred[1] << " that holds there (" << viol[1] << "); none with FA and FB" );
    }
    {
      // order 2: no divider that holds FA, and the excluded variables are displayed
      mc::SRed<> SR; SR.options.NODIV = false; SR.options.NODIVVAR = { 0 }; SR.options.ORDER = 2;
      SR.set_monomials( F.size(), F.data(), &POL::mapmon );
      SR.search_reductions( F.size(), F.data(), &POL::mapmon, false );
      double worst = 0.;
      for( auto const& red : SR.RedCtr() ) worst = std::max( worst, std::fabs( red.eval( at0 ) ) );
      std::ostringstream os; os << SR;
      CHECK( !SR.RedCtr().empty() && worst < 1e-12 && os.str().find( "Excluded from Dividers" ) != std::string::npos,
             "STREAMS, order 2 with FA in NODIVVAR: " << SR.RedCtr().size() << " reduction constraint(s), which hold where FA = 0" );
    }
    {
      // an excluded variable is still used as a multiplier: the balance model with x1 + x2 = 1
      std::vector<POL> Y( 5 ); for( unsigned i=0; i<5; ++i ) Y[i].var( i );
      std::vector<POL> const G = polynomials( 1, Y );
      mc::SRed<> SR1, SR2; SR1.options.NODIV = false; SR1.options.NODIVVAR = { 0, 1, 2, 3, 4 };
      SR1.set_monomials( G.size(), G.data(), &POL::mapmon ); SR2.set_monomials( G.size(), G.data(), &POL::mapmon );
      unsigned const n1 = SR1.search_reductions( 3, G.data(), &POL::mapmon, false ), n2 = SR2.search_reductions( 3, G.data(), &POL::mapmon, false );
      CHECK( n1 == n2 && n1 > 0, "BALANCE with every variable in NODIVVAR: same " << n1 << " reduction constraint(s) as without division" );
    }
    {
      // the same with DAG variables
      typedef mc::SPoly<mc::FFVar const*,mc::lt_FFVar> FPOL;
      mc::FFGraph DAG; std::vector<mc::FFVar> V( 6 ); std::vector<FPOL> Z( 6 );
      for( unsigned i=0; i<6; ++i ){ V[i].set( &DAG ); Z[i].var( &V[i] ); }
      std::vector<FPOL> const H = { Z[2]*Z[0] + Z[3]*Z[0] - Z[0], Z[4]*Z[1] + Z[5]*Z[1] - Z[1] };
      mc::SRed<mc::FFVar const*,mc::lt_FFVar> SR; SR.options.NODIV = false;
      SR.set_monomials( H.size(), H.data(), &FPOL::mapmon );
      unsigned const n0 = SR.search_reductions( H.size(), H.data(), &FPOL::mapmon, false );
      SR.options.NODIVVAR = { &V[0] };
      unsigned const n1 = SR.search_reductions( H.size(), H.data(), &FPOL::mapmon, false );
      CHECK( n0 == 2 && n1 == 1, "STREAMS in DAG variables: " << n0 << " reduction constraints with divisions, " << n1 << " with FA in NODIVVAR" );
    }
  }

  std::cout << "\n=== PARAMETERS" << std::endl;
  {
    typedef mc::SPoly<> POL;
    std::vector<POL> X( 6 ); for( unsigned i=0; i<6; ++i ) X[i].var( i );
    auto const eval_all = []( std::vector<POL> const& pols, std::vector<double> const& x ){
      std::map<unsigned,double> at; for( unsigned i=0; i<x.size(); ++i ) at[i] = x[i];
      double worst = 0.;
      for( auto const& pol : pols ){
        double mag = 0.; for( auto const& [mon,coef] : pol.mapmon() ) mag += std::fabs( coef * mon.eval( at, POL::options.BASIS ) );
        worst = std::max( worst, std::fabs( pol.eval( at ) ) / std::max( 1., mag ) );
      }
      return worst; };
    std::mt19937 gen( 11 ); std::uniform_real_distribution<> U( 1., 2. );
    {
      // A stream FT x1 = F1, FT x2 = F2 with x1 + a x2 = 1: with a as a variable, the product by FT
      // holds the new monomial FT a x2 and there is no reduction constraint; with a as a parameter,
      // FT x1 + a FT x2 = FT is one, for all the values of a
      auto const &FT = X[0], &F1 = X[1], &F2 = X[2], &x1 = X[3], &x2 = X[4], &a = X[5];
      std::vector<POL> const F = { x1*FT - F1, x2*FT - F2, x1 + a*x2 - 1. };
      mc::SRed<> SR0, SR;
      SR0.set_monomials( F.size(), F.data(), &POL::mapmon );
      unsigned const n0 = SR0.search_reductions( F.size(), F.data(), &POL::mapmon );
      SR.set_parameter( { 5 } );
      SR.set_monomials( F.size(), F.data(), &POL::mapmon );
      unsigned const nlin = SR.search_reductions( F.size(), F.data(), &POL::mapmon );
      double feas = 0., worst = 0.;
      for( double const av : { 0.5, 2., -1., 0. } )
        for( int t=0; t<10; ++t ){
          double const ft = U( gen ), x2v = U( gen )/3., x1v = 1. - av*x2v;
          std::vector<double> const x = { ft, x1v*ft, x2v*ft, x1v, x2v, av };
          feas = std::max( feas, eval_all( F, x ) ); worst = std::max( worst, eval_all( SR.RedCtr(), x ) );
        }
      bool parcoef = false;
      for( auto const& red : SR.RedCtr() ) for( auto const& [mon,coef] : red.mapmon() ) if( mon.expr.count( 5 ) ) parcoef = true;
      std::ostringstream os; os << SR;
      CHECK( !n0 && SR0.RedCtr().empty() && SR.RedCtr().size() == 1 && feas < 1e-12 && worst < 1e-12 && parcoef
             && SR.SetPar().size() == 1 && os.str().find( "1 Parameter" ) != std::string::npos,
             "STREAM with the coefficient a: no reduction constraint with a as a variable; with a as a parameter, 1 with a parametric coefficient, which vanishes at feasible points for 4 values of a (" << worst << ")" );
      POL const x1FT = x1*FT;
      CHECK( nlin == 1 && SR.ElimMon().size() == 1 && *SR.ElimMon().begin() == x1FT.mapmon().begin()->first && SR.UsedCtr() == std::set<unsigned>( { 2 } ),
             "STREAM: the monomial linearized is FT x1; FT x2, whose coefficient holds the parameter, is not" );
      SR.set_parameter(); SR.set_monomials( F.size(), F.data(), &POL::mapmon );
      CHECK( SR.SetPar().empty() && !SR.search_reductions( F.size(), F.data(), &POL::mapmon ) && SR.RedCtr().empty(),
             "STREAM: set_parameter without argument removes the parameters" );
      // division: a parameter is not a divider, and stays in the coefficients of the quotient
      std::vector<POL> const G = { a*x1*FT + x2*FT - FT };
      mc::SRed<> SRD; SRD.options.NODIV = false; SRD.set_parameter( { 5 } );
      SRD.set_monomials( G.size(), G.data(), &POL::mapmon );
      unsigned const nd = SRD.search_reductions( G.size(), G.data(), &POL::mapmon, false );
      std::vector<double> const xd = { 1.7, 0., 0., 0.4, 0.2, 2. }; // a x1 + x2 = 1
      CHECK( nd == 1 && eval_all( G, xd ) < 1e-12 && eval_all( SRD.RedCtr(), xd ) < 1e-12 && SRD.RedCtr()[0].mapmon().rbegin()->first.tord == 2,
             "division by FT with a parametric coefficient: reduction constraint a x1 + x2 = 1" );
    }
    {
      // terms cancel only if they hold the same parameters
      auto const &x = X[0], &y = X[1], &z = X[2], &w = X[3], &p = X[4];
      unsigned nB[2];
      for( int k=0; k<2; ++k ){
        std::vector<POL> const Q = { p*x + y - 1., ( k? p*y: y ) + w - 2., x*z + w*z };
        mc::SRed<> SR; SR.set_parameter( { 4 } );
        SR.set_monomials( Q.size(), Q.data(), &POL::mapmon );
        nB[k] = SR.search_reductions( 2, Q.data(), &POL::mapmon, false );
      }
      CHECK( nB[0] == 1 && nB[1] == 0, "the new monomial y z cancels between two products; y z and p y z do not cancel" );
    }
    {
      // pruning: a constraint with parameters is not pruned and does not prune the others
      auto const &p = X[4];
      POL all; for( unsigned i=0; i<4; ++i ) for( unsigned j=i; j<4; ++j ) all += X[i]*X[j];
      std::vector<POL> const Q = { X[0] + p*X[1] + X[2] - 1., X[1] + X[3] - 2., all };
      struct Setting{ bool prune; unsigned allmax; };
      std::set<unsigned> counts; bool vanish = true;
      for( unsigned order=1; order<=2; ++order )
        for( auto const& S : std::vector<Setting>( { { true, 2000 }, { false, 2000 }, { true, 0 }, { false, 0 } } ) ){
          mc::SRed<> SR; SR.options.ORDER = order; SR.options.PRUNE = S.prune; SR.options.ALLMAX = S.allmax;
          SR.set_parameter( { 4 } );
          SR.set_monomials( Q.size(), Q.data(), &POL::mapmon );
          counts.insert( SR.search_reductions( 2, Q.data(), &POL::mapmon, false ) );
          for( double const pv : { 0.5, -2., 3. } )
            for( int t=0; t<5; ++t ){
              double const u0 = U( gen ), u1 = U( gen );
              if( eval_all( SR.RedCtr(), { 1. - pv*u0 - u1, u0, u1, 2. - u0, pv, 0. } ) > 1e-9 ) vanish = false;
            }
        }
      CHECK( counts.size() == 1 && *counts.begin() > 0 && vanish,
             "two linear constraints, one with a parametric coefficient, orders 1 and 2: " << *counts.begin() << " reduction constraints with and without pruning, exhaustive search or selection, which vanish at feasible points for 3 values of the parameter" );
    }
    {
      // a parameter that is in no polynomial changes nothing
      std::vector<POL> Y( 7 ); for( unsigned i=0; i<7; ++i ) Y[i].var( i );
      std::vector<POL> const F = polynomials( 3, Y );
      mc::SRed<> SR, SRP; SRP.set_parameter( { 7 } );
      SR.set_monomials( F.size(), F.data(), &POL::mapmon ); SRP.set_monomials( F.size(), F.data(), &POL::mapmon );
      unsigned const n = SR.search_reductions( 4, F.data(), &POL::mapmon ), np = SRP.search_reductions( 4, F.data(), &POL::mapmon );
      bool same = n == np && SR.RedCtr().size() == SRP.RedCtr().size() && SR.ElimMon() == SRP.ElimMon();
      for( unsigned k=0; same && k<SR.RedCtr().size(); ++k ) same = ( SR.RedCtr()[k].mapmon() == SRP.RedCtr()[k].mapmon() );
      CHECK( same && n > 0, "QUAD2 with a parameter that is in no polynomial: same " << SR.RedCtr().size() << " reduction constraints and " << n << " linearized monomials" );
    }
  }

  std::cout << "\n=== SPECIAL CASES" << std::endl;
  {
    typedef mc::SPoly<> POL;
    std::vector<POL> X( 4 ); for( unsigned i=0; i<4; ++i ) X[i].var( i );
    // linear constraints, no nonlinear monomial anywhere: every product creates new monomials
    std::vector<POL> F = { X[0] + X[1] - 1., X[1] - X[2] + 2. };
    mc::SRed<> SR; SR.options.MIPSLV.SOLVER = solver; SR.options.MIPSLV.DISPLEVEL = 0;
    SR.set_monomials( F.size(), F.data(), &POL::mapmon );
    unsigned nred = SR.search_reductions( 2, F.data(), &POL::mapmon );
    CHECK( !nred && SR.RedCtr().empty(), "linear model without nonlinear monomial: no reduction constraint (" << SR.RedCtr().size() << ")" );
    // constraints without a variable, as the substitution of fixed variables leaves them: no multiplier
    F = { X[0] - X[0], X[1] - X[1] + 1. };
    mc::SRed<> SR0; SR0.options.MIPSLV.SOLVER = solver; SR0.options.MIPSLV.DISPLEVEL = 0;
    SR0.set_monomials( F.size(), F.data(), &POL::mapmon );
    nred = SR0.search_reductions( 2, F.data(), &POL::mapmon );
    CHECK( !nred && SR0.RedCtr().empty() && !SR0.interrupted(),
           "constraints without a variable: no reduction constraint, nothing to multiply them by" );
    // a monomial of a constraint that is not in the monomial set: its products are new monomials
    F = { X[0]*X[1] - X[2], X[0] + X[3] - 1., X[0]*X[3] + X[1]*X[3] };
    mc::SRed<> SR2; SR2.options.MIPSLV.SOLVER = solver; SR2.options.MIPSLV.DISPLEVEL = 0;
    SR2.set_monomials( std::set<unsigned>( { 1, 2 } ), F.data(), &POL::mapmon );
    SR2.search_reductions( std::set<unsigned>( { 0, 1 } ), F.data(), &POL::mapmon );
    bool inset = true;
    for( auto const& pol : SR2.RedCtr() ) for( auto const& [mon,coef] : pol.mapmon() )
      if( mon.tord > 1 && !F[2].mapmon().count( mon ) ) inset = false;
    CHECK( inset, "constraint monomial outside the monomial set: no reduction constraint with a monomial outside the set" );
    // the search can be repeated on the same object, with the same result
    std::vector<POL> Y( 7 ); for( unsigned i=0; i<7; ++i ) Y[i].var( i );
    F = polynomials( 3, Y );
    mc::SRed<> SR3; SR3.options.MIPSLV.SOLVER = solver; SR3.options.MIPSLV.DISPLEVEL = 0;
    SR3.set_monomials( F.size(), F.data(), &POL::mapmon );
    unsigned const n1 = SR3.search_reductions( 4, F.data(), &POL::mapmon ), c1 = SR3.RedCtr().size();
    std::cout << "        second search on the same object ..." << std::endl;
    unsigned const n2 = SR3.search_reductions( 4, F.data(), &POL::mapmon ), c2 = SR3.RedCtr().size();
    CHECK( n1 == n2 && c1 == c2 && c1 > 0, "search repeated on the same object: same result (" << c2 << " reduction constraints, " << n2 << " linearized monomials)" );
  }

  std::cout << "\n=== DEFAULT BASIS OF THE SPARSE POLYNOMIALS" << std::endl;
  // The reduction constraints are polynomials in the monomial basis -- products of monomials are taken --, whatever
  // the default basis of the sparse polynomials (a static option of mc::SPoly)
  {
    typedef mc::SPoly<> POL;
    std::vector<POL> X( 3 ); for( unsigned i=0; i<3; ++i ) X[i].var( i );
    std::vector<POL> const F( { X[0] + X[1] - 1., sqr( X[0] ) - sqr( X[1] ) - X[2] } );   // built in the monomial basis
    auto const search = [&]( std::vector<POL>& red ){
      mc::SRed<> SR; SR.options.ORDER = 1; SR.options.MIPSLV.SOLVER = solver;
      SR.set_monomials( F.size(), F.data(), &POL::mapmon );
      unsigned const nlin = SR.search_reductions( 1, F.data(), &POL::mapmon, true );
      red = SR.RedCtr();
      return nlin; };
    std::vector<POL> red0, red1;
    unsigned const n0 = search( red0 );
    POL::options.BASIS = POL::Options::CHEB;   // as another part of a program may have left it
    unsigned const n1 = search( red1 );
    bool same = ( n0 == n1 && red0.size() == red1.size() && !red0.empty() ), monom = true;
    for( unsigned k=0; same && k<red0.size(); ++k ) same = ( red0[k] == red1[k] );
    for( auto const& r : red0 ) monom = monom && r.basis() == POL::Options::MONOM;
    for( auto const& r : red1 ) monom = monom && r.basis() == POL::Options::MONOM;
    CHECK( same, "x0 + x1 = 1 with x0^2 and x1^2: the same reduction constraints with the Chebyshev basis as the default (" << red1.size() << ")" );
    CHECK( monom, "the reduction constraints are in the monomial basis" );
    CHECK( POL::options.BASIS == POL::Options::CHEB, "the default basis of the sparse polynomials is left as it was" );
    POL::options.BASIS = POL::Options::MONOM;
  }

  std::cout << "\n" << nok << " ok, " << nfail << " failed" << std::endl;
  return nfail? 1: 0;
}
