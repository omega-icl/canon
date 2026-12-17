// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Checks of mc::MINLPREF and mc::MINLPBND: validity of the reformulations, relaxations and bound
// reductions against known global optima x* (from local solves), for each relaxation method and
// reformulation, and for copies:
//  - x* (with lifted variables) feasible in the reformulated model, with the same objective
//  - relaxation bound <= f*; relaxation with the variables fixed at x* feasible, with value <= f*
//  - box after optimization-based bound tightening contains x*
//  - outcome of the elimination of variables: search only, eliminations refused, nothing eliminated
// The checks are run with the safe bounds of mc::MINLPBND (options.MIPSLV.SAFEBND = SAFELP, its
// default) unless another value is given: without
// them (NOSAFE) an LP solver may return a wrong optimum within its tolerances on a badly scaled
// model, e.g. TUNC29, and the box after bound tightening may then exclude x*.
// Usage: check_MINLPBND [GUROBI|CPLEX|HIGHS] [SAFELP|SAFEALL|NOSAFE] [configuration]
// (default: first solver compiled in, SAFELP, all configurations)
// Returns 0 if all checks pass, 1 otherwise, 77 if the MIP solver is not compiled in.
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <tuple>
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

#include "minlpbnd.hpp"

static int nfail = 0, nok = 0;
#define CHECK(cond,msg) do{ if(cond){ ++nok; std::cout << "  ok   " << msg << std::endl; } \
  else { ++nfail; std::cout << "  FAIL " << msg << std::endl; } }while(0)

struct TB : public mc::MINLPBND<I>
{
  // Numbers of auxiliary variables and of cuts in the polyhedral image of the last relaxation
  std::pair<size_t,size_t> relax_size() const
  { return { _POLenv.Aux().size(), _POLenv.Cuts().size() }; }

  // Evaluate reformulated model at original point x (size _nX0): lifted variables computed from
  // their expressions in increasing index order; returns max violation of function bounds and objective
  std::pair<double,double> check_point( std::vector<double> const& x, bool verbose=false )
  {
    std::vector<double> X( _nX, 0. );
    for( unsigned i=0; i<_nX0; ++i ) X[i] = x[i];
    for( auto const& [i,Fi] : _Xlift ){
      double v = 0.;
      try{ _dag->eval( 1, &Fi, &v, i, _Xvar.data(), X.data() ); }
      catch(...){ std::cout << "  lifted variable " << i << " not evaluable from X[0.." << i << ")\n"; return {1e30,0.}; }
      X[i] = v;
    }
    std::vector<double> F( _nF, 0. );
    _dag->eval( _nF, _Fvar.data(), F.data(), _nX, _Xvar.data(), X.data() );
    double viol = 0.;
    for( unsigned j=1; j<_nF; ++j ){
      double vj = std::max( 0., std::max( this->_Flow[j]-F[j], F[j]-this->_Fupp[j] ) ) / std::max( 1., std::fabs(F[j]) );
      if( verbose && vj > 1e-6 ) std::cout << "  F[" << j << "] = " << F[j] << " not in [" << this->_Flow[j] << "," << this->_Fupp[j] << "]\n";
      viol = std::max( viol, vj );
    }
    for( unsigned i=0; i<_nX; ++i ){
      if( _Xelim.count(i) ) continue;
      double vi = std::max( 0., std::max( this->_Xlow[i]-X[i], X[i]-this->_Xupp[i] ) ) / std::max( 1., std::fabs(X[i]) );
      if( verbose && vi > 1e-6 ) std::cout << "  X[" << i << "] = " << X[i] << " not in [" << this->_Xlow[i] << "," << this->_Xupp[i] << "]\n";
      viol = std::max( viol, vi );
    }
    return { viol, F[0] };
  }
  // Whether x is in current bounds (original variables) and lifted variables at x in their bounds
  bool in_box( std::vector<double> const& x, double tol=1e-6, bool verbose=true )
  {
    std::vector<double> X( _nX, 0. );
    for( unsigned i=0; i<_nX0; ++i ) X[i] = x[i];
    for( auto const& [i,Fi] : _Xlift ){
      try{ _dag->eval( 1, &Fi, &X[i], i, _Xvar.data(), X.data() ); } catch(...){}
    }
    bool ok = true;
    for( unsigned i=0; i<_nX; ++i ){
      if( _Xelim.count(i) || ( i >= _nX0 && !_Xlift.count(i) ) ) continue;
      double t = tol*std::max(1.,std::fabs(X[i]));
      if( X[i] < mc::Op<I>::l(_Xbnd[i])-t || X[i] > mc::Op<I>::u(_Xbnd[i])+t ){
        if( verbose ) std::cout << "  X[" << i << "] = " << X[i] << " outside " << _Xbnd[i] << std::endl;
        ok = false;
      }
    }
    return ok;
  }
  bool lifted_bounded()
  {
    for( auto const& [i,Fi] : _Xlift )
      if( mc::Op<I>::diam(_Xbnd[i]) > 1e20 ){ std::cout << "  lifted X[" << i << "] unbounded: " << _Xbnd[i] << std::endl; return false; }
    return true;
  }
  std::vector<double> full_point( std::vector<double> const& x )
  {
    std::vector<double> X( _nX, 0. );
    for( unsigned i=0; i<_nX0; ++i ) X[i] = x[i];
    for( auto const& [i,Fi] : _Xlift ) _dag->eval( 1, &Fi, &X[i], i, _Xvar.data(), X.data() );
    return X;
  }
  unsigned nX() const { return _nX; }
  unsigned nF() const { return _nF; }
  // Whether no two lifted variables stand for the same expression
  bool lifted_distinct()
  {
    std::map<std::pair<int,long>,unsigned> seen;
    for( auto const& [i,Fi] : _Xlift ){
      auto const [it,ins] = seen.insert( { { (int)Fi.id().first, (long)Fi.id().second }, i } );
      if( ins ) continue;
      std::cout << "  lifted X[" << i << "] and X[" << it->second << "] stand for the same expression" << std::endl;
      return false;
    }
    return true;
  }
};

struct Problem
{
  std::string name;
  std::function<void(TB&,mc::FFGraph&)> build;
  double fstar;
  std::vector<double> xstar;
  bool check_at = true; // check the relaxation at x* and its refinement (false for badly scaled models)
};

static double relax( TB& B, std::string const& tag, double fstar, double tol=1e-5 )
{
  int stat = B.relax_model();
  double lb = ( stat==0 || stat==1 )? B.relax_solver()->get_objective_bound(): -1e30;
  std::cout << "  " << tag << ": status " << stat << ", bound " << std::setprecision(8) << lb << std::endl;
  CHECK( (stat==0||stat==1) && lb <= fstar + tol*std::max(1.,std::fabs(fstar)), tag+" relaxation bound <= f*" );
  return lb;
}

static void relax_at( TB& B, std::string const& tag, Problem const& P )
{
  if( !P.check_at || tag == "NCO" ) return;
  auto X = B.full_point( P.xstar );
  int stat = B.relax_eval( X.data() );
  double lb = ( stat==0 || stat==1 )? B.relax_solver()->get_objective_bound(): -1e30;
  std::cout << "  " << tag << ": relaxation at x*: status " << stat << ", value " << std::setprecision(8) << lb << std::endl;
  CHECK( (stat==0||stat==1) && lb <= P.fstar + 1e-5*std::max(1.,std::fabs(P.fstar)), tag+" relaxation feasible at x* with value <= f*" );
}

static void relax_refine( TB& B, std::string const& tag, Problem const& P )
{
  int stat = B.relax_model( nullptr, nullptr, nullptr, nullptr, 2 );
  double lb = ( stat==0 || stat==1 )? B.relax_solver()->get_objective_bound(): -1e30;
  std::cout << "  " << tag << ": relaxation with 2 refinements: status " << stat << ", bound " << std::setprecision(8) << lb << std::endl;
  CHECK( (stat==0||stat==1) && lb <= P.fstar + 1e-5*std::max(1.,std::fabs(P.fstar)), tag+" refined relaxation bound <= f*" );
}

static void reduce( TB& B, std::string const& tag, Problem const& P )
{
  unsigned nred = 0;
  int stat = B.reduce_bounds( nred );
  std::cout << "  " << tag << ": OBBT status " << stat << ", rounds " << nred << std::endl;
  CHECK( stat==0||stat==1, tag+" OBBT status" );
  CHECK( B.in_box( P.xstar ), tag+" OBBT box contains x*" );
}

static void reform_check( TB& B, std::string const& tag, Problem const& P )
{
  auto [viol,f] = B.check_point( P.xstar, true );
  std::cout << "  " << tag << ": nX=" << B.nX() << " nF=" << B.nF() << " viol " << viol << " f " << f << std::endl;
  CHECK( viol < 1e-6 && std::fabs(f-P.fstar) < 1e-6*std::max(1.,std::fabs(P.fstar)), tag+" x* feasible in reformulation" );
}

static mc::MIPSLV<I>::SOLVER_TYPE solver = mc::MIPSLV<I>::Options().SOLVER;
static mc::MIPSLV<I>::SAFE_TYPE safe = mc::MINLPBND<I>::Options().MIPSLV.SAFEBND;

static void setopt( TB& B )
{
  B.options.DISPLEVEL = 0;
  B.options.MIPSLV.DISPLEVEL = 0;
  B.options.MIPSLV.SOLVER = solver;
  B.options.MIPSLV.SAFEBND = safe;
}

int main( int argc, char** argv )
{
  std::string only;
  for( int a=1; a<argc; ++a ){
    if(      !std::strcmp( argv[a], "GUROBI" ) ) solver = mc::MIPSLV<I>::GUROBI;
    else if( !std::strcmp( argv[a], "CPLEX"  ) ) solver = mc::MIPSLV<I>::CPLEX;
    else if( !std::strcmp( argv[a], "HIGHS"  ) ) solver = mc::MIPSLV<I>::HIGHS;
    else if( !std::strcmp( argv[a], "NOSAFE"  ) ) safe = mc::MIPSLV<I>::NOSAFE;
    else if( !std::strcmp( argv[a], "SAFELP"  ) ) safe = mc::MIPSLV<I>::SAFELP;
    else if( !std::strcmp( argv[a], "SAFEALL" ) ) safe = mc::MIPSLV<I>::SAFEALL;
    else only = argv[a];
  }
  if( !mc::MIPSLV<I>::available( solver ) ){
    std::cout << "MIP solver " << mc::MIPSLV<I>::name( solver ) << " not compiled in" << std::endl;
    return 77;
  }
  std::cout << "MIP solver: " << mc::MIPSLV<I>::name( solver )
            << ( safe == mc::MIPSLV<I>::SAFELP? ", safe bounds (SAFELP)": safe == mc::MIPSLV<I>::SAFEALL? ", safe bounds (SAFEALL)": ", no safe bounds" ) << std::endl;

  CHECK( mc::MINLPBND<I>::Options().MIPSLV.SAFEBND == mc::MIPSLV<I>::SAFELP
      && mc::MIPSLV<I>::Options().SAFEBND == mc::MIPSLV<I>::NOSAFE,
         "safe bounds by default in MINLPBND (SAFELP), not in MIPSLV (NOSAFE)" );

  std::vector<Problem> probs;

  probs.push_back( { "HS071", [](TB& B, mc::FFGraph& DAG){
    std::vector<mc::FFVar> P(4); for( auto& p: P ) p.set( &DAG );
    B.set_dag( &DAG ); B.set_var( 4, P.data(), 1, 5, 0 );
    B.set_obj( mc::BASE_OPT::MIN, (P[0]*P[3])*(P[0]+P[1]+P[2])+P[2] );
    B.add_ctr( mc::BASE_OPT::GE, (P[0]*P[3])*P[1]*P[2]-25 );
    B.add_ctr( mc::BASE_OPT::EQ, sqr(P[0])+sqr(P[1])+sqr(P[2])+sqr(P[3])-40 );
  }, 17.014017289, { 1.0, 4.7429996, 3.8211499, 1.3794083 } } );

  probs.push_back( { "EX6_1_4", [](TB& B, mc::FFGraph& DAG){
    std::vector<mc::FFVar> X(7); for( auto& x: X ) x.set( &DAG );
    B.set_dag( &DAG );
    B.add_var( X[0], -mc::BASE_OPT::INF, mc::BASE_OPT::INF );
    for( unsigned i=1; i<4; i++ ) B.add_var( X[i], 1e-6, 1 );
    for( unsigned i=4; i<7; i++ ) B.add_var( X[i], 0, mc::BASE_OPT::INF );
    auto &x2=X[1], &x3=X[2], &x4=X[3], &x5=X[4], &x6=X[5], &x7=X[6];
    B.set_obj( mc::BASE_OPT::MIN, X[0] );
    B.add_ctr( mc::BASE_OPT::EQ, -((0.28809+log(x2))*x2+(-0.29158+log(x3))*x3+(0.59336+log(x4))*x4
      +x2*(1.44805026165593*x6+0.989428667054834*x7)+x3*(1.12676386427658*x5+1.00363012835441*x7)
      +x4*(0.0347225450624344*x5+0.82681418300153*x6)) + X[0] );
    B.add_ctr( mc::BASE_OPT::EQ, x5*(x2+0.145002897355373*x3+0.989528214945409*x4)-x2 );
    B.add_ctr( mc::BASE_OPT::EQ, x6*(0.293701311601799*x2+x3+0.646291923054068*x4)-x3 );
    B.add_ctr( mc::BASE_OPT::EQ, x7*(0.619143628558899*x2+0.239837817616513*x3+x4)-x4 );
    B.add_ctr( mc::BASE_OPT::EQ, x2+x3+x4-1 );
  }, -0.29454128777830074, { -0.29454128777830074, 6.693252965161414e-05, 0.9968653261175472, 0.0030677413528012593,
     0.00045331606680097523, 0.9979954154600669, 0.01266640100260789 } } );

  probs.push_back( { "QLIN", [](TB& B, mc::FFGraph& DAG){
    mc::FFVar x( &DAG ), y( &DAG );
    B.set_dag( &DAG ); B.add_var( x, -1, 2 ); B.add_var( y, -1, 2 );
    B.set_obj( mc::BASE_OPT::MIN, pow(x,4) - y );
    B.add_ctr( mc::BASE_OPT::LE, pow(x,4)*y - 1 );
  }, -2., { 0., 2. } } );

  probs.push_back( { "QLIN2", [](TB& B, mc::FFGraph& DAG){
    mc::FFVar x( &DAG ), y( &DAG );
    B.set_dag( &DAG ); B.add_var( x, -1, 2 ); B.add_var( y, -1, 2 );
    B.set_obj( mc::BASE_OPT::MIN, pow(x,2) - y );
    B.add_ctr( mc::BASE_OPT::LE, pow(x,4)*y - 1 );
  }, -2., { 0., 2. } } );

  probs.push_back( { "GSUNIQ", [](TB& B, mc::FFGraph& DAG){
    mc::FFVar x( &DAG ), y( &DAG ), z( &DAG );
    B.set_dag( &DAG ); B.add_var( x, 0, 1 ); B.add_var( y, -1, 1 ); B.add_var( z, 0, 3 );
    B.set_obj( mc::BASE_OPT::MIN, y + z );
    B.add_ctr( mc::BASE_OPT::EQ, sqr(y) - x );
    B.add_ctr( mc::BASE_OPT::EQ, z - x - 1 );
  }, 0.75, { 0.25, -0.5, 1.25 } } );

  probs.push_back( { "TUNC29", [](TB& B, mc::FFGraph& DAG){
    std::vector<mc::FFVar> X(12); for( auto& x: X ) x.set( &DAG );
    double lb[12] = {1e-5,1e-5,1e-5,1e-5,1e-5,85,90,3,1.2,145,7.14285e-6,5e-4};
    double ub[12] = {2000,16000,120,5000,2000,93,95,12,4,162,9.99880014398,1e5};
    B.set_dag( &DAG ); B.set_var( 12, X.data(), lb, ub );
    auto &x1=X[0],&x2=X[1],&x3=X[2],&x4=X[3],&x5=X[4],&x6=X[5],&x7=X[6],&x8=X[7],&x9=X[8],&x10=X[9],&x11=X[10],&x12=X[11];
    B.set_obj( mc::BASE_OPT::MIN, 5.04*x1+0.035*x2+10*x3+3.36*x5-0.063*x4*x7 );
    B.add_ctr( mc::BASE_OPT::GE, 35.82-0.222*x10-0.9*x9 );
    B.add_ctr( mc::BASE_OPT::GE, -133+3*x7-0.99*x10 );
    B.add_ctr( mc::BASE_OPT::GE, -(35.82-0.222*x10-0.9*x9)+0.211111*x9 );
    B.add_ctr( mc::BASE_OPT::GE, -(-133+3*x7-0.99*x10)+0.020101*x10 );
    B.add_ctr( mc::BASE_OPT::GE, 1.12*x1+0.13167*x1*x8-0.00667*x1*x8*x8-0.99*x4 );
    B.add_ctr( mc::BASE_OPT::GE, 57.425+1.098*x8-0.038*x8*x8+0.325*x6-0.99*x7 );
    B.add_ctr( mc::BASE_OPT::GE, -(1.12*x1+0.13167*x1*x8-0.00667*x1*x8*x8-0.99*x4)+0.020101*x4 );
    B.add_ctr( mc::BASE_OPT::GE, -(57.425+1.098*x8-0.038*x8*x8+0.325*x6-0.99*x7)+0.020101*x7 );
    B.add_ctr( mc::BASE_OPT::EQ, 1.22*x4-x1-x5 );
    B.add_ctr( mc::BASE_OPT::EQ, 98000*x3*x11-x6 );
    B.add_ctr( mc::BASE_OPT::EQ, (x2+x5)*x12-x8 );
    B.add_ctr( mc::BASE_OPT::EQ, (x4*x9+1000*x3)*x11-1 );
    B.add_ctr( mc::BASE_OPT::EQ, x1*x12-1 );
  }, -1768.8069085614516, { 1698.0917269081533, 15818.233571922248, 54.104063374293226, 3031.222726973889,
     1999.9999999999916, 90.11561249754351, 95.0, 10.493092504705425, 1.5616365197982658, 153.53535353535355,
     1.6995896591722055e-05, 0.0005888963382565777 }, false } );

  for( auto& P : probs ){
    std::cout << "\n=== " << P.name << std::endl;
    std::vector<std::pair<std::string,std::function<void(TB&)>>> cfgs = {
      { "DRL", [](TB& B){ B.setup(); } },
      { "SCDRL", [](TB& B){ B.options.RELAXMETH = { B.options.SCDRL }; B.options.SCMODPROP = 3; B.setup(); } },
      { "SCQ", [](TB& B){ B.options.RELAXMETH = { B.options.SCQ }; B.options.SCMODPROP = 3; B.setup(); } },
      { "DRL+SCDRL", [](TB& B){ B.options.RELAXMETH = { B.options.DRL, B.options.SCDRL }; B.options.SCMODPROP = 3; B.setup(); } },
      { "NCO", [](TB& B){ B.options.NCOCUTS = true; B.setup(); } },
      { "LIFT", [](TB& B){ B.setup(); B.propagate_bounds(); B.lift_polynomial_subexpressions( true ); } },
      { "LIFT+QUAD", [](TB& B){ B.setup(); B.propagate_bounds(); B.lift_polynomial_subexpressions( true );
                                B.flatten_linear_functions( true ); B.quadratize_polynomial_functions( true ); } },
      { "QUAD(false)+DRLQ", [](TB& B){ B.options.RELAXMETH = { B.options.DRLQ }; B.setup(); B.propagate_bounds();
                                B.quadratize_polynomial_functions( false ); } },
      { "LIFT+QUAD+DRLQ", [](TB& B){ B.options.RELAXMETH = { B.options.DRLQ }; B.setup(); B.propagate_bounds();
                                B.lift_polynomial_subexpressions( true ); B.flatten_linear_functions( true );
                                B.quadratize_polynomial_functions( true ); } },
      { "DRLQ+SCDRL", [](TB& B){ B.options.RELAXMETH = { B.options.DRLQ, B.options.SCDRL }; B.options.SCMODPROP = 3; B.setup(); B.propagate_bounds();
                                B.quadratize_polynomial_functions( false ); } },
      { "ELIM", [](TB& B){ B.options.SELIM.ELIMMLIN = true; B.setup(); B.propagate_bounds(); B.eliminate_invertible_constraints( true ); } },
      { "ELIM+GS", [](TB& B){ B.options.SELIM.ELIMMLIN = true; B.options.ELIMGSBND = true; B.setup(); B.propagate_bounds(); B.eliminate_invertible_constraints( true ); } },
      { "ELIM+GS+IPOW", [](TB& B){ B.options.SELIM.ELIMMLIN = true; B.options.SELIM.ELIMNLIN = { mc::FFInv::Options::IPOW, mc::FFInv::Options::SQRT };
                                B.options.ELIMGSBND = true; B.options.ELIMLINPREF = false; B.setup(); B.propagate_bounds(); B.eliminate_invertible_constraints( true ); } },
      { "RED", [](TB& B){ B.setup(); B.propagate_bounds(); B.append_reduction_constraints( true ); } },
      { "RED+ELIM", [](TB& B){ B.options.REDELIM = true; B.setup(); B.propagate_bounds(); B.append_reduction_constraints( true ); } },
    };
    for( auto& [tag,cfg] : cfgs ){
      if( !only.empty() && only != tag ) continue;
      std::cout << "-- " << tag << std::endl;
      mc::FFGraph DAG;
      TB B; setopt( B );
      P.build( B, DAG );
      try{
        cfg( B );
        if( tag != "NCO" ) reform_check( B, tag, P );
        if( P.name == "HS071" && tag == "ELIM+GS+IPOW" ){
          // x1^2+x2^2+x3^2+x4^2 = 40 inverted for a variable: the square root of an expression in
          // [-35,37] over the box. With an interval type that refuses a range outside the domain
          // of a function (mc::Interval; the Boost intervals from MC++ 5.2.1), the inverse is not
          // defined over the variable ranges and no variable is eliminated
          bool strict = false;
          try{ I const r = mc::Op<I>::sqrt( I(-1.,4.) ); strict = !( mc::Op<I>::l(r) <= mc::Op<I>::u(r) ); }
          catch(...){ strict = true; }
          std::cout << "  " << tag << ": " << B.eliminated_variables().size() << " variable(s) eliminated, interval type "
                    << ( strict? "refuses": "restricts" ) << " sqrt([-1,4])" << std::endl;
          CHECK( !strict || B.eliminated_variables().empty(), tag+" no elimination through a square root that is not defined over the box" );
        }
        if( P.name == "GSUNIQ" && tag == "ELIM+GS+IPOW" ){
          CHECK( !B.eliminated_variables().count(1), tag+" y not eliminated (non-unique inverse of y^2=x)" );
          CHECK( B.eliminated_variables().count(2), tag+" z eliminated (unique inverse of z=x+1)" );
        }
        if( B.lifted_variables().size() ) CHECK( B.lifted_bounded(), tag+" lifted variables bounded" );
        relax( B, tag, P.fstar );
        relax_at( B, tag, P );
        // Refinement with binary breakpoints (MIP relaxation); not for the badly scaled TUNC29, on
        // which HiGHS returns wrong optima of the refined MIP (Gurobi solves the same model correctly)
        if( ( tag == "DRL" || tag == "LIFT" ) && P.check_at ) relax_refine( B, tag, P );
        reduce( B, tag, P );
        relax( B, tag+" after OBBT", P.fstar );
        TB C; C.deep_copy_from( B );
        relax( C, tag+" copy", P.fstar );
      }
      catch( mc::MINLPREF<I>::Exceptions& e ){ ++nfail; std::cout << "  FAIL exception " << e.what() << std::endl; }
      catch( mc::FFBase::Exceptions& e ){ ++nfail; std::cout << "  FAIL exception " << e.what() << std::endl; }
      catch( mc::SElimEnv::Exceptions& e ){ ++nfail; std::cout << "  FAIL exception " << e.what() << std::endl; }
      catch( std::exception& e ){ ++nfail; std::cout << "  FAIL exception " << e.what() << std::endl; }
      catch( mc::MIPSLV<I>::Exceptions& e ){ ++nfail; std::cout << "  FAIL exception " << e.what() << std::endl; }
      catch( ... ){ ++nfail; std::cout << "  FAIL unknown exception" << std::endl; }
    }
  }

  // Outcome of the elimination, on p*q = 3A + B solved for p = (3A+B)/q with A, B and q kept (V0, V1, V2;
  // p is V3): the uniqueness test ELIMGSBND refuses the inverse if the range of q contains zero
  if( only.empty() ){
    std::cout << "\n=== OUTCOME OF THE ELIMINATION" << std::endl;
    std::vector<std::pair<unsigned,unsigned>> const sel{ { 3, 1 } }; // V3 through function 1
    std::set<unsigned> const rem{ 0, 1, 2 };
    auto const pool = []( TB& B, mc::FFGraph& DAG, double const qlo ){
      mc::FFVar A( &DAG ), Bv( &DAG ), q( &DAG ), p( &DAG );
      B.set_dag( &DAG ); B.add_var( A, 0, 100 ); B.add_var( Bv, 0, 100 ); B.add_var( q, qlo, 100 ); B.add_var( p, 1, 3 );
      B.set_obj( mc::BASE_OPT::MIN, 6.*A + 16.*Bv - 10.*q*p );
      B.add_ctr( mc::BASE_OPT::EQ, p*q - 3.*A - Bv );
      B.options.DISPLEVEL = 1;
      B.options.SELIM.MIPSLV.SOLVER = (mc::MIPSLV<mc::Interval>::SOLVER_TYPE)(int)solver;
      B.options.SELIM.ELIMMLIN = true; B.options.ELIMVARKEEP = { "V0", "V1", "V2" }; B.options.ELIMGSBND = true;
      std::ostringstream os;
      B.setup( os ); B.propagate_bounds( nullptr, nullptr, nullptr, true, os );
    };
    try{
      // every elimination refused: returns false, and the model is unchanged -- its functions are
      // not moved into a reduced-space operation over all the variables
      { mc::FFGraph DAG; TB B; setopt( B ); pool( B, DAG, 0. );
        std::ostringstream os;
        bool const ok = B.eliminate_invertible_constraints( true, os );
        CHECK( !ok && B.eliminated_variables().empty() && B.reduced_variables().empty() && B.invertible_constraints() == sel
            && !B.contains_dagext() && B.problem_class() == mc::FFDep::Q,
               "every elimination refused by ELIMGSBND: returns false, model unchanged" );
        CHECK( os.str().find( "# NOT ELIMINATED, INVERSE NOT PROVEN UNIQUE: V3" ) != std::string::npos
            && os.str().find( "# NONE ELIMINATED" ) != std::string::npos && os.str().find( "# INDEPENDENT VARIABLES" ) == std::string::npos,
               "and displayed as such" ); }
      // elimination made: returns true, the reduced variables are those that remain
      { mc::FFGraph DAG; TB B; setopt( B ); pool( B, DAG, 1. );
        std::ostringstream os;
        bool const ok = B.eliminate_invertible_constraints( true, os );
        CHECK( ok && B.eliminated_variables().size() == 1 && B.eliminated_variables().count( 3 ) && B.reduced_variables() == rem
            && B.invertible_constraints() == sel && B.contains_dagext()
            && os.str().find( "NOT ELIMINATED" ) == std::string::npos && os.str().find( "# INDEPENDENT VARIABLES" ) != std::string::npos,
               "p eliminated: returns true, reduced variables V0, V1, V2, selection (V3, function 1)" ); }
      // search only: the selection is read from invertible_constraints, and the model is unchanged
      { mc::FFGraph DAG; TB B; setopt( B ); pool( B, DAG, 1. );
        std::ostringstream os;
        bool const ok = B.eliminate_invertible_constraints( false, os );
        CHECK( ok && B.invertible_constraints() == sel && B.eliminated_variables().empty() && B.reduced_variables().empty()
            && !B.contains_dagext(), "search without add2dag: returns true, selection kept, model unchanged" );
        CHECK( B.eliminate_invertible_constraints( true, os ) && B.eliminated_variables().count( 3 ), "then with add2dag: p eliminated" );
        B.setup( os );
        CHECK( B.invertible_constraints().empty() && B.eliminated_variables().empty() && !B.contains_dagext(), "selection cleared by setup" ); }
      // a model given with an FFDAGEXT operation
      { mc::FFGraph DAG; TB B; setopt( B );
        std::vector<mc::FFVar> X( 2 ); for( auto& x: X ) x.set( &DAG );
        mc::DAGEXT<I> EXT( &DAG, X, { sqr(X[0]-2.) + sqr(X[1]-1.), X[0]*X[1] - 2. } );
        mc::FFDAGEXT<I> Op;
        std::vector<mc::FFVar> F = Op( X, &EXT );
        B.set_dag( &DAG ); B.add_var( X[0], 0.5, 4 ); B.add_var( X[1], 0.5, 4 );
        B.set_obj( mc::BASE_OPT::MIN, F[0] ); B.add_ctr( mc::BASE_OPT::LE, F[1] );
        B.setup();
        CHECK( B.contains_dagext(), "model given with an FFDAGEXT operation: contains_dagext" ); }
      // a variable without bound in a function held by the reduced-space operation: c >= x^2*y - 20
      // after the elimination of z = x*y, with minimum c = 0. The operation is relaxed by McCormick
      // cuts at the mid-point of the ranges, whose constants are lost to rounding at the mid-point of
      // an unbounded range -- the cut then reads c >= s.(x,y), which leaves out c = 0: no elimination
      // then, and a valid relaxation in each case
      { auto const wide = []( TB& B, mc::FFGraph& DAG, double const cup, std::ostream& os ){
          mc::FFVar x( &DAG ), y( &DAG ), z( &DAG ), c( &DAG );
          B.set_dag( &DAG ); B.add_var( x, 1, 2 ); B.add_var( y, 1, 2 ); B.add_var( z, 1, 4 ); B.add_var( c, 0, cup );
          B.set_obj( mc::BASE_OPT::MIN, c );
          B.add_ctr( mc::BASE_OPT::EQ, z - x*y );
          B.add_ctr( mc::BASE_OPT::GE, c - z*x + 20. );
          B.options.DISPLEVEL = 1;
          B.options.SELIM.MIPSLV.SOLVER = (mc::MIPSLV<mc::Interval>::SOLVER_TYPE)(int)solver;
          B.options.ELIMVARKEEP = { "V0", "V1", "V3" };
          B.setup( os ); B.propagate_bounds( nullptr, nullptr, nullptr, true, os );
          return B.eliminate_invertible_constraints( true, os );
        };
        { mc::FFGraph DAG; TB B; setopt( B );
          std::ostringstream os;
          bool const ok = wide( B, DAG, mc::BASE_OPT::INF, os );
          CHECK( !ok && B.eliminated_variables().empty() && B.reduced_variables().empty() && !B.contains_dagext()
              && os.str().find( "# NONE ELIMINATED: RANGE TOO WIDE FOR THE RELAXATION OF THE REDUCED FUNCTIONS: V3" ) != std::string::npos,
                 "unbounded variable in a reduced function: returns false, model unchanged, displayed" );
          relax( B, "unbounded variable, no elimination", 0. ); }
        { mc::FFGraph DAG; TB B; setopt( B );
          std::ostringstream os;
          bool const ok = wide( B, DAG, 100., os );
          CHECK( ok && B.eliminated_variables().size() == 1 && B.eliminated_variables().count( 2 ) && B.contains_dagext(),
                 "same model with c <= 100: z eliminated" );
          relax( B, "bounded variable, z eliminated", 0. ); }
        { mc::FFGraph DAG; TB B; setopt( B ); B.options.ELIMMAXDIAM = 10.;
          std::ostringstream os;
          bool const ok = wide( B, DAG, 100., os );
          CHECK( !ok && B.eliminated_variables().empty() && !B.contains_dagext(), "c <= 100 with ELIMMAXDIAM = 10: no elimination" ); }
        { mc::FFGraph DAG; TB B; setopt( B ); B.options.OPELIM.RELAX = { B.options.OPELIM.AUX };
          std::ostringstream os;
          bool const ok = wide( B, DAG, mc::BASE_OPT::INF, os );
          CHECK( ok && B.eliminated_variables().count( 2 ) && B.contains_dagext(),
                 "unbounded variable with the operation relaxed through its expression tree (AUX): no test, z eliminated" );
          relax( B, "unbounded variable, z eliminated, AUX", 0. ); } }
      // no invertible constraint
      { mc::FFGraph DAG; TB B; setopt( B );
        mc::FFVar x( &DAG ), y( &DAG );
        B.set_dag( &DAG ); B.add_var( x, -2, 2 ); B.add_var( y, -2, 2 );
        B.set_obj( mc::BASE_OPT::MIN, x + y ); B.add_ctr( mc::BASE_OPT::LE, x*y - 1. );
        B.options.SELIM.MIPSLV.SOLVER = (mc::MIPSLV<mc::Interval>::SOLVER_TYPE)(int)solver;
        B.setup();
        bool const r1 = B.eliminate_invertible_constraints( false ), r2 = B.eliminate_invertible_constraints( true );
        CHECK( !r1 && !r2 && B.invertible_constraints().empty(), "no equality constraint: returns false without and with add2dag" ); }
    }
    catch( mc::MINLPREF<I>::Exceptions& e ){ ++nfail; std::cout << "  FAIL exception " << e.what() << std::endl; }
    catch( mc::SElimEnv::Exceptions& e ){ ++nfail; std::cout << "  FAIL exception " << e.what() << std::endl; }
    catch( std::exception& e ){ ++nfail; std::cout << "  FAIL exception " << e.what() << std::endl; }
    catch( ... ){ ++nfail; std::cout << "  FAIL unknown exception" << std::endl; }
  }

  // Lifting then quadratization: the product x*y lifted as the argument of exp is also a monomial
  // of the polynomial parts, and stands for a single lifted variable
  {
    std::cout << "\n=== REPEATED LIFTING" << std::endl;
    for( int pb=0; pb<2; ++pb ){
      mc::FFGraph DAG; TB B; setopt( B );
      mc::FFVar x( &DAG ), y( &DAG ), z( &DAG );
      B.set_dag( &DAG ); B.add_var( x, 0.5, 2 ); B.add_var( y, 0.5, 2 ); B.add_var( z, 0.5, 2 );
      if( !pb ){
        B.set_obj( mc::BASE_OPT::MIN, exp(x*y) + x*y*z );
        B.add_ctr( mc::BASE_OPT::GE, x*y*sqr(z) - 1 );
      }
      else{
        B.set_obj( mc::BASE_OPT::MIN, exp(y*x) + x*y*z + log(sqr(x)*z) );
        B.add_ctr( mc::BASE_OPT::GE, y*x*sqr(z) + x*x*z - 1 );
      }
      std::string const tag = ( pb? "model 2": "model 1" );
      try{
        B.setup(); B.propagate_bounds(); B.lift_polynomial_subexpressions( true );
        B.flatten_linear_functions( true ); B.quadratize_polynomial_functions( true );
        CHECK( B.lifted_distinct(), tag+" lifted variables stand for distinct expressions (" << B.nX() << " variables, " << B.nF() << " functions)" );
        std::vector<double> const xs = { 0.7, 1.9, 1.3 };
        auto const [viol,f] = B.check_point( xs, true );
        double const fs = ( !pb? std::exp(xs[0]*xs[1]) + xs[0]*xs[1]*xs[2]
                               : std::exp(xs[0]*xs[1]) + xs[0]*xs[1]*xs[2] + std::log(xs[0]*xs[0]*xs[2]) );
        CHECK( viol < 1e-9 && std::fabs( f - fs ) < 1e-9*std::fabs( fs ), tag+" reformulation agrees with the model at a feasible point" );
        int const stat = B.relax_model();
        double const lb = ( stat==0 || stat==1 )? B.relax_solver()->get_objective_bound(): -1e30;
        CHECK( (stat==0||stat==1) && lb <= fs + 1e-6, tag+" relaxation bound " << lb << " <= objective at a feasible point " << fs );
      }
      catch( ... ){ ++nfail; std::cout << "  FAIL exception" << std::endl; }
    }
  }

  // Reduction constraints in the reformulation: redcuts gives the order of the search, and its sign
  // the divisions. Model 1 has one reduction constraint at order 2, x1*y*(x1 + x2 - 1), and none at
  // order 1; model 2 has one with a division, (FT*x1 + FT*x2 - FT)/FT, and none without. The
  // display says what was found
  {
    std::cout << "\n=== REDUCTION CONSTRAINTS IN THE REFORMULATION" << std::endl;
    struct RED { int nred; unsigned order; bool nodiv; std::string disp; };
    auto red = [&]( int const model, int const redcuts, bool const elim=false ){
      mc::FFGraph DAG; TB B; setopt( B );
      if( model == 1 ){
        mc::FFVar x1( &DAG ), x2( &DAG ), y( &DAG );
        B.set_dag( &DAG ); B.add_var( x1, 0.1, 2 ); B.add_var( x2, 0.1, 2 ); B.add_var( y, 0.1, 2 );
        B.set_obj( mc::BASE_OPT::MIN, y - x1 );
        B.add_ctr( mc::BASE_OPT::EQ, x1 + x2 - 1 );
        B.add_ctr( mc::BASE_OPT::GE, x1*x1*y + 2*x1*x2*y - x1*y - 0.2 );
      }
      else{
        mc::FFVar FT( &DAG ), F1( &DAG ), F2( &DAG ), x1( &DAG ), x2( &DAG );
        B.set_dag( &DAG );
        for( auto const& v : { FT, F1, F2, x1, x2 } ) B.add_var( v, 0.1, 10 );
        B.set_obj( mc::BASE_OPT::MIN, F1 + F2 - 2*FT );
        B.add_ctr( mc::BASE_OPT::EQ, x1*FT - F1 ); B.add_ctr( mc::BASE_OPT::EQ, x2*FT - F2 );
        B.add_ctr( mc::BASE_OPT::EQ, x1*FT + x2*FT - FT );
      }
      B.options.REDELIM = elim;
      B.setup(); B.propagate_bounds();
      int const n0 = B.nF();
      std::ostringstream os;
      B.options.DISPLEVEL = 1;
      B.reformulate_model( -1, redcuts, os );   // the model as it is written
      return RED{ (int)B.nF() - n0, B.options.SRED.ORDER, B.options.SRED.NODIV, os.str() };
    };
    auto shows = []( RED const& r, std::string const& what ){ return r.disp.find( what ) != std::string::npos; };
    try{
      RED const r10 = red( 1, 0 ), r11 = red( 1, 1 ), r12 = red( 1, 2 ), r1m2 = red( 1, -2 ), r12e = red( 1, 2, true );
      CHECK( !r10.nred && r10.disp.empty() && !r11.nred && r11.order == 1 && r11.nodiv && r12.nred == 1 && r12.order == 2 && r12.nodiv
          && r1m2.nred == 1 && r1m2.order == 2 && !r1m2.nodiv,
             "model 1: redcuts 0, no search; 1, none at order 1; 2 and -2, " << r12.nred << " and " << r1m2.nred << " at order 2, without and with divisions" );
      CHECK( shows( r11, "# SEARCHING REDUCTION CONSTRAINTS\n# NONE DETECTED\n" ) && shows( r12, "# 1 REDUCTION CONSTRAINT\n" )
          && shows( r12e, "# 1 REDUCTION CONSTRAINT, 1 MONOMIAL LINEARIZED\n" ),
             "model 1: display of what the search found, without and with REDELIM" );
      RED const r21 = red( 2, 1 ), r2m1 = red( 2, -1 );
      CHECK( !r21.nred && r21.nodiv && r2m1.nred == 1 && r2m1.order == 1 && !r2m1.nodiv,
             "model 2: redcuts 1, none without division; -1, " << r2m1.nred << " with divisions" );
    }
    catch( ... ){ ++nfail; std::cout << "  FAIL exception" << std::endl; }
  }

  // The flattened functions are those of the model from then on, in the relaxation too, also when the
  // bounds were updated before the flattening -- the expression trees of the functions date from that
  // update. On [0,1]^2: sqr(x-y) has the bound 0 as written and -0.5 once expanded;
  // (x+y)*(x-y) - sqr(x) + sqr(y) + x has the bound -0.75 as written, and is x once flattened, a
  // linear function with the bound 0; and x + y subject to sqr(x-y) >= 0.25, of minimum 0.5, has the
  // bound 0 as written and 0.25 with the constraint expanded. Then the reformulation without
  // auxiliary variables (SLIFT.NOAUXIL): the factors are kept at level 1, where the functions are not
  // flattened, and expanded at level 3. Level 0 is level 1 without auxiliary variables whatever the
  // option holds, which it leaves as it was; level -1 is the model as it is written
  {
    std::cout << "\n=== FLATTENING AND THE RELAXATION" << std::endl;
    struct FLAT { double lb; unsigned nX; mc::FFDep::TYPE cls; bool noaux; };
    // how -- 0: as written; 1: flattened after an update of the bounds; 2: after a propagation;
    // 11, 13: reformulation at levels 1 and 3; 21, 23: the same without auxiliary variables;
    // 10: reformulation at level 0; 9: at level -1
    auto flat = [&]( int const model, int const how ){
      mc::FFGraph DAG; TB B; setopt( B );
      mc::FFVar x( &DAG ), y( &DAG );
      B.set_dag( &DAG ); B.add_var( x, 0, 1 ); B.add_var( y, 0, 1 );
      switch( model ){
        case 1:  B.set_obj( mc::BASE_OPT::MIN, sqr( x - y ) ); break;
        case 2:  B.set_obj( mc::BASE_OPT::MIN, (x + y)*(x - y) - sqr( x ) + sqr( y ) + x ); break;
        case 4:  B.set_obj( mc::BASE_OPT::MIN, x*y*x - sqr( x )*y + x ); break; // one monomial written in two forms
        default: B.set_obj( mc::BASE_OPT::MIN, x + y );
                 B.add_ctr( mc::BASE_OPT::GE, sqr( x - y ) - 0.25 ); break;
      }
      B.options.SLIFT.NOAUXIL = ( how > 20 );
      B.setup();
      if( how == 1 ) B.update_bounds();
      if( how == 2 ) B.propagate_bounds();
      if( how == 1 || how == 2 ){
        B.flatten_linear_functions( true ); B.flatten_quadratic_functions( true ); B.flatten_polynomial_functions( true );
      }
      if( how >= 9 ) B.reformulate_model( how == 9? -1: how % 10, 0 );
      int const stat = B.relax_model();
      return FLAT{ ( stat==0 || stat==1 )? B.relax_solver()->get_objective_bound(): -1e30, (unsigned)B.nX(), B.problem_class(),
                   B.options.SLIFT.NOAUXIL };
    };
    auto near = []( double const a, double const b ){ return std::fabs( a - b ) < 1e-6; };
    try{
      FLAT const s0 = flat( 1, 0 ), s1 = flat( 1, 1 ), s2 = flat( 1, 2 );
      CHECK( near( s0.lb, 0 ) && near( s1.lb, -0.5 ) && near( s2.lb, -0.5 ),
             "sqr(x-y): bound " << s0.lb << " as written, " << s1.lb << " and " << s2.lb << " flattened after the bounds were updated, propagated" );
      FLAT const c0 = flat( 2, 0 ), c1 = flat( 2, 1 ), c2 = flat( 2, 2 );
      CHECK( near( c0.lb, -0.75 ) && c0.cls == mc::FFDep::Q && near( c1.lb, 0 ) && c1.cls == mc::FFDep::L && near( c2.lb, 0 ),
             "terms that cancel: bound " << c0.lb << " as written, a quadratic model; " << c1.lb << " flattened, a linear one" );
      FLAT const k0 = flat( 3, 0 ), k1 = flat( 3, 1 );
      CHECK( near( k0.lb, 0 ) && near( k1.lb, 0.25 ),
             "sqr(x-y) >= 0.25 in a constraint: bound " << k0.lb << " as written, " << k1.lb << " flattened" );
      FLAT const a1 = flat( 1, 11 ), a3 = flat( 1, 13 ), n1 = flat( 1, 21 ), n3 = flat( 1, 23 );
      CHECK( a1.nX > 2 && near( a1.lb, 0 ) && n1.nX == 2 && near( n1.lb, 0 ),
             "sqr(x-y) at level 1: factor kept with " << a1.nX - 2 << " auxiliary variables, and without any (NOAUXIL), bounds " << a1.lb << ", " << n1.lb );
      CHECK( near( a3.lb, -0.5 ) && n3.nX == 2 && near( n3.lb, -0.5 ),
             "sqr(x-y) at level 3: expanded, bounds " << a3.lb << ", " << n3.lb << " (NOAUXIL)" );
      FLAT const m1 = flat( 2, 21 ), m3 = flat( 2, 23 );
      CHECK( m1.nX == 2 && near( m1.lb, -0.75 ) && m3.nX == 2 && near( m3.lb, 0 ),
             "terms that cancel, NOAUXIL: bound " << m1.lb << " at level 1, factors kept; " << m3.lb << " at level 3" );
      FLAT const z1 = flat( 1, 10 ), z2 = flat( 2, 10 ), w1 = flat( 1, 9 ), w2 = flat( 2, 9 );
      CHECK( z1.nX == 2 && near( z1.lb, n1.lb ) && z2.nX == 2 && near( z2.lb, m1.lb ) && z2.cls == m1.cls && !z1.noaux && !z2.noaux,
             "level 0: level 1 without auxiliary variables (bounds " << z1.lb << ", " << z2.lb << "), with SLIFT.NOAUXIL left off" );
      CHECK( near( w1.lb, s0.lb ) && w1.nX == s0.nX && w1.cls == s0.cls && near( w2.lb, c0.lb ) && w2.nX == c0.nX && w2.cls == c0.cls,
             "level -1: the model as it is written (bounds " << w1.lb << ", " << w2.lb << ")" );
      FLAT const r4 = flat( 4, 0 ), w4 = flat( 4, 9 ), z4 = flat( 4, 10 );
      CHECK( r4.cls == mc::FFDep::P && w4.cls == mc::FFDep::P && z4.cls == mc::FFDep::L && z4.nX == 2,
             "x*y*x - sqr(x)*y + x: a polynomial model as written and at level -1, a linear one at level 0, where the two forms of the monomial are one" );
    }
    catch( ... ){ ++nfail; std::cout << "  FAIL exception" << std::endl; }
  }

  // Parameters: min (x-p)^2 + y + exp(p*x)/10 s.t. x*y >= 1, x in [0.5,2], y in [0.5,4], with the
  // optimum for each value of the parameter p located on a grid of the curve x*y = 1
  {
    std::cout << "\n=== PARAMETERS" << std::endl;
    typedef mc::MINLPBND<I>::Options OPT;
    std::vector<std::pair<std::string,std::set<OPT::RELAX>>> const meths =
      { { "DRL", { OPT::DRL } }, { "SCDRL", { OPT::SCDRL } }, { "SCQ", { OPT::SCQ } }, { "DRL+SCDRL", { OPT::DRL, OPT::SCDRL } } };
    for( auto const& [tag,meth] : meths ){
      mc::FFGraph DAG; TB B; setopt( B );
      mc::FFVar x( &DAG ), y( &DAG ), p( &DAG );
      B.set_dag( &DAG ); B.add_var( x, 0.5, 2 ); B.add_var( y, 0.5, 4 ); B.add_par( p );
      B.set_obj( mc::BASE_OPT::MIN, sqr( x - p ) + y + exp( p*x )/10. );
      B.add_ctr( mc::BASE_OPT::GE, x*y - 1 );
      B.options.RELAXMETH = meth;
      try{
        B.setup();
        for( double const pval : { 1., 2. } ){
          double fs = 1e30, xs = 0.;
          for( int i=0; i<=3000; ++i ){
            double const xv = 0.5 + 1.5*i/3000., yv = std::max( 0.5, 1./xv ), f = (xv-pval)*(xv-pval) + yv + std::exp( pval*xv )/10.;
            if( f < fs ){ fs = f; xs = xv; }
          }
          int const stat = B.relax_model( nullptr, &pval );
          double const lb = ( stat==0 || stat==1 )? B.relax_solver()->get_objective_bound(): -1e30;
          std::ostringstream os; os << tag << ", p = " << pval << ": bound " << lb << " <= f* = " << fs;
          CHECK( (stat==0||stat==1) && lb <= fs + 1e-6 && lb >= fs - 1., os.str() );
          unsigned nred = 0;
          int const stat2 = B.reduce_bounds( nred, nullptr, &pval, &fs );
          double const xl = mc::Op<I>::l( B.variable_bounds()[0] ), xu = mc::Op<I>::u( B.variable_bounds()[0] );
          CHECK( (stat2==0||stat2==1) && xl <= xs + 1e-3 && xu >= xs - 1e-3, tag+": bound tightening with the incumbent value keeps x*" );
        }
      }
      catch( mc::MINLPREF<I>::Exceptions& e ){ ++nfail; std::cout << "  FAIL exception " << e.what() << std::endl; }
      catch( mc::MIPSLV<I>::Exceptions& e ){ ++nfail; std::cout << "  FAIL exception " << e.what() << std::endl; }
      catch( ... ){ ++nfail; std::cout << "  FAIL unknown exception" << std::endl; }
    }
  }

  // Quadratization with parameters: the parameter is in the coefficients of the quadratic forms,
  // which are computed once. For each value of the parameter the bound must be the one obtained
  // with that number in the model
  {
    std::cout << "\n=== PARAMETERS AND QUADRATIZATION" << std::endl;
    typedef mc::MINLPBND<I>::Options OPT;
    // min p x^3 y + (x-p)^2 + y - p x y^2  s.t.  x y >= 1,  x in [0.5,2], y in [0.5,4]
    auto const model = []( TB& B, mc::FFGraph& DAG, double const* pnum ){
      mc::FFVar x( &DAG ), y( &DAG );
      B.set_dag( &DAG ); B.add_var( x, 0.5, 2 ); B.add_var( y, 0.5, 4 );
      mc::FFVar p;
      if( pnum ) p = *pnum;
      else{ p.set( &DAG ); B.add_par( p ); }
      B.set_obj( mc::BASE_OPT::MIN, p*x*x*x*y + sqr( x - p ) + y - p*x*y*y );
      B.add_ctr( mc::BASE_OPT::GE, x*y - 1 ); };
    auto const reformulate = []( TB& B, int const cfg ){
      B.options.RELAXMETH = { OPT::DRLQ };
      B.setup();
      if( cfg == 2 ){ B.lift_polynomial_subexpressions( true ); B.flatten_linear_functions( true ); }
      B.quadratize_polynomial_functions( cfg != 1 ); };
    std::vector<std::string> const tags = { "QUAD+DRLQ", "QUAD(false)+DRLQ", "LIFT+QUAD+DRLQ" };
    for( int cfg=0; cfg<3; ++cfg ){
      try{
        mc::FFGraph DAG; TB B; setopt( B );
        model( B, DAG, nullptr ); reformulate( B, cfg );
        for( double const pval : { 1., 2., -0.5, 0. } ){
          double fs = 1e30;
          for( int i=0; i<=150; ++i ) for( int j=0; j<=175; ++j ){
            double const xv = 0.5 + 1.5*i/150., yv = 0.5 + 3.5*j/175.;
            if( xv*yv >= 1. ) fs = std::min( fs, pval*xv*xv*xv*yv + (xv-pval)*(xv-pval) + yv - pval*xv*yv*yv );
          }
          int const stat = B.relax_model( nullptr, &pval );
          double const lb = ( stat==0 || stat==1 )? B.relax_solver()->get_objective_bound(): -1e30;
          mc::FFGraph DAGN; TB N; setopt( N );
          model( N, DAGN, &pval ); reformulate( N, cfg );
          int const statn = N.relax_model();
          double const lbn = ( statn==0 || statn==1 )? N.relax_solver()->get_objective_bound(): 1e30;
          std::ostringstream os; os << tags[cfg] << ", p = " << pval << ": bound " << lb << " <= f* = " << fs << ", equal to the bound with the number in the model (" << lbn << ")";
          CHECK( (stat==0||stat==1) && lb <= fs + 1e-6 && std::fabs( lb - lbn ) <= 1e-6 * std::max( 1., std::fabs( lbn ) )
                 && ( B.variables().size() == N.variables().size() || pval == 0. ), os.str() ); // the number 0 removes terms from the model
        }
      }
      catch( mc::MINLPREF<I>::Exceptions& e ){ ++nfail; std::cout << "  FAIL exception " << e.what() << std::endl; }
      catch( mc::MIPSLV<I>::Exceptions& e ){ ++nfail; std::cout << "  FAIL exception " << e.what() << std::endl; }
      catch( ... ){ ++nfail; std::cout << "  FAIL unknown exception" << std::endl; }
    }
  }

  // Quadratic cuts with the eigenvalue decomposition of the quadratic forms (POLY.DCCUTS for the
  // polynomial functions, SCPOLY.DCCUTS for the Chebyshev models; 1: in place of the products): the bound
  // stays below f*, and the relaxation is not weakened by these cuts: its optimal value, as the
  // solver reports it, is not below the value without them beyond the tolerances. The proven bound
  // is not compared: it is recovered from the multipliers of the solver, and on a badly scaled
  // relaxation can be well below the optimal value while remaining valid
  {
    std::cout << "\n=== DC CUTS" << std::endl;
    typedef mc::MINLPBND<I>::Options OPT;
    std::vector<std::string> const tags = { "QUAD(false)+DRLQ", "LIFT+QUAD+DRLQ", "SCQ" };
    // Relaxation of a problem in a configuration, with or without DC cuts: proven bound, optimal
    // value reported by the solver, numbers of auxiliary variables and of cuts
    struct Res { double lb = 1e30, val = 1e30; size_t naux = 0, ncut = 0; bool feas = true; };
    auto dcrelax = [&]( Problem const& prob, int const cfg, bool const dc, double const tol, double const ratio,
                        bool const atx ){
      Res r;
      try{
        mc::FFGraph DAG; TB B; setopt( B );
        prob.build( B, DAG );
        B.options.POLY.DCCUTS = B.options.SCPOLY.DCCUTS = dc;
        if( tol >= 0. )   B.options.POLY.DCTOL = B.options.SCPOLY.DCTOL = tol;
        if( ratio >= 0. ) B.options.POLY.DCMAXRATIO = B.options.SCPOLY.DCMAXRATIO = ratio;
        if( cfg == 2 ){ B.options.RELAXMETH = { OPT::SCQ }; B.options.SCMODPROP = 3; B.setup(); }
        else{
          B.options.RELAXMETH = { OPT::DRLQ };
          B.setup(); B.propagate_bounds();
          if( cfg == 1 ){ B.lift_polynomial_subexpressions( true ); B.flatten_linear_functions( true ); }
          B.quadratize_polynomial_functions( cfg == 1 );
        }
        int stat = B.relax_model();
        if( stat == 0 || stat == 1 ){
          r.lb  = B.relax_solver()->get_objective_bound();
          r.val = B.relax_solver()->get_objective();
        }
        else r.lb = r.val = -1e30;
        std::tie( r.naux, r.ncut ) = B.relax_size();
        if( atx && prob.check_at ){
          auto X = B.full_point( prob.xstar );
          stat = B.relax_eval( X.data() );
          if( stat != 0 && stat != 1 ) r.feas = false;
        }
      }
      catch( mc::MINLPREF<I>::Exceptions& e ){ std::cout << "  exception " << e.what() << std::endl; }
      catch( mc::MIPSLV<I>::Exceptions& e ){ std::cout << "  exception " << e.what() << std::endl; }
      catch( ... ){ std::cout << "  unknown exception" << std::endl; }
      return r;
    };

    for( auto const& prob : probs )
      for( int cfg=0; cfg<3; ++cfg ){
        if( !only.empty() && only != tags[cfg] ) continue;
        Res const r0 = dcrelax( prob, cfg, false, -1., -1., false ), r1 = dcrelax( prob, cfg, true, -1., -1., false );
        double const tol = 1e-5 * std::max( 1., std::fabs( prob.fstar ) );
        std::ostringstream os; os << prob.name << ", " << tags[cfg] << " with DC cuts: bound " << r1.lb << " <= f* = " << prob.fstar
                                  << ", value " << r1.val << " not below the value without them (" << r0.val << ")";
        CHECK( r1.lb <= prob.fstar + tol && r1.val >= r0.val - tol, os.str() );
      }

    // Eigen-terms with a negligible eigenvalue are not given a variable and cuts (DCTOL, relative
    // to the largest eigenvalue of the quadratic form): same optimal value as with all the eigen-terms
    // (0) and a smaller relaxation. With a tolerance that also neglects eigen-terms that matter, the
    // relaxation remains valid since their range is accounted for. No limit on the width of the
    // eigen-terms here (DCMAXRATIO), which would leave EX6_1_4 without DC cuts
    double const INF = mc::BASE_OPT::INF;
    CHECK( OPT().POLY.DCTOL == 1e-12 && OPT().SCPOLY.DCTOL == 1e-12, "POLY.DCTOL and SCPOLY.DCTOL are 1e-12 by default" );
    for( auto const& prob : probs )
      for( int cfg=0; cfg<3; cfg+=2 ){
        if( !only.empty() && only != tags[cfg] ) continue;
        if( prob.name != "HS071" && prob.name != "EX6_1_4" && !( prob.name == "TUNC29" && cfg == 2 ) ) continue;
        double const dctol[5] = { 0., -1., 1e-3, 0.3, 2. }; // -1: default
        Res r[5]; bool feas = true;
        for( int k=0; k<5; ++k ){
          r[k] = dcrelax( prob, cfg, true, dctol[k], INF, k > 0 );
          feas = feas && r[k].feas;
        }
        double const tol = 1e-5 * std::max( 1., std::fabs( prob.fstar ) );
        std::ostringstream os; os << prob.name << ", " << tags[cfg] << ": value " << r[1].val << " without the negligible eigen-terms, "
                                  << r[0].val << " with all of them; " << r[1].naux << " auxiliary variables and " << r[1].ncut
                                  << " cuts instead of " << r[0].naux << " and " << r[0].ncut;
        CHECK( std::fabs( r[1].val - r[0].val ) <= tol && r[1].naux < r[0].naux && r[1].ncut < r[0].ncut, os.str() );
        std::ostringstream os2; os2 << prob.name << ", " << tags[cfg] << " with DCTOL 1e-3, 0.3 and 2: bounds " << r[2].lb << ", "
                                    << r[3].lb << ", " << r[4].lb << " <= f* = " << prob.fstar
                                    << ( prob.check_at? ", relaxations feasible at x*": "" ) << "; " << r[2].naux << ", " << r[3].naux
                                    << ", " << r[4].naux << " auxiliary variables";
        CHECK( r[2].lb <= prob.fstar + tol && r[3].lb <= prob.fstar + tol && r[4].lb <= prob.fstar + tol && feas
               && r[2].naux <= r[1].naux && r[3].naux <= r[2].naux && r[4].naux < r[1].naux, os2.str() );
      }

    // A quadratic form gets no DC cuts if one of its eigen-terms is much wider than the form itself
    // (DCMAXRATIO): HS071 keeps its DC cuts, EX6_1_4, whose eigen-terms are up to 1e5 times
    // wider than their forms, gets none, and its relaxation is then the one without DC cuts
    CHECK( OPT().POLY.DCMAXRATIO == 10. && OPT().SCPOLY.DCMAXRATIO == 10., "POLY.DCMAXRATIO and SCPOLY.DCMAXRATIO are 10 by default" );
    for( auto const& prob : probs ){
      if( prob.name != "HS071" && prob.name != "EX6_1_4" && prob.name != "TUNC29" ) continue;
      if( !only.empty() && only != tags[0] ) continue;
      Res const r0 = dcrelax( prob, 0, false, -1., -1., false ), rd = dcrelax( prob, 0, true, -1., -1., true ),
                ri = dcrelax( prob, 0, true, -1., INF, false );
      double const tol = 1e-5 * std::max( 1., std::fabs( prob.fstar ) );
      std::ostringstream os; os << prob.name << ", " << tags[0] << " with DC cuts: " << rd.naux << " auxiliary variables, "
                                << ri.naux << " without limit on the width of the eigen-terms and " << r0.naux << " without DC cuts; bound "
                                << rd.lb << " <= f* = " << prob.fstar << ( prob.check_at? ", relaxation feasible at x*": "" );
      bool ok = rd.lb <= prob.fstar + tol && rd.feas && rd.naux <= ri.naux && rd.naux >= r0.naux;
      if( prob.name == "HS071" )   ok = ok && rd.naux == ri.naux && rd.naux > r0.naux;
      if( prob.name == "EX6_1_4" ) ok = ok && rd.naux == r0.naux && rd.ncut == r0.ncut && ri.naux > r0.naux
                                          && std::fabs( rd.lb - r0.lb ) <= tol;
      CHECK( ok, os.str() );
    }
  }

  // Refinement of the relaxation with breakpoints (refine_polrelax): number of breakpoints added,
  // bisection when the point of the relaxation is already a breakpoint, more breakpoints around
  // the point with BKPTDELTA, fewer with the original variables only (BKPTVARS), and the refined
  // relaxations remain valid
  if( only.empty() || only == "DRL" ){
    std::cout << "\n=== REFINEMENT" << std::endl;
    typedef mc::MINLPBND<I>::Options OPT;
    auto const& P = probs[0]; // HS071
    double const tol = 1e-5 * std::max( 1., std::fabs( P.fstar ) );
    auto refined = [&]( double const delta, int const vars, unsigned& n1, unsigned& n2, double& lb0, double& lb2 ){
      mc::FFGraph DAG; TB B; setopt( B );
      P.build( B, DAG );
      B.options.BKPTDELTA = delta; B.options.BKPTVARS = vars;
      B.setup();
      int stat = B.relax_model();
      lb0 = ( stat == 0 || stat == 1 )? B.relax_solver()->get_objective_bound(): -1e30;
      n1 = B.refine_polrelax( nullptr, false ); // at the point of the relaxation, cuts kept
      n2 = B.refine_polrelax();                 // the same point again: bisection
      stat = B.relax_model( nullptr, nullptr, nullptr, nullptr, 0, true, false );
      lb2 = ( stat == 0 || stat == 1 )? B.relax_solver()->get_objective_bound(): 1e30;
    };
    unsigned n1, n2, d1, d2, o1, o2; double lb0, lb2, dlb0, dlb2, olb0, olb2;
    refined( 0., OPT::ALLVARS, n1, n2, lb0, lb2 );
    CHECK( n1 > 0 && n2 > 0 && lb2 <= P.fstar + tol && lb2 >= lb0 - tol,
           "HS071, DRL: " << n1 << " breakpoints at the point of the relaxation, " << n2 << " by bisection when it is "
           "already a breakpoint; bound " << lb0 << " then " << lb2 << " <= f* = " << P.fstar );
    refined( 10., OPT::ALLVARS, d1, d2, dlb0, dlb2 );
    CHECK( d1 > n1 && dlb2 <= P.fstar + tol && dlb2 >= dlb0 - tol,
           "HS071, DRL with BKPTDELTA = 10: " << d1 << " breakpoints around the point of the relaxation (" << n1
           << " without); bound " << dlb2 << " <= f* = " << P.fstar );
    refined( 0., OPT::ORIGVARS, o1, o2, olb0, olb2 );
    CHECK( o1 > 0 && o1 <= 4 && o1 < n1 && olb2 <= P.fstar + tol && olb2 >= olb0 - tol,
           "HS071, DRL with BKPTVARS = ORIGVARS: " << o1 << " breakpoints on the 4 original variables (" << n1
           << " on all the variables of the image); bound " << olb2 << " <= f* = " << P.fstar );
    CHECK( OPT().BKPTDELTA == 0. && OPT().BKPTVARS == OPT::ALLVARS, "BKPTDELTA is 0 and BKPTVARS is ALLVARS by default" );

    // A variable whose cuts are all left out of the relaxation -- here those of the product c*b*a,
    // over ranges of up to 1e29 -- has no value at the point of the relaxation: the refinement
    // places no breakpoint on it, where it stopped with MIPSLV::Exceptions::VARIABLE. The minimum
    // of x*u - x^2 over [0,3]x[-1,2] is -12
    {
      mc::FFGraph DAG; TB B; setopt( B );
      mc::FFVar x( &DAG ), u( &DAG ), a( &DAG ), b( &DAG ), c( &DAG ), w( &DAG );
      B.set_dag( &DAG ); B.add_var( x, 0, 3 ); B.add_var( u, -1, 2 ); B.add_var( a, -1e29, 1e29 );
      B.add_var( b, -1e29, 1e29 ); B.add_var( c, -1e28, 1e28 ); B.add_var( w, -mc::BASE_OPT::INF, mc::BASE_OPT::INF );
      B.set_obj( mc::BASE_OPT::MIN, x*u - sqr( x ) );
      B.add_ctr( mc::BASE_OPT::EQ, w - c*b*a );
      unsigned nadd = 0; double lb = -1e30; bool thrown = false;
      try{
        B.setup();
        B.relax_model();
        nadd = B.refine_polrelax();
        int const stat = B.relax_model();
        lb = ( stat == 0 || stat == 1 )? B.relax_solver()->get_objective_bound(): -1e30;
      }
      catch( ... ){ thrown = true; }
      CHECK( !thrown && nadd > 0 && std::fabs( lb + 12 ) < 1e-6,
             "variables left out of the relaxation get no breakpoint: " << nadd << " added, refined bound " << lb << " = f* = -12" );
    }
  }

  // Refinement of the polynomial relaxations (DRLQ, SCDRL, SCQ): the monomials are variables of the
  // polyhedral image that keep their identity from a relaxation to the next, so that they hold
  // breakpoints; the cuts in them are appended without an operation of the DAG, and they are
  // selected all the same. Without breakpoints on the monomials, the products of two monomials --
  // here x^2*y^2 -- keep their envelopes over the whole box and the bound does not move
  if( only.empty() || only == "DRL" || only == "REFINEPOL" ){
    std::cout << "\n=== REFINEMENT OF THE POLYNOMIAL RELAXATIONS" << std::endl;
    typedef mc::MINLPBND<I>::Options OPT;
    // minimum -1/2, on the circle x^2 + y^2 = 1
    double const fstar = -0.5, tol = 1e-5;
    auto build = []( TB& B, mc::FFGraph& DAG ){
      mc::FFVar x( &DAG ), y( &DAG );
      B.set_dag( &DAG ); B.add_var( x, -1.5, 2 ); B.add_var( y, -2, 1.5 );
      B.set_obj( mc::BASE_OPT::MIN, sqr(x)*sqr(y) - sqr(x) - sqr(y) + pow(x,4)/2. + pow(y,4)/2. );
    };
    // bound before and after nref refinements at the point of the relaxation; breakpoints of the first
    auto refined = [&]( OPT::RELAX const meth, int const vars, unsigned const nref, unsigned& n1, double& lb0, double& lb, bool& valid ){
      mc::FFGraph DAG; TB B; setopt( B );
      build( B, DAG );
      B.options.RELAXMETH = { meth }; B.options.BKPTVARS = vars; B.options.SCMODPROP = 4;
      B.setup();
      if( meth == OPT::DRLQ ){ B.propagate_bounds(); B.quadratize_polynomial_functions( false ); }
      int stat = B.relax_model();
      lb0 = lb = ( stat == 0 || stat == 1 )? B.relax_solver()->get_objective_bound(): -1e30;
      valid = ( lb0 <= fstar + tol );
      for( unsigned k=0; k<nref; ++k ){
        unsigned const n = B.refine_polrelax();
        if( !k ) n1 = n;
        stat = B.relax_model( nullptr, nullptr, nullptr, nullptr, 0, true, false );
        lb = ( stat == 0 || stat == 1 )? B.relax_solver()->get_objective_bound(): 1e30;
        valid = valid && lb <= fstar + tol;
      }
    };
    for( auto const& [name,meth] : std::vector<std::pair<std::string,OPT::RELAX>>{ { "DRLQ", OPT::DRLQ }, { "SCDRL", OPT::SCDRL }, { "SCQ", OPT::SCQ } } ){
      unsigned n1 = 0, m1 = 0; double lb0, lb, mlb0, mlb; bool valid, mvalid;
      refined( meth, OPT::ALLVARS, 4, n1, lb0, lb, valid );
      CHECK( n1 > 0 && valid && lb > lb0 + 0.2 * ( fstar - lb0 ),
             name << ": " << n1 << " breakpoints at the point of the relaxation, monomials included; bound " << lb0
             << " then " << lb << " after 4 refinements, <= f* = " << fstar );
      refined( meth, OPT::MODELVARS, 4, m1, mlb0, mlb, mvalid );
      if( meth == OPT::DRLQ )
        CHECK( m1 > 0 && m1 < n1 && mvalid && mlb <= lb + tol,
               name << " with BKPTVARS = MODELVARS: " << m1 << " breakpoints, on the model variables, which the monomials are in;"
               " bound " << mlb << " <= f*" );
      else
        CHECK( !m1 && mvalid && std::fabs( mlb - mlb0 ) <= tol,
               name << " with BKPTVARS = MODELVARS: no breakpoint, the monomials being in the scaled variables of the models;"
               " bound " << mlb << " unchanged" );
    }

    // The relaxation at a point (relax_eval) fixes the model variables there with these methods
    // too: its value is at most the function at the point, and above the bound of the relaxation
    // at a point away from the minimisers. The relaxations stay valid over the refinements: at the
    // points of a grid and at minimisers, after each of four refinements, DRLQ included -- whose
    // bound is not monotone here, the tangents of the squares moving with the breakpoints
    for( auto const& [name,meth] : std::vector<std::pair<std::string,OPT::RELAX>>{ { "DRLQ", OPT::DRLQ }, { "SCDRL", OPT::SCDRL }, { "SCQ", OPT::SCQ } } ){
      auto fct = []( double const x, double const y ){ return x*x*y*y - x*x - y*y + 0.5*x*x*x*x + 0.5*y*y*y*y; };
      std::vector<std::pair<double,double>> pts;
      for( int i=0; i<=4; i++ ) for( int j=0; j<=4; j++ ) pts.push_back( { -1.5 + 3.5*i/4., -2. + 3.5*j/4. } );
      for( int k=0; k<4; k++ ) pts.push_back( { std::cos( 0.3 + k*1.5 ), std::sin( 0.3 + k*1.5 ) } );
      unsigned nbad = 0, neval = 0; bool fixed = true; double lbfar = 0., lb0 = 0.;
      for( unsigned stage=0; stage<=4; ++stage ){
        mc::FFGraph DAG; TB B; setopt( B );
        build( B, DAG );
        B.options.RELAXMETH = { meth }; B.options.SCMODPROP = 4;
        B.setup();
        if( meth == OPT::DRLQ ){ B.propagate_bounds(); B.quadratize_polynomial_functions( false ); }
        int stat = B.relax_model();
        if( !stage ) lb0 = ( stat == 0 || stat == 1 )? B.relax_solver()->get_objective_bound(): -1e30;
        for( unsigned k=0; k<stage; ++k ){
          B.refine_polrelax();
          B.relax_model( nullptr, nullptr, nullptr, nullptr, 0, true, false );
        }
        for( auto const& [x,y] : pts ){
          double X[2] = { x, y };
          stat = B.relax_eval( X, nullptr, nullptr, nullptr, nullptr, 0, true, false );
          double const val = ( stat == 0 || stat == 1 )? B.relax_solver()->get_objective_bound(): 1e30;
          ++neval;
          if( val > fct( x, y ) + tol * ( 1. + std::fabs( fct( x, y ) ) ) ) ++nbad;
          if( !stage && x == 2. && y == 1.5 ){ lbfar = val; fixed = ( val > lb0 + 1. ); }
        }
      }
      CHECK( !nbad && fixed,
             name << ": relaxation at a point, over 4 refinements: at most the function in " << neval << " evaluations; "
             << lbfar << " at (2,1.5), where the function is " << fct( 2., 1.5 ) << " and the bound of the relaxation " << lb0 );
    }
  }

  // Cuts at the breakpoints added to those of the outer approximation of the univariate terms
  // (POLIMG.SANDWICH_ADDBKPT, the default): the relaxation only tightens from a refinement to the
  // next over the same box, whichever points the MIP solver returns. Without the option the cuts
  // at the breakpoints take the place of others, and the bound of a refinement can be lower than
  // the one before
  if( only.empty() || only == "DRL" || only == "REFINEPOL" ){
    std::cout << "\n=== REFINEMENT WITH THE CUTS AT BREAKPOINTS ADDED" << std::endl;
    typedef mc::MINLPBND<I>::Options OPT;
    double const fstar = -0.5;
    auto sequence = [&]( OPT::RELAX const meth, bool const addbkpt, size_t& ncut ){
      mc::FFGraph DAG; TB B; setopt( B );
      mc::FFVar x( &DAG ), y( &DAG );
      B.set_dag( &DAG ); B.add_var( x, -1.5, 2 ); B.add_var( y, -2, 1.5 );
      B.set_obj( mc::BASE_OPT::MIN, sqr(x)*sqr(y) - sqr(x) - sqr(y) + pow(x,4)/2. + pow(y,4)/2. );
      B.options.RELAXMETH = { meth }; B.options.SCMODPROP = 4;
      B.options.POLIMG.SANDWICH_ADDBKPT = addbkpt;
      B.setup();
      if( meth == OPT::DRLQ ){ B.propagate_bounds(); B.quadratize_polynomial_functions( false ); }
      std::vector<double> lb;
      int stat = B.relax_model();
      lb.push_back( ( stat == 0 || stat == 1 )? B.relax_solver()->get_objective_bound(): -1e30 );
      for( unsigned k=0; k<5; ++k ){
        B.refine_polrelax();
        stat = B.relax_model( nullptr, nullptr, nullptr, nullptr, 0, true, false );
        lb.push_back( ( stat == 0 || stat == 1 )? B.relax_solver()->get_objective_bound(): 1e30 );
      }
      ncut = B.relax_size().second;
      return lb;
    };
    CHECK( OPT().POLIMG.SANDWICH_ADDBKPT, "POLIMG.SANDWICH_ADDBKPT is on by default" );
    for( auto const& [name,meth] : std::vector<std::pair<std::string,OPT::RELAX>>{ { "DRL", OPT::DRL }, { "DRLQ", OPT::DRLQ }, { "SCQ", OPT::SCQ } } ){
      size_t nc0, nc1;
      auto const lb0 = sequence( meth, false, nc0 ), lb1 = sequence( meth, true, nc1 );
      bool monotone = true, valid = true; double drop0 = 0.;
      for( unsigned k=0; k<lb1.size(); ++k ){
        valid = valid && lb1[k] <= fstar + 1e-5 && lb0[k] <= fstar + 1e-5;
        if( k ) monotone = monotone && lb1[k] >= lb1[k-1] - 1e-3 * ( 1. + std::fabs( lb1[k-1] ) );
        if( k ) drop0 = std::max( drop0, lb0[k-1] - lb0[k] );
      }
      CHECK( monotone && valid && lb1.back() > lb1.front(),
             name << " with the cuts at breakpoints added: bound " << lb1.front() << " to " << lb1.back() << " over 5 refinements, never"
             " lower than the one before, " << nc1 << " cuts (without the option: " << lb0.front() << " to " << lb0.back() << ", "
             << nc0 << " cuts, largest fall " << drop0 << "); <= f* = " << fstar );
    }
  }

  // Monomials in the model variables themselves (monomial basis, no scaling) relaxed with the
  // Chebyshev-derived cuts: they are one with the factors of the model that DRL relaxes, so that the
  // two methods together are tighter than either.
  // In this release the monomial basis without scaling is refused (MINLPBND::refused_options): MC++
  // 5.2.1 converts a Chebyshev model in several variables to the model variables wrongly, which
  // MC++ 5.2.2 corrects. The comparison comes back with it; until then the refusal is checked
  if( only.empty() || only == "DRL" || only == "SHAREDMON" ){
    std::cout << "\n=== MONOMIALS SHARED WITH THE FACTORS OF THE MODEL" << std::endl;
    typedef mc::MINLPBND<I>::Options OPT;
    auto bound = [&]( std::set<OPT::RELAX> const& meths, size_t& ncut ){
      mc::FFGraph DAG; TB B; setopt( B );
      std::vector<mc::FFVar> X(4); for( auto& x: X ) x.set( &DAG );
      B.set_dag( &DAG ); B.set_var( 4, X.data(), -1, 2 );
      B.set_obj( mc::BASE_OPT::MIN, X[0]*X[1]*X[2]*X[3] - X[0] - X[2] );
      B.add_ctr( mc::BASE_OPT::LE, sqr(X[0])+sqr(X[1])+sqr(X[2])+sqr(X[3]) - 6 );
      B.add_ctr( mc::BASE_OPT::GE, X[0]*X[1]*X[3] + X[2] );
      B.options.RELAXMETH = meths; B.options.SCMODPROP = 3;
      B.options.SCPOLY.BASIS = B.options.SCPOLY.MONOM; B.options.SCPOLY.SCALE = false;
      B.setup();
      int const stat = B.relax_model();
      ncut = B.relax_size().second;
      return ( stat == 0 || stat == 1 )? B.relax_solver()->get_objective_bound(): -1e30;
    };
    size_t ncd;
    double const lbd = bound( { OPT::DRL }, ncd );
    std::string why;
    for( auto const& meths : { std::set<OPT::RELAX>{ OPT::SCDRL }, std::set<OPT::RELAX>{ OPT::DRL, OPT::SCDRL } } ){
      try{ size_t nc; bound( meths, nc ); why.clear(); break; }
      catch( mc::MINLPREF<I>::Exceptions& e ){ if( e.ierr() == mc::MINLPREF<I>::Exceptions::OPTION ) why = e.what(); else{ why.clear(); break; } }
    }
    CHECK( lbd > -1e30 && why.find( "SCPOLY.SCALE" ) != std::string::npos,
           "four-variable product, monomial basis without scaling: bound " << lbd << " with DRL (" << ncd
           << " cuts); refused with SCDRL, alone and with DRL, in this release" );
  }

  // Relaxations over successive subdomains with the same bounder, without reinitialisation as in
  // a branch-and-bound search: the bound in each subdomain is valid whatever came before. With the
  // Chebyshev-derived cuts on their own, the range of a function is not propagated in the
  // polyhedral image and was left from the previous subdomain (a bound of 3 in the second box,
  // above the minimum there), and the monomials of a model were expected to match those of the
  // previous ones: an exception when the range of a variable shrinks to a constant (fourth box),
  // and a monomial without its variable at first order, x0^2 on a symmetric range, expanded in
  // the DAG from an undefined variable (second box)
  if( only.empty() || only == "SUBDOMAINS" ){
    std::cout << "\n=== SUCCESSIVE SUBDOMAINS" << std::endl;
    typedef mc::MINLPBND<I>::Options OPT;
    std::vector<std::pair<std::string,std::set<OPT::RELAX>>> const meths =
      { { "DRL", { OPT::DRL } }, { "SCDRL", { OPT::SCDRL } }, { "SCQ", { OPT::SCQ } }, { "DRL+SCDRL", { OPT::DRL, OPT::SCDRL } } };
    std::vector<std::pair<std::string,std::vector<I>>> const boxes =
      { { "[1,2]^3",                       { I(1.,2.),          I(1.,2.),   I(1.,2.)   } },
        { "[-1,1]^3",                      { I(-1.,1.),         I(-1.,1.),  I(-1.,1.)  } },
        { "[-2,-1]x[0,2]x[-2,0]",          { I(-2.,-1.),        I(0.,2.),   I(-2.,0.)  } },
        { "[0.3,0.3+1e-14]x[-1,1]^2",      { I(0.3,0.3+1e-14),  I(-1.,1.),  I(-1.,1.)  } },
        { "[1,2]^3 again",                 { I(1.,2.),          I(1.,2.),   I(1.,2.)   } } };
    auto const obj = []( double const x0, double const x1, double const x2 ){ return x0*x0 + x1*x2 + x1; };
    auto const ctr = []( double const x0, double const x1, double const x2 ){ return x0*x1 - x2 + 0.5; };
    for( auto const& [tag,meth] : meths ){
      mc::FFGraph DAG; TB B; setopt( B );
      std::vector<mc::FFVar> X(3); for( auto& x: X ) x.set( &DAG );
      B.set_dag( &DAG ); B.set_var( 3, X.data(), -2, 2, 0 );
      B.set_obj( mc::BASE_OPT::MIN, sqr(X[0]) + X[1]*X[2] + X[1] );
      B.add_ctr( mc::BASE_OPT::GE, X[0]*X[1] - X[2] + 0.5 );
      B.options.RELAXMETH = meth; B.options.SCMODPROP = 2;
      try{
        B.setup();
        bool first = true;
        for( auto const& [name,box] : boxes ){
          // Minimum over the feasible points of a grid of the box
          double fs = 1e30; std::vector<double> xs( 3 );
          unsigned const NG = 60;
          for( unsigned i0=0; i0<=NG; ++i0 ) for( unsigned i1=0; i1<=NG; ++i1 ) for( unsigned i2=0; i2<=NG; ++i2 ){
            double const x0 = mc::Op<I>::l(box[0]) + i0*mc::Op<I>::diam(box[0])/NG,
                         x1 = mc::Op<I>::l(box[1]) + i1*mc::Op<I>::diam(box[1])/NG,
                         x2 = mc::Op<I>::l(box[2]) + i2*mc::Op<I>::diam(box[2])/NG;
            if( ctr( x0, x1, x2 ) < 0. || obj( x0, x1, x2 ) >= fs ) continue;
            fs = obj( x0, x1, x2 ); xs = { x0, x1, x2 };
          }
          int stat = -1; double lb = 1e30; std::string what;
          try{
            stat = B.relax_model( box.data(), nullptr, nullptr, nullptr, 0, true, first );
            if( stat==0 || stat==1 ) lb = B.relax_solver()->get_objective_bound();
          }
          catch( mc::MINLPREF<I>::Exceptions& e ){ what = std::string(", exception: ") + e.what(); }
          catch( ... ){ what = ", exception"; }
          std::ostringstream os; os << tag << ", " << name << ": bound " << lb << " <= minimum " << fs << what;
          CHECK( (stat==0||stat==1) && lb <= fs + 1e-6, os.str() );

          // Bound tightening with the minimum as incumbent value keeps the minimiser
          std::vector<I> red = box; unsigned nred = 0; bool keeps = false; what.clear();
          try{
            double const finc = fs + 1e-6;
            stat = B.reduce_bounds( nred, red.data(), nullptr, &finc, true, false );
            keeps = ( stat==0 || stat==1 );
            for( unsigned i=0; i<3 && keeps; ++i )
              keeps = ( mc::Op<I>::l(red[i]) <= xs[i] + 1e-6 && mc::Op<I>::u(red[i]) >= xs[i] - 1e-6 );
          }
          catch( mc::MINLPREF<I>::Exceptions& e ){ what = std::string(", exception: ") + e.what(); }
          catch( ... ){ what = ", exception"; }
          CHECK( keeps, tag+", "+name+": bound tightening with the incumbent value keeps the minimiser"+what );
          first = false;
        }
      }
      catch( mc::MINLPREF<I>::Exceptions& e ){ ++nfail; std::cout << "  FAIL exception " << e.what() << std::endl; }
      catch( mc::MIPSLV<I>::Exceptions& e ){ ++nfail; std::cout << "  FAIL exception " << e.what() << std::endl; }
      catch( ... ){ ++nfail; std::cout << "  FAIL unknown exception" << std::endl; }
    }
  }

  // Integer rounding in constraint propagation: x integer, 2.2 <= x <= 2.8 is infeasible
  {
    std::cout << "\n=== INTEGER ROUNDING" << std::endl;
    mc::FFGraph DAG; TB B; setopt( B );
    mc::FFVar x( &DAG ), y( &DAG );
    B.set_dag( &DAG ); B.add_var( x, 0, 5, 1 ); B.add_var( y, 0, 1, 0 );
    B.set_obj( mc::BASE_OPT::MIN, x+y );
    B.add_ctr( mc::BASE_OPT::GE, x-2.2 );
    B.add_ctr( mc::BASE_OPT::LE, x-2.8 );
    B.setup();
    bool feas = B.propagate_bounds();
    std::cout << "  x in " << B.variable_bounds()[0] << std::endl;
    CHECK( !feas, "integer domain [ceil(2.2),floor(2.8)] detected empty" );
  }

  // Option sets of the polynomial relaxations: POLY for the polynomial functions of the model
  // (quadratisation, DRLQ) and SCPOLY for the polynomial parts of the Chebyshev models (SCDRL, SCQ)
  // act apart; cuts of the quadratic forms with the products, the decomposition into squares, or
  // both (DCCUTS 0, 1, 2); a basis for the monomials of SCDRL (SCPOLY.BASIS) and one for the
  // quadratic forms of SCQ (SCPOLY.SQUAD.BASIS); products of SCDRL as chains or multilinear terms
  // (SCPOLY.PRODUCT)
  if( only.empty() || only == "POLYOPT" ){
    std::cout << "\n=== OPTION SETS OF THE POLYNOMIAL RELAXATIONS" << std::defaultfloat << std::setprecision(8) << std::endl;
    typedef mc::MINLPBND<I>::Options OPT;
    typedef OPT::SCPOLY_OPTIONS SCP;
    OPT const D;
    CHECK( D.POLY.SQUAD.BASIS == D.POLY.SQUAD.MONOM && !D.POLY.SQUADOPTIM && D.POLY.DCCUTS == 0 && D.POLY.PSDCUTS == 0
        && D.SCPOLY.BASIS == SCP::CHEB && D.SCPOLY.SQUAD.BASIS == D.SCPOLY.SQUAD.CHEB && D.SCPOLY.SCALE
        && D.SCPOLY.PRODUCT == SCP::BILINEAR && D.SCPOLY.DCCUTS == 0 && D.SCPOLY.PSDCUTS == 0,
           "defaults: POLY in the monomial basis; SCPOLY in the Chebyshev basis for SCDRL and for SCQ, products as chains; no DC or PSD cuts" );
    auto const& prob = *std::find_if( probs.begin(), probs.end(), []( Problem const& P ){ return P.name == "HS071"; } );
    double const tol = 1e-5 * std::max( 1., std::fabs( prob.fstar ) );
    // Relaxation of HS071 by a method with options set: proven bound, value reported by the solver,
    // number of cuts, whether the relaxation is feasible at x* with a value <= f*, and the bound
    // after nref refinements with breakpoints
    struct Res { double lb = -1e30, val = -1e30, lbref = -1e30; size_t ncut = 0; bool atx = false; };
    auto run = [&]( OPT::RELAX const meth, std::function<void(OPT&)> const& set, unsigned const nref=0 ){
      Res r;
      try{
        mc::FFGraph DAG; TB B; setopt( B );
        prob.build( B, DAG );
        B.options.RELAXMETH = { meth }; B.options.SCMODPROP = 3;
        set( B.options );
        B.setup();
        if( meth == OPT::DRLQ ){ B.propagate_bounds(); B.quadratize_polynomial_functions( false ); }
        int stat = B.relax_model();
        if( stat == 0 || stat == 1 ){ r.lb = B.relax_solver()->get_objective_bound(); r.val = B.relax_solver()->get_objective(); }
        r.ncut = B.relax_size().second;
        auto X = B.full_point( prob.xstar );
        stat = B.relax_eval( X.data() );
        r.atx = ( stat == 0 || stat == 1 ) && B.relax_solver()->get_objective_bound() <= prob.fstar + tol;
        if( nref ) B.relax_model();
        for( unsigned k=0; k<nref; ++k ){
          B.refine_polrelax();
          stat = B.relax_model( nullptr, nullptr, nullptr, nullptr, 0, true, false );
          r.lbref = ( stat == 0 || stat == 1 )? B.relax_solver()->get_objective_bound(): 1e30;
        }
      }
      catch( mc::MINLPREF<I>::Exceptions& e ){ std::cout << "  exception " << e.what() << std::endl; }
      catch( mc::MIPSLV<I>::Exceptions& e ){ std::cout << "  exception " << e.what() << std::endl; }
      catch( ... ){ std::cout << "  unknown exception" << std::endl; }
      return r;
    };
    auto same  = [&]( Res const& a, Res const& b ){ return a.ncut == b.ncut && std::fabs( a.val - b.val ) <= tol; };
    auto valid = [&]( Res const& a ){ return a.lb > -1e29 && a.lb <= prob.fstar + tol && a.atx; };
    auto none  = []( OPT& ){};

    // POLY and SCPOLY apart
    Res const q0 = run( OPT::DRLQ, none ), q1 = run( OPT::DRLQ, []( OPT& O ){ O.POLY.DCCUTS = 1; } ),
              qs = run( OPT::DRLQ, []( OPT& O ){ O.SCPOLY.DCCUTS = 1; O.SCPOLY.PSDCUTS = 2; } );
    Res const s0 = run( OPT::SCQ, none ), s1 = run( OPT::SCQ, []( OPT& O ){ O.SCPOLY.DCCUTS = 1; } ),
              sp = run( OPT::SCQ, []( OPT& O ){ O.POLY.DCCUTS = 1; O.POLY.PSDCUTS = 2; } );
    CHECK( valid( q0 ) && valid( q1 ) && valid( s0 ) && valid( s1 ) && q1.ncut > q0.ncut && same( qs, q0 ) && s1.ncut > s0.ncut && same( sp, s0 ),
           "HS071: POLY.DCCUTS acts on DRLQ (" << q0.ncut << " cuts, " << q1.ncut << " with DC cuts) and not on SCQ; SCPOLY.DCCUTS acts on SCQ ("
           << s0.ncut << " cuts, " << s1.ncut << " with DC cuts) and not on DRLQ" );

    // Products and decomposition into squares together
    Res const q2 = run( OPT::DRLQ, []( OPT& O ){ O.POLY.DCCUTS = 2; } ), s2 = run( OPT::SCQ, []( OPT& O ){ O.SCPOLY.DCCUTS = 2; } );
    CHECK( valid( q2 ) && valid( s2 ) && q2.ncut > q1.ncut && s2.ncut > s1.ncut
        && q2.val >= std::max( q0.val, q1.val ) - tol && s2.val >= std::max( s0.val, s1.val ) - tol,
           "HS071, DCCUTS = 2 (products and squares): " << q2.ncut << " cuts with DRLQ, " << s2.ncut << " with SCQ; values " << q2.val << " and "
           << s2.val << " not below those of 0 and 1; bounds <= f* = " << prob.fstar << ", relaxations feasible at x*" );

    // One basis for the monomials of SCDRL, one for the quadratic forms of SCQ
    Res const d0 = run( OPT::SCDRL, none ), dm = run( OPT::SCDRL, []( OPT& O ){ O.SCPOLY.BASIS = SCP::MONOM; } ),
              dq = run( OPT::SCDRL, []( OPT& O ){ O.SCPOLY.SQUAD.BASIS = O.SCPOLY.SQUAD.MONOM; } );
    Res const sm = run( OPT::SCQ, []( OPT& O ){ O.SCPOLY.SQUAD.BASIS = O.SCPOLY.SQUAD.MONOM; } ),
              sb = run( OPT::SCQ, []( OPT& O ){ O.SCPOLY.BASIS = SCP::MONOM; } );
    CHECK( valid( d0 ) && valid( dm ) && valid( sm ) && dm.ncut != d0.ncut && same( dq, d0 ) && sm.ncut != s0.ncut && same( sb, s0 ),
           "HS071: SCPOLY.BASIS is the basis of SCDRL (" << d0.ncut << " cuts in the Chebyshev basis, " << dm.ncut
           << " in the monomial basis) and SCPOLY.SQUAD.BASIS that of SCQ (" << s0.ncut << " and " << sm.ncut << "), apart" );

    // Products of SCDRL: chains (default) or multilinear terms; SCQ has no such products
    auto multi = []( OPT& O ){ O.SCPOLY.PRODUCT = SCP::MULTILINEAR; };
    Res const dml = run( OPT::SCDRL, multi ), sml = run( OPT::SCQ, multi );
    Res const dmm = run( OPT::SCDRL, []( OPT& O ){ O.SCPOLY.PRODUCT = SCP::MULTILINEAR; O.SCPOLY.BASIS = SCP::MONOM; } );
    CHECK( valid( dml ) && valid( dmm ) && d0.ncut < dml.ncut && d0.val >= dml.val - tol && same( sml, s0 ),
           "HS071, SCDRL: " << d0.ncut << " cuts with the products as chains, " << dml.ncut << " as multilinear terms (" << dmm.ncut
           << " in the scaled monomial basis); value " << d0.val << " not below " << dml.val << "; SCQ unchanged" );
    // Refinement: the partial products of the chains take breakpoints, a multilinear term does not
    auto ord4 = []( OPT& O ){ O.SCMODPROP = 4; };
    Res const dcr = run( OPT::SCDRL, ord4, 4 ), dmr = run( OPT::SCDRL, []( OPT& O ){ O.SCMODPROP = 4; O.SCPOLY.PRODUCT = SCP::MULTILINEAR; }, 4 );
    CHECK( valid( dcr ) && valid( dmr ) && dcr.lbref <= prob.fstar + tol && dmr.lbref <= prob.fstar + tol && dcr.lbref > dcr.lb + tol,
           "HS071, SCDRL at order 4 with 4 refinements: bound " << dcr.lb << " to " << dcr.lbref << " with chains (" << dmr.lb << " to "
           << dmr.lbref << " with multilinear terms); <= f* = " << prob.fstar );
  }

  // Quadratic forms of the polynomial functions in the Chebyshev basis (POLY.SQUAD.BASIS = CHEB, in
  // the model variables): DRLQ takes their monomials in the basis that the forms were computed in.
  // It read them as powers, giving the variable of T_k(x) the range of x^k: the bound of QLIN was
  // -1.5625 for f* = -2. Also with the quadratisation in the model, relaxed by DRL, which was valid
  if( only.empty() || only == "POLYOPT" ){
    std::cout << "\n=== BASIS OF THE QUADRATIC FORMS OF THE POLYNOMIAL FUNCTIONS" << std::defaultfloat << std::setprecision(8) << std::endl;
    typedef mc::MINLPBND<I>::Options OPT;
    struct Res { double lb = 1e30; size_t ncut = 0; bool ok = false; };
    // route 0: forms kept, DRLQ; 1: lifting, forms in the model, DRLQ; 2: forms in the model, DRL.
    // The basis of the options is set to <a>after</a> once the forms are computed, if not negative
    auto run = [&]( Problem const& prob, int const route, int const basis, int const after ){
      Res r;
      try{
        mc::FFGraph DAG; TB B; setopt( B );
        prob.build( B, DAG );
        B.options.RELAXMETH = { route == 2? OPT::DRL: OPT::DRLQ }; B.options.POLY.SQUAD.BASIS = basis;
        B.setup(); B.propagate_bounds();
        if( route == 1 ){ B.lift_polynomial_subexpressions( true ); B.flatten_linear_functions( true ); }
        B.quadratize_polynomial_functions( route > 0 );
        if( after >= 0 ) B.options.POLY.SQUAD.BASIS = after;
        double const tol = 1e-5 * std::max( 1., std::fabs( prob.fstar ) );
        int stat = B.relax_model();
        if( stat == 0 || stat == 1 ) r.lb = B.relax_solver()->get_objective_bound();
        r.ncut = B.relax_size().second;
        r.ok = ( stat == 0 || stat == 1 ) && r.lb <= prob.fstar + tol;
        if( r.ok && prob.check_at ){
          auto X = B.full_point( prob.xstar );
          stat = B.relax_eval( X.data() );
          r.ok = ( stat == 0 || stat == 1 ) && B.relax_solver()->get_objective_bound() <= prob.fstar + tol;
        }
      }
      catch( mc::MINLPREF<I>::Exceptions& e ){ std::cout << "  exception " << e.what() << std::endl; }
      catch( mc::MIPSLV<I>::Exceptions& e ){ std::cout << "  exception " << e.what() << std::endl; }
      catch( ... ){ std::cout << "  unknown exception" << std::endl; }
      return r;
    };
    int const MONOM = mc::SQuad<>::Options::MONOM, CHEB = mc::SQuad<>::Options::CHEB;
    for( auto const& prob : probs ){
      Res const r0 = run( prob, 0, CHEB, -1 ), r1 = run( prob, 1, CHEB, -1 ), r2 = run( prob, 2, CHEB, -1 );
      CHECK( r0.ok && r1.ok && r2.ok,
             prob.name << " in the Chebyshev basis: bounds " << r0.lb << " (DRLQ), " << r1.lb << " (lifting, DRLQ), " << r2.lb
             << " (forms in the model, DRL) <= f* = " << prob.fstar << ( prob.check_at? ", relaxations feasible at x*": "" ) );
    }
    // The forms keep the basis that they were computed in, whatever the option becomes afterwards
    auto const& qlin = *std::find_if( probs.begin(), probs.end(), []( Problem const& P ){ return P.name == "QLIN"; } );
    Res const c = run( qlin, 0, CHEB, -1 ), c2m = run( qlin, 0, CHEB, MONOM ), m = run( qlin, 0, MONOM, -1 ), m2c = run( qlin, 0, MONOM, CHEB );
    CHECK( c.ok && c2m.ok && m.ok && m2c.ok && std::fabs( c2m.lb - c.lb ) <= 1e-9 && c2m.ncut == c.ncut
        && std::fabs( m2c.lb - m.lb ) <= 1e-9 && m2c.ncut == m.ncut && c.ncut != m.ncut,
           "QLIN, DRLQ: " << c.ncut << " cuts with the forms computed in the Chebyshev basis, " << m.ncut << " in the monomial basis, whichever"
           " basis the option is set to afterwards" );
  }

  // Multilinear terms of the Chebyshev models in four and five variables, at an order that keeps
  // them: with SCPOLY.PRODUCT = MULTILINEAR their envelopes over the scaled variables are those of
  // the product operation of the polyhedral image, whose cuts were not valid for an even number of
  // factors from four on. The minimum of -x0*x1*x2*x3 on [-1,1]^4 with x0+x1+x2+x3 >= 3.6 is -1 at
  // (1,1,1,1), where the cuts left -0.896 at best; likewise with five variables and the minimum at
  // the same vertex. Also with the products as chains (the default)
  {
    typedef mc::MINLPBND<I>::Options OPT;
    typedef OPT::SCPOLY_OPTIONS SCP;
    std::cout << "\n=== Multilinear terms of the Chebyshev models" << std::endl;
    for( unsigned n : { 4u, 5u } )
      for( auto const& meth : { std::set<OPT::RELAX>{ OPT::SCDRL }, std::set<OPT::RELAX>{ OPT::DRL, OPT::SCDRL },
                                std::set<OPT::RELAX>{ OPT::SCQ } } )
       for( auto const product : { SCP::MULTILINEAR, SCP::BILINEAR } ){
        if( meth.count( OPT::SCQ ) && product == SCP::BILINEAR ) continue; // no such products in SCQ
        mc::FFGraph DAG; TB B; setopt( B );
        std::vector<mc::FFVar> X(n); for( auto& x: X ) x.set( &DAG );
        B.set_dag( &DAG ); B.set_var( n, X.data(), -1, 1 );
        mc::FFVar prod = X[0], sum = X[0];
        for( unsigned i=1; i<n; i++ ){ prod *= X[i]; sum += X[i]; }
        B.set_obj( mc::BASE_OPT::MIN, -prod );
        B.add_ctr( mc::BASE_OPT::GE, sum - ( n - 0.4 ) );
        B.options.RELAXMETH = meth; B.options.SCMODPROP = n; B.options.SCPOLY.PRODUCT = product;
        B.setup();
        std::string const tag = std::to_string( n ) + " variables, " + ( meth.count( OPT::SCQ )? "SCQ": meth.size() > 1? "DRL+SCDRL": "SCDRL" )
                              + ( meth.count( OPT::SCQ )? "": product == SCP::BILINEAR? ", chains": ", multilinear terms" );
        relax( B, tag, -1. );
      }
  }

  // Violation scores at the point of the relaxation. min x*y + z s.t. x = y on [-1,1]^3: the
  // McCormick relaxation of x*y is smallest, -1, at x = y = 0, where x*y = 0: violation 1, shared
  // between x and y; z is in no nonlinear operation. With x and y wider at the root than at the node,
  // their shares follow their relative widths. With x*y lifted, the violation of the lifted variable
  // goes to x and y through its expression. min 3*x + x*x on [-1,1] has no violation: the minimum of
  // its relaxation is at the bound x = -1, where the square is exact. With x*y + z and x + 2*z as the
  // two results of an external operation (mc::FFDAGEXT, McCormick cuts at the mid-point), the first
  // result is -2 in the relaxation, where x*y + z is -1, and the second, linear, is not violated: the
  // violation goes to x and y, on which the first result depends nonlinearly, and not to z
  {
    std::cout << "\n=== Violation scores" << std::endl;
    auto build = []( TB& B, mc::FFGraph& DAG, std::vector<mc::FFVar>& X ){
      X.resize( 3 ); for( auto& x: X ) x.set( &DAG );
      B.set_dag( &DAG ); B.set_var( 3, X.data(), -1, 1 );
      B.set_obj( mc::BASE_OPT::MIN, X[0]*X[1] + X[2] );
      B.add_ctr( mc::BASE_OPT::EQ, X[0] - X[1] );
    };
    for( unsigned lift : { 0u, 1u } ){
      mc::FFGraph DAG; TB B; setopt( B ); std::vector<mc::FFVar> X;
      build( B, DAG, X );
      B.setup();
      if( lift ){ B.propagate_bounds(); B.lift_polynomial_subexpressions( true ); B.flatten_linear_functions( true ); }
      std::string const tag = lift? "x*y lifted": "x*y";
      std::map<unsigned,double> sc;
      bool const none = !B.violation_scores( sc );
      int const stat = B.relax_model();
      double const lb = ( stat==0 || stat==1 )? B.relax_solver()->get_objective_bound(): 1e30;
      bool const ok = B.violation_scores( sc );
      CHECK( none && ( stat==0 || stat==1 ) && std::fabs( lb + 2. ) < 1e-6 && ok && sc.size() == 2 && sc.count( 0 ) && sc.count( 1 )
          && std::fabs( sc[0] - 1. ) < 1e-9 && std::fabs( sc[1] - 1. ) < 1e-9,
             tag << ": no score before a relaxation; relaxation bound " << lb << ", scores of x and y equal to 1, none for z ("
             << sc.size() << " scores)" );
      I const Xroot[3] = { I(-2.,2.), I(-1.,1.), I(-1.,1.) };
      bool ok2 = B.violation_scores( sc, Xroot, true );
      CHECK( ok2 && sc.size() == 2 && std::fabs( sc[0] - 0.5 ) < 1e-9 && std::fabs( sc[1] - 1. ) < 1e-9,
             tag << ", x twice as wide at the root: score of x half that of y (" << sc[0] << ", " << sc[1] << ")" );
      ok2 = B.violation_scores( sc, Xroot, false );
      CHECK( ok2 && sc.size() == 2 && std::fabs( sc[0] - 1. ) < 1e-9 && std::fabs( sc[1] - 1. ) < 1e-9,
             tag << ", shares in equal parts: scores of x and y equal" );
    }
    {
      mc::FFGraph DAG; TB B; setopt( B ); std::vector<mc::FFVar> X(1); X[0].set( &DAG );
      B.set_dag( &DAG ); B.set_var( 1, X.data(), -1, 1 );
      B.set_obj( mc::BASE_OPT::MIN, 3.*X[0] + X[0]*X[0] );
      B.setup();
      int const stat = B.relax_model();
      std::map<unsigned,double> sc;
      CHECK( ( stat==0 || stat==1 ) && !B.violation_scores( sc ) && sc.empty(),
             "min 3x + x^2: no violation at the point of the relaxation, no score" );
    }
    {
      mc::FFGraph DAG; TB B; setopt( B );
      std::vector<mc::FFVar> X( 3 ); for( auto& x: X ) x.set( &DAG );
      mc::DAGEXT<I> EXT( &DAG, X, { X[0]*X[1] + X[2], X[0] + 2.*X[2] } );
      mc::FFDAGEXT<I> Op;
      std::vector<mc::FFVar> F = Op( X, &EXT );
      B.set_dag( &DAG ); B.set_var( 3, X.data(), -1, 1 );
      B.set_obj( mc::BASE_OPT::MIN, F[0] ); B.add_ctr( mc::BASE_OPT::GE, F[1] + 4. );
      B.setup();
      int const stat = B.relax_model();
      double const lb = ( stat==0 || stat==1 )? B.relax_solver()->get_objective_bound(): 1e30;
      std::map<unsigned,double> sc;
      bool const ok = B.violation_scores( sc );
      CHECK( B.contains_dagext() && ( stat==0 || stat==1 ) && std::fabs( lb + 2. ) < 1e-6 && ok && sc.size() == 2 && sc.count( 0 ) && sc.count( 1 )
          && std::fabs( sc[0] - 1. ) < 1e-9 && std::fabs( sc[1] - 1. ) < 1e-9,
             "x*y + z and x + 2z as the results of an external operation: relaxation bound " << lb
             << ", scores of x and y equal to 1, none for z (" << sc.size() << " scores)" );
      I const Xroot[3] = { I(-2.,2.), I(-1.,1.), I(-1.,1.) };
      bool const ok2 = B.violation_scores( sc, Xroot, true );
      CHECK( ok2 && sc.size() == 2 && std::fabs( sc[0] - 0.5 ) < 1e-9 && std::fabs( sc[1] - 1. ) < 1e-9,
             "external operation, x twice as wide at the root: score of x half that of y (" << sc[0] << ", " << sc[1] << ")" );
    }
  }

  // Variables in no nonlinear operation, and those of them that no constraint ties to a variable in a
  // nonlinear operation: min -x8*x9 + 0.5*b + 0.3*c s.t. x2+...+x9 = 10 + 2*b, x2 + x3 >= 1 - c. All
  // but x8 and x9 are in no nonlinear operation; the first constraint ties b and x2 to x7 to x8 and
  // x9, and c is in the second only, with variables in no nonlinear operation
  {
    std::cout << "\n=== Linear and untied variables" << std::endl;
    mc::FFGraph DAG; TB B; setopt( B );
    std::vector<mc::FFVar> X( 10 ); for( auto& x : X ) x.set( &DAG );
    B.set_dag( &DAG ); B.add_var( X[0], 0., 1., 1 ); B.add_var( X[1], 0., 1., 1 );
    for( unsigned i=2; i<10; i++ ) B.add_var( X[i], 0., 10. );
    B.set_obj( mc::BASE_OPT::MIN, -X[8]*X[9] + 0.5*X[0] + 0.3*X[1] );
    mc::FFVar S = X[2]; for( unsigned i=3; i<10; i++ ) S += X[i];
    B.add_ctr( mc::BASE_OPT::EQ, S - 10. - 2.*X[0] );
    B.add_ctr( mc::BASE_OPT::GE, X[2] + X[3] + X[1] - 1. );
    B.setup();
    std::set<unsigned> const lin = B.linear_variables(), untied = B.untied_linear_variables();
    CHECK( lin == std::set<unsigned>( { 0, 1, 2, 3, 4, 5, 6, 7 } ) && untied == std::set<unsigned>( { 1 } ),
           "variables in no nonlinear operation: b, c, x2 to x7; untied: c only (" << lin.size() << " and " << untied.size() << ")" );
  }

  std::cout << "\n" << nok << " ok, " << nfail << " failed" << std::endl;
  return nfail? 1: 0;
}
