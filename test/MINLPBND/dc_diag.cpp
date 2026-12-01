// Diagnostic for EX6_1_4, QUAD(false)+DRLQ with and without DC cuts (check_MINLPBND):
// for each variant and each safe-bound mode, the status, the solver's optimal value, the bound
// returned, whether it is proven and the correction made to it, the size of the relaxation, and
// the widest ranges of its variables. The models are written to ex614_<variant>_<mode>.lp.
// Usage: dc_diag [GUROBI|CPLEX|HIGHS]; with GUROBI, the environment variables GRB_METHOD (LP
// method), GRB_SCALE (ScaleFlag) and GRB_NUMERIC (NumericFocus) set these Gurobi parameters.
// Build in test/MINLPBND: make -f dc_diag.mk dc_diag
#include <cstring>
#include <cstdlib>
#include <iomanip>
#include <algorithm>
#include "mcboost.hpp"
typedef boost::numeric::interval_lib::save_state<boost::numeric::interval_lib::rounded_transc_opp<double>> T_boost_round;
typedef boost::numeric::interval_lib::checking_base<double> T_boost_check;
typedef boost::numeric::interval_lib::policies<T_boost_round,T_boost_check> T_boost_policy;
typedef boost::numeric::interval<double,T_boost_policy> I;
#include "minlpbnd.hpp"

struct TB : public mc::MINLPBND<I>
{
  std::pair<size_t,size_t> relax_size() const { return { _POLenv.Aux().size(), _POLenv.Cuts().size() }; }
  // widest ranges among the variables and auxiliaries of the image
  std::vector<std::pair<double,std::string>> widest( size_t n ) const {
    std::vector<std::pair<double,std::string>> w;
    for( auto const& [id,pv] : _POLenv.Vars() ) w.push_back( { mc::Op<I>::diam( pv->range() ), pv->name() } );
    for( auto const* pa : _POLenv.Aux() ) w.push_back( { mc::Op<I>::diam( pa->range() ), pa->name() } );
    std::sort( w.rbegin(), w.rend() ); if( w.size() > n ) w.resize( n ); return w;
  }
  // smallest and largest nonzero coefficients in the cuts
  std::pair<double,double> coef_range() const {
    double lo = 1e300, hi = 0.;
    for( auto const& c : _POLenv.Cuts() ) for( unsigned k=0; k<c->nvar(); ++k ){
      double a = std::fabs( c->coef()[k] ); if( a == 0. ) continue; lo = std::min( lo, a ); hi = std::max( hi, a ); }
    return { lo, hi };
  }
};

int main( int argc, char** argv )
{
  auto solver = mc::MIPSLV<I>::Options().SOLVER;
  if( argc > 1 && !std::strcmp( argv[1], "GUROBI" ) ) solver = mc::MIPSLV<I>::GUROBI;
  if( argc > 1 && !std::strcmp( argv[1], "CPLEX"  ) ) solver = mc::MIPSLV<I>::CPLEX;
  if( argc > 1 && !std::strcmp( argv[1], "HIGHS"  ) ) solver = mc::MIPSLV<I>::HIGHS;
  struct V { const char* name; bool dc; double tol; };
  const V variants[] = { { "nodc", false, -1. }, { "dc_default", true, -1. }, { "dc_tol0", true, 0. },
                         { "dc_tol1e-3", true, 1e-3 }, { "dc_tol0.3", true, 0.3 }, { "dc_tol2", true, 2. } };
  const std::pair<const char*, mc::MIPSLV<I>::SAFE_TYPE> modes[] = { { "SAFELP", mc::MIPSLV<I>::SAFELP }, { "NOSAFE", mc::MIPSLV<I>::NOSAFE } };
  std::cout << std::setprecision(10);
  for( auto const& [mname, mode] : modes )
    for( auto const& v : variants ){
      mc::FFGraph DAG; TB B;
      B.options.DISPLEVEL = 0; B.options.MIPSLV.DISPLEVEL = 0;
      B.options.MIPSLV.SOLVER = solver; B.options.MIPSLV.SAFEBND = mode;
      B.options.MIPSLV.OUTPUTFILE = std::string("ex614_") + v.name + "_" + mname + ".lp";
#ifdef CANON__USE_GUROBI
      if( std::getenv("GRB_METHOD") ) B.options.MIPSLV.GUROBI.ALGO = std::atoi( std::getenv("GRB_METHOD") );
      if( std::getenv("GRB_SCALE") ) B.options.MIPSLV.GUROBI.SCALEFLAG = std::atoi( std::getenv("GRB_SCALE") );
      if( std::getenv("GRB_NUMERIC") ) B.options.MIPSLV.GUROBI.NUMERICFOCUS = std::atoi( std::getenv("GRB_NUMERIC") );
#endif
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
      B.options.DCQUADCUTS = v.dc;
      if( v.tol >= 0. ) B.options.DCQUADTOL = v.tol;
      B.options.RELAXMETH = { mc::MINLPBND<I>::Options::DRLQ };
      B.setup(); B.propagate_bounds(); B.quadratize_polynomial_functions( false );
      int const stat = B.relax_model();
      auto const* S = B.relax_solver();
      auto const [naux, ncut] = B.relax_size();
      auto const [clo, chi] = B.coef_range();
      std::cout << mname << " " << std::left << std::setw(11) << v.name << std::right << " status " << stat;
      if( stat == 0 || stat == 1 )
        std::cout << "  value " << S->get_objective() << "  bound " << S->get_objective_bound()
                  << "  proven " << S->bound_proven() << "  correction " << S->bound_correction();
      std::cout << "  aux " << naux << " cuts " << ncut << "  |coef| in [" << std::setprecision(3) << clo << "," << chi << "]  widest:";
      for( auto const& [w,n] : B.widest( 4 ) ) std::cout << " " << n << ":" << w;
      std::cout << std::setprecision(10) << std::endl;
    }
  return 0;
}
