#define TEST_SHEKEL	// <-- select test function here
////////////////////////////////////////////////////////////////////////

#undef MC__MINLPBND_DEBUG_DRL
#undef MC__MINLPBND_SHOW_REDUC
#undef MC__MINLGO_DEBUG_SBB 

#if defined( MC__USE_PROFIL )
 #include "mcprofil.hpp"
 typedef INTERVAL I;
#elif defined( MC__USE_FILIB )
 #include "mcfilib.hpp"
 typedef filib::interval<double,filib::native_switched,filib::i_mode_extended> I;
#elif defined( MC__USE_BOOST )
 #include "mcboost.hpp"
 typedef boost::numeric::interval_lib::save_state<boost::numeric::interval_lib::rounded_transc_opp<double>> T_boost_round;
 typedef boost::numeric::interval_lib::checking_base<double> T_boost_check;
 typedef boost::numeric::interval_lib::policies<T_boost_round,T_boost_check> T_boost_policy;
 typedef boost::numeric::interval<double,T_boost_policy> I;
#else
 #include "interval.hpp"
 typedef mc::Interval I;
#endif

#include "ffdagext.hpp"

#if defined( MC__USE_GUROBI )
 #include "mipslv_gurobi.hpp"
 typedef mc::MIPSLV_GUROBI<I> MIP;
#elif defined( MC__USE_CPLEX )
 #include "mipslv_cplex.hpp"
 typedef mc::MIPSLV_CPLEX<I> MIP;
#endif

#if defined( MC__USE_SNOPT )
 #include "nlpslv_snopt.hpp"
 typedef mc::NLPSLV_SNOPT NLP;
#elif defined( MC__USE_IPOPT )
 #include "nlpslv_ipopt.hpp"
 typedef mc::NLPSLV_IPOPT NLP;
#endif

#include "minlgo.hpp"
typedef mc::MINLGO<I,NLP,MIP> MINLGO;

////////////////////////////////////////////////////////////////////////

#if defined( TEST_EXP )
unsigned const NX = 4;
const double XL[4] = { -2, -1, -2, -1 };	// <-- X range lower bound
const double XU[4] = {  1,  2,  1,  2 };	// <-- X range upper bound
const double XREF[4] = { -0.5, 0.5, -0.5, 0.5 };		// <-- X reference point

mc::FFVar extFunc
( mc::FFGraph* DAG, std::vector<mc::FFVar> const& x )
{
  mc::FFVar w = x[0],
            z = x[0]*(exp(x[0])-exp(-x[0]));
  for( unsigned i=1; i<NX; ++i ){
    w *= x[i];
    if( i%2 ) z -= x[i]*(exp(x[i])-exp(-x[i]));
    else      z += x[i]*(exp(x[i])-exp(-x[i]));
  }
  return w*z;
}

#elif defined( TEST_SHEKEL )
unsigned const NX = 6;
unsigned const M  = 10;

const double B[10]    = {0.1, 0.2, 0.2, 0.4, 0.4, 0.6, 0.3, 0.7, 0.5, 0.5};
const double C[6][10] = {{4.0, 1.0, 8.0, 6.0, 3.0, 2.0, 5.0, 8.0, 6.0, 7.0},
                         {4.0, 1.0, 8.0, 6.0, 7.0, 9.0, 3.0, 1.0, 2.0, 3.6},
                         {4.0, 1.0, 8.0, 6.0, 3.0, 2.0, 5.0, 8.0, 6.0, 7.0},
                         {4.0, 1.0, 8.0, 6.0, 7.0, 9.0, 3.0, 1.0, 2.0, 3.6},
                         {4.0, 1.0, 8.0, 6.0, 3.0, 2.0, 5.0, 8.0, 6.0, 7.0},
                         {4.0, 1.0, 8.0, 6.0, 7.0, 9.0, 3.0, 1.0, 2.0, 3.6}};

const double XL[6] = {  0,  0,  0,  0,  0,  0 };	// <-- X range lower bound
const double XU[6] = { 10, 10, 10, 10, 10, 10 };	// <-- X range upper bound
const double XREF[6] = { 4, 4, 4, 4, 4, 4 };		// <-- X reference point

mc::FFVar extFunc
( mc::FFGraph* DAG, std::vector<mc::FFVar> const& x )
{
  mc::FFVar z = 0.;
  for( unsigned i=0; i<M; ++i ){
    mc::FFVar w = 0.;
    for( unsigned j=0; j<NX; ++j )
      w += pow(x[j]-C[j][i],2);
    z += 1./(w+B[i]);
  }
  return z;
}

#elif defined( TEST_PEAK )
unsigned const NX = 2;
const double XL[2] = { -3, -3 };	// <-- X range lower bound
const double XU[2] = {  3,  3 };	// <-- X range upper bound
const double XREF[2] = { 0, 0 };	// <-- X reference point
mc::FFVar extFunc
( mc::FFGraph* DAG, std::vector<mc::FFVar> const& x )
{
  return 3.*pow(1-x[0],2)*exp(-pow(x[0],2)-pow(x[1]+1,2))
        -10.*(x[0]/5.-pow(x[0],3)-pow(x[1],5))*exp(-pow(x[0],2)-pow(x[1],2))
        -(1./3.)*exp(-pow(x[0]+1,2)-pow(x[1],2));
}

#endif

///////////////////////////////////////////////////////////////////////////////

int main()
{
  try{
    // Create DAG
    mc::FFGraph DAG;
    DAG.options.MAXTHREAD = 0;
    std::vector<mc::FFVar> X = DAG.add_vars( NX, "X" );

    // Create external operation
    mc::FFDAGEXT<I> OpF;
    OpF.options.RELAX  = { OpF.options.PWLS };//AUX };//PWCS };//MC };//INT };
    OpF.options.PWCDIV = 32;
    OpF.options.PWCREL = 0;
    OpF.options.PWCSUP.USE_SHADOW = 1;
    OpF.options.PWCSHADOW = 1;
    OpF.options.PWLINI = 8;
    OpF.options.PWLMAX = 0;
    OpF.options.PWLREL = 1;
    OpF.options.PWLSUP.MAX_SUBDIV = 32;
    OpF.options.PWLSUP.USE_SHADOW = 1;
    OpF.options.PWLSUP.USE_CVXCC  = 1;
    OpF.options.PWLSUP.USE_ENDRAY = 0;
    OpF.options.PWLSHADOW = 1;

    std::vector<mc::FFVar> F{ extFunc( &DAG, X ) };
    mc::DAGEXT<I> DAGF( &DAG, X, F );
    std::vector<mc::FFVar> Y{ OpF( 0, X, &DAGF ) };

    auto SgY = DAG.subgraph( Y );
    DAG.output( SgY, " OF Y" );
    auto StrY = mc::FFExpr::subgraph( &DAG, SgY );
    std::cout << "Y: " << StrY[0] << std::endl;

    MINLGO Model;
    Model.set_dag( &DAG );
    Model.add_var( NX, X.data(), XL, XU );
    Model.set_obj( mc::BASE_OPT::MAX, Y[0] );
    //Model.set_obj( mc::BASE_OPT::MAX, F[0] );

    // Set optimization options
    //Model.options.GAMSEXPORT                  = "test_EXTERN.gms";
    //Model.options.PRESOLVE                    = 0;
    Model.options.STRATEGY                    = Model.options.SBB;
    Model.options.DISPLEVEL                   = 1;
    Model.options.CVATOL                      = 1e-4;
    Model.options.CVRTOL                      = 1e-4;
    Model.options.MAXITER                     = 0;
    Model.options.TIMELIMIT                   = 600;
    Model.options.MINLPBND.RELAXMETH          = { Model.options.MINLPBND.DRL };
    Model.options.MINLPBND.OBBTMAX            = 10;
    //Model.options.MINLPBND.POLIMG.BREAKPOINT_TYPE = Model.options.MINLPBND.POLIMG.CONT;//BIN;//SOS2;
    //Model.options.MINLPBND.POLIMG.BREAKPOINT_RTOL =
    //Model.options.MINLPBND.POLIMG.BREAKPOINT_ATOL = 0e0;
    Model.options.MINLPBND.POLIMG.AGGREG_LQ    = 1;
    //Model.options.MINLPBND.MIPSLV.CONTRELAX   = true;
    Model.options.MINLPBND.MIPSLV.FEASTOL     = 1e-7;
    Model.options.MINLPBND.MIPSLV.OPTIMTOL    = 1e-7;
    Model.options.MINLPBND.MIPSLV.DUALRED     = 0;
    Model.options.MINLPBND.MIPSLV.DISPLEVEL   = 0;
    Model.options.MINLPBND.MIPSLV.OUTPUTFILE  = "";//"test_EXTERN.lp";
    Model.options.MINLPPRE                    = Model.options.MINLPBND;
    Model.options.MINLPSLV.NLPSLV.DISPLEVEL   = 0;
    Model.options.MINLPSLV.NLPSLV.GRADMETH    = Model.options.MINLPSLV.NLPSLV.FSYM; //FAD;

    // Solve optimization model
    Model.setup();
    Model.presolve();
    //Model.GAMSexport();
    Model.optimize();
    Model.stats.display();

    return 0;
  }

  catch( mc::FFBase::Exceptions &eObj ){
    std::cerr << "Error " << eObj.ierr()
              << " in factorable function manipulation:" << std::endl
              << eObj.what() << std::endl
              << "Aborts." << std::endl;
    return eObj.ierr();
  }

  catch( MINLGO::Exceptions &eObj ){
    std::cerr << "Error " << eObj.ierr()
              << " in MINLGO solver:" << std::endl
              << eObj.what() << std::endl
              << "Aborts." << std::endl;
    return eObj.ierr();
  }

  return 0;
}

