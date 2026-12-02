// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

//#define PEAK_RELU_40L4       // <-- select test function here
#define PEAK_TANH_40L4       // <-- select test function here
//#define PEAK_RELU_20L2       // <-- select test function here
//#define PEAK_TANH_20L2       // <-- select test function here
//#define YANLIN_TANH_20L2
//#define YANLIN_TANH_48L4
////////////////////////////////////////////////////////////////////////

#undef CANON__MINLPBND_DEBUG_DRL
#undef CANON__MINLPBND_SHOW_REDUC
#undef CANON__MINLGO_DEBUG_SBB 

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

#include "ann.hpp"
#include "minlpbnd.hpp"

// The NLP and MIP solvers are selected at run time, among those compiled in
#include "minlgo.hpp"
typedef mc::MINLGO<I> MINLGO;

////////////////////////////////////////////////////////////////////////

#if defined( TEST_RELU )
size_t const NX = 2;
const double XL[2] = { -2, -2 };	// <-- X range lower bound
const double XU[2] = {  2,  2 };	// <-- X range upper bound
std::vector<std::vector<std::vector<double>>> const MLPCOEF =
{ { { 0.0, 0.2, 0.3 },
    { -3.0, 0.5, -0.2 },
    { 0.0, 0.2, -0.4 },
    { 0.0, -0.5, 0.0 }           },
  { { 0.0, 1.0, -1.0, 1.0, 1.0 } } };

#elif defined( PEAK_RELU_30L1 )
size_t const NX = 2;
const double XL[2] = { -3, -3 };	// <-- X range lower bound
const double XU[2] = {  3,  3 };	// <-- X range upper bound
#include "peak_ReLU_30L1.hpp"

#elif defined( PEAK_RELU_40L4 )
size_t const NX = 2;
const double XL[2] = { -3, -3 };	// <-- X range lower bound
const double XU[2] = {  3,  3 };	// <-- X range upper bound
//#include "peak_ReLU_40L4.hpp"

#elif defined( PEAK_TANH_40L4 )
size_t const NX = 2;
const double XL[2] = { -3, -3 };	// <-- X range lower bound
const double XU[2] = {  3,  3 };	// <-- X range upper bound
//const double XL[2] = { -3.0000000000000000e+00, -1.3861563968163035e+00 };	// <-- X range lower bound
//const double XU[2] = {  6.8698504831477392e-01,  3.0000000000000000e+00 };	// <-- X range upper bound
//#include "peak_ReLU_40L4.hpp"

#elif defined( YANLIN_TANH_20L2 )
size_t const NX = 2;
const double XL[2] = { -1, -1 };	// <-- X range lower bound
const double XU[2] = {  1,  1 };	// <-- X range upper bound
#include "Yanlin_Tanh_20L2.hpp"

#elif defined( YANLIN_TANH_48L4 )
size_t const NX = 2;
const double XL[2] = { -1, -1 };	// <-- X range lower bound
const double XU[2] = {  1,  1 };	// <-- X range upper bound
#include "Yanlin_Tanh_48L4.hpp"

#elif defined( PEAK_TANH_20L2 )
size_t const NX = 2;
const double XL[2] = { -3, -3 };	// <-- X range lower bound
const double XU[2] = {  3,  3 };	// <-- X range upper bound

#elif defined( PEAK_RELU_20L2 )
size_t const NX = 2;
const double XL[2] = { -3, -3 };	// <-- X range lower bound
const double XU[2] = {  3,  3 };	// <-- X range upper bound
#endif


///////////////////////////////////////////////////////////////////////////////

int main()
{
  try{
    // Create ANN
    mc::ANN<I> NN;
    NN.options.EVALTORCH = false;
    NN.options.RELU2ABS  = false;
#if defined( PEAK_RELU_20L2 )
    if( !NN.read_data( "peak_ReLU_20L2.pt" ) )//, true ) )
      return -1;
#elif defined( PEAK_RELU_40L4 )
    if( !NN.read_data( "peak_ReLU_40L4.pt" ) )//, true ) )
      return -1;
#elif defined( PEAK_TANH_20L2 )
    if( !NN.read_data( "peak_Tanh_20L2.pt" ) )//, true ) )
      return -1;
#elif defined( PEAK_TANH_40L4 )
    if( !NN.read_data( "peak_Tanh_40L4.pt" ) )//, true ) )
      return -1;
#elif defined( YANLIN_TANH_20L2 ) || defined( YANLIN_TANH_48L4 )
    unsigned l=0;
    for( auto const& layer : MLPCOEF )
      NN.append_data( layer, (++l)<MLPCOEF.size()? NN.TANH: NN.LINEAR );
#else
    unsigned l=0;
    for( auto const& layer : MLPCOEF )
      NN.append_data( layer, (++l)<MLPCOEF.size()? NN.RELU: NN.LINEAR );
#endif

    // Create DAG
    mc::FFGraph DAG;
    DAG.options.MAXTHREAD = 0;
    std::vector<mc::FFVar> X = DAG.add_vars( NX, "X" );
    
    mc::FFANN<I> OpNN;
    //OpNN.options.RELAX     = { OpNN.options.AUX };
    OpNN.options.RELAX     = { OpNN.options.MC };
    //OpNN.options.RELAX     = { OpNN.options.SB };
    //OpNN.options.RELAX     = { OpNN.options.SCM };
    //OpNN.options.RELAX     = { OpNN.options.PWCS };
    //OpNN.options.RELAX     = { OpNN.options.PWLS };//, OpNN.options.AUX };
    OpNN.options.SCMODORD  = 4;
    OpNN.options.SCBERNORD = 0;
    //std::cout << "PWC Subdivision?"; std::cin >> OpNN.options.PWCDIV;
    OpNN.options.PWCDIV    = 8;
    //OpNN.options.PWCREL    = 0;
    OpNN.options.PWCSLOPE  = 1;
    mc::PWCU::options.SLOPEUSE = 2;
    OpNN.options.PWCSUP.USE_SHADOW = 1;
    OpNN.options.PWCSHADOW = 1;
    std::cout << "PWL Ini/Max Subdivision?"; std::cin >> OpNN.options.PWLINI;
    //OpNN.options.PWLINI    = 4;//12;//1;
    OpNN.options.PWLMAX    = 0;
    //OpNN.options.PWLREL    = 0;
    //std::cout << "PWL Max Subdivision?"; std::cin >> OpNN.options.PWLSUP.MAX_SUBDIV;
    OpNN.options.PWLSUP.MAX_SUBDIV = OpNN.options.PWLINI;
    OpNN.options.PWLSUP.USE_ENDRAY = 1;
    OpNN.options.PWLSUP.USE_CVXCCV = 1;
    OpNN.options.PWLSUP.USE_SHADOW = 1;
    OpNN.options.PWLSHADOW = 0;
    mc::PWLU::options.REDUCEMETH = 0;
    //mc::PWLU::options.BKPTATOL   =
    //mc::PWLU::options.BKPTRTOL   = 1e6*DBL_EPSILON;

    std::vector<mc::FFVar> Y{ OpNN( 0, X, &NN, OpNN.COPY ) };

    auto SgY = DAG.subgraph( Y );
    auto StrY = mc::FFExpr::subgraph( &DAG, SgY );
    std::cout << "Y: " << StrY[0] << std::endl;

    MINLGO Model;
    Model.set_dag( &DAG );
    Model.add_var( NX, X.data(), XL, XU );
    Model.set_obj( mc::BASE_OPT::MIN, Y[0] );
    //Model.set_obj( mc::BASE_OPT::MAX, Y[0] );

    // Set optimization options
    Model.options.reset( Model.options.FSBB );
    //Model.options.GAMSEXPORT                  = "test_ANN.gms";
    //Model.options.PRESOLVE                    = 0;
    //Model.options.STRATEGY                    = Model.options.FSBB;
    Model.options.DISPLEVEL                   = 1;
    Model.options.CVATOL                      = 1e-8;
    Model.options.CVRTOL                      = 1e-4;
    //Model.options.MAXITER                     = 0;
    Model.options.TIMELIMIT                   = 36000;
    //Model.options.MINLPBND.RELAXMETH          = { Model.options.MINLPBND.DRL };
    //Model.options.MINLPBND.OBBTMAX            = 5;
    //Model.options.MINLPBND.POLIMG.BREAKPOINT_TYPE = Model.options.MINLPBND.POLIMG.BIN;//CONT;//SOS2;
    //Model.options.MINLPBND.POLIMG.ALLOW_NLIN = { mc::FFOp::TANH };
    //Model.options.MINLPBND.POLIMG.ALLOW_DISJ = { mc::FFOp::FABS, mc::FFOp::FSTEP, mc::FFOp::MINF, mc::FFOp::MAXF };
    //Model.options.MINLPBND.POLIMG.BREAKPOINT_RTOL =
    //Model.options.MINLPBND.POLIMG.BREAKPOINT_ATOL = 0e0;
    //Model.options.MINLPBND.POLIMG.AGGREG_LQ    = 1;
    //Model.options.MINLPBND.MIPSLV.CONTRELAX   = true;
    //Model.options.MINLPBND.MIPSLV.FEASTOL     = 1e-7;
    //Model.options.MINLPBND.MIPSLV.OPTIMTOL    = 1e-7;
    //Model.options.MINLPBND.MIPSLV.DUALRED     = 0;
    //Model.options.MINLPBND.MIPSLV.DISPLEVEL   = 1;
    //Model.options.MINLPBND.MIPSLV.OUTPUTFILE  = "test_ANN.lp";
    //Model.options.MINLPPRE                    = Model.options.MINLPBND;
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

