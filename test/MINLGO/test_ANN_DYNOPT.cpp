// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#define NS 4       // <-- select here number of stages
#define CACB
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

#include "ann.hpp"
#include "ffdagext.hpp"
#include "minlpbnd.hpp"

#include "minlgo.hpp"
typedef mc::MINLGO<I> MINLGO;

///////////////////////////////////////////////////////////////////////////////

int main()
{
  try{
    // Create ANN
    mc::ANN<I> NNCA, NNCB;
    NNCA.options.EVALTORCH = NNCB.options.EVALTORCH = false;
    NNCA.options.RELU2ABS  = NNCB.options.RELU2ABS  = false;
    switch( NS ){
      case 4: 
        if( !NNCA.read_data( "denbigh_cA_NS4_tanh_log_4_40.pt", false )
         || !NNCB.read_data( "denbigh_cB_NS4_tanh_log_4_40.pt", false ) )
          return -1;
        break;
      default:
        return -2;
    }
    
    // Create DAG
    mc::FFGraph DAG;
    DAG.options.MAXTHREAD = 1;
    std::vector<mc::FFVar> T = DAG.add_vars( NS, "T" );
    double const TL = 298e0, TU = 398e0;
    std::vector<double> T0( NS, 323e0 );

    mc::FFDAGEXT<I> OpNN;
    //OpNN.options.RELAX     = { OpNN.options.AUX };
    //OpNN.options.RELAX     = { OpNN.options.MC };
    //OpNN.options.RELAX     = { OpNN.options.SB };
    //OpNN.options.RELAX     = { OpNN.options.SCM, OpNN.options.MC };//, OpNN.options.AUX };
    OpNN.options.RELAX     = { OpNN.options.PWCS, OpNN.options.AUX };
    //OpNN.options.RELAX     = { OpNN.options.PWLS };//, OpNN.options.AUX };
    OpNN.options.SCMODORD  = 4;
    OpNN.options.SCBERNORD = 0;
    OpNN.options.PWCDIV    = 16;
    //OpNN.options.PWCREL    = 0;
    OpNN.options.PWCSLOPE  = 1;
    mc::PWCU::options.SLOPEUSE = 2;
    OpNN.options.PWCSUP.USE_SHADOW = 1;
    OpNN.options.PWCSHADOW = 0;
    OpNN.options.PWLINI    = 8;
    OpNN.options.PWLMAX    = 0;
    //OpNN.options.PWLREL    = 0;
    OpNN.options.PWLSUP.MAX_SUBDIV = OpNN.options.PWLINI;
    OpNN.options.PWLSUP.USE_ENDRAY = 1;
    OpNN.options.PWLSUP.USE_CVXCCV = 1;
    OpNN.options.PWLSUP.USE_SHADOW = 1;
    OpNN.options.PWLSHADOW = 0;

    mc::FFANN<I> OpNNCA, OpNNCB;
    OpNNCA.options = OpNNCB.options = OpNN.options;
#if defined( CACB )
    std::vector<mc::FFVar> NN = { OpNNCA( 0, T, &NNCA, OpNNCA.COPY ), OpNNCB( 0, T, &NNCB, OpNNCB.COPY ) };
#else
    std::vector<mc::FFVar> NN = { OpNNCB( 0, T, &NNCB, OpNNCB.COPY ) };
#endif
    mc::DAGEXT<I> DAGNN( &DAG, T, NN );
    std::vector<mc::FFVar> FNN = OpNN( T, &DAGNN );

    auto SgNN  = DAG.subgraph( FNN );
    auto StrNN = mc::FFExpr::subgraph( &DAG, SgNN );
    for( unsigned i=0; i<FNN.size(); ++i )
      std::cout << "FNN[" << i << "]: " << StrNN[i] << std::endl;

    MINLGO Model;
    Model.set_dag( &DAG );
    Model.add_var( T, TL, TU );
#if defined( CACB )
    Model.set_obj( mc::BASE_OPT::MAX, FNN[1] );
    Model.add_ctr( mc::BASE_OPT::LE,  FNN[0] - std::log(2e-1) );
#else
    Model.set_obj( mc::BASE_OPT::MAX, FNN[0] );
#endif
    // Set optimization options
    Model.options.reset( Model.options.FSBB ); //NCVX );//
    Model.options.SBBDISPFREQ                 = 5;//0;
    Model.options.SBBTHREADS                  = 12;
    //Model.options.GAMSEXPORT                  = "test_DYNOPT2.gms";
    //Model.options.PRESOLVE                    = 0;
    //Model.options.STRATEGY                    = Model.options.FSBB;
    Model.options.DISPLEVEL                   = 1;
    Model.options.CVATOL                      = 1e-8;
    Model.options.CVRTOL                      = 1e-4;
    Model.options.MAXITER                     = 0;
    Model.options.TIMELIMIT                   = 36000;
    Model.options.MINLPBND.RELAXMETH          = { Model.options.MINLPBND.DRL };
    //Model.options.MINLPBND.OBBTMAX            = 0;
    //Model.options.MINLPPRE.OBBTMAX            = 0;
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
    //Model.options.MINLPBND.MIPSLV.THREADS     = 1;
    //Model.options.MINLPBND.MIPSLV.DISPLEVEL   = 0;
    //Model.options.MINLPBND.MIPSLV.OUTPUTFILE  = "";//"test_DYNOPT2.lp";
    //Model.options.MINLPPRE                    = Model.options.MINLPBND;
    Model.options.MINLPSLV.NLPSLV.DISPLEVEL   = 0;
    Model.options.MINLPSLV.NLPSLV.MAXTHREAD   = 1;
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

