// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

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

#if defined( CANON__USE_SNOPT )
 #include "nlpslv_snopt.hpp"
 typedef mc::NLPSLV_SNOPT NLP;
#elif defined( CANON__USE_IPOPT )
 #include "nlpslv_ipopt.hpp"
 typedef mc::NLPSLV_IPOPT NLP;
#endif

#if !defined(CANON__USE_SNOPT) && !defined(CANON__USE_IPOPT)
  #error "Define at least one of CANON__USE_SNOPT / CANON__USE_IPOPT"
#endif

int main()
{
  try{
    NLP Model;
    //std::string gamsfile( "ann_compressor_tanh.gms"); 
    //std::string gamsfile( "ann_compressor_tanh.mod"); 
    //std::string gamsfile( "ann_cumene_tanh.gms"); 
    std::string gamsfile( "ann_cumene_tanh.nl"); 

    if( !Model.read( gamsfile, false, true ) ){
      std::cerr << "# Exit: Error reading GAMS file " << gamsfile << std::endl;
      return -1;
    }

    // Set optimization options
#if defined( CANON__USE_SNOPT )
    Model.options.DISPLEVEL  = 1;
#elif defined( CANON__USE_IPOPT )
    Model.options.DISPLEVEL  = 5;
#endif
    Model.options.MAXTHREAD  = 0;
    Model.options.GRADMETH   = Model.options.FSYM; //FAD;
    Model.options.MAXITER    = 500;
    Model.options.FEASTOL    = 1e-8;
    Model.options.OPTIMTOL   = 1e-8;
    Model.options.GRADCHECK  = true;

    // Solve optimization model
    Model.setup();
    Model.solve();// 512 );

    std::cout << "NLP LOCAL SOLUTION:\n" << Model.solution();
    std::cout << "FEASIBLE:   " << Model.is_feasible( 1e-7 )   << std::endl;
    std::cout << "STATIONARY: " << Model.is_stationary( 1e-7 ) << std::endl;
  }

  catch( mc::FFBase::Exceptions &eObj ){
    std::cerr << "Error " << eObj.ierr()
              << " in factorable function manipulation:" << std::endl
              << eObj.what() << std::endl
              << "Aborts." << std::endl;
    return eObj.ierr();
  }

  catch( NLP::Exceptions &eObj ){
    std::cerr << "Error " << eObj.ierr()
              << " in NLP solver:" << std::endl
              << eObj.what() << std::endl
              << "Aborts." << std::endl;
    return eObj.ierr();
  }

  return 0;
}

