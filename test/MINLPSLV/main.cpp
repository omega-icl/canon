// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#include <fstream>
#include <iomanip>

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
 
void
nearest
( unsigned const n, unsigned const* typ, double* val )
{
  for( unsigned i=0; i<n; ++i ){
    if( !typ[i] ) continue;
    val[i] = round( val[i] );
  }
}

////////////////////////////////////////////////////////////////////////
int main
( int argc, char** argv )
{
  // Local optimization
  mc::MINLPSLV<I> MINLP;
  MINLP.options.DISPLEVEL               = 1;
  MINLP.options.MAXITER                 = 20;
  MINLP.options.MSLOC                   = 8;
  MINLP.options.NLPSLV.DISPLEVEL        = 0;
  MINLP.options.NLPSLV.MAXITER          = 500;
  //MINLP.options.NLPSLV.FEASTOL          = 1e-7;
  //MINLP.options.NLPSLV.OPTIMTOL         = 1e-7;
  //MINLP.options.NLPSLV.GRADMETH         = NLP::Options::FSYM;
  //MINLP.options.NLPSLV.GRADCHECK        = false;
  MINLP.options.NLPSLV.MAXTHREAD        = 0;
  MINLP.options.MIPSLV.DISPLEVEL        = 0;
  MINLP.options.MIPSLV.THREADS          = 0;
  //MINLP.options.MIPSLV.OUTPUTFILE       = "main.lp";

  // Check if user provided a filename argument
  if( argc > 1 ){
    try{
      std::string filename = argv[1];
      std::cout << "Attempting to read: " << filename << std::endl;
      MINLP.read( filename );
      std::cout << "\n--- Model Loaded Successfully ---" << std::endl;
    }
    catch( mc::MINLPSLV<I>::Exceptions& e ){
      std::cerr << "Error " << e.ierr() << " in mc::MINLPSLV:" << std::endl
                << e.what() << std::endl;
      std::cerr << "Failed to read the model." << std::endl;
      return 1;
    }

    std::cout << MINLP;

    // Setup and solve model
    MINLP.setup();
    MINLP.optimize();
    //MINLP.optimize( nullptr, nullptr, nullptr, nearest );
    MINLP.stats.display();
  }

  // Otherwise define default model
  else{
    mc::FFGraph DAG;
    const unsigned NP = 2; mc::FFVar P[NP];
    for( unsigned i=0; i<NP; i++ ) P[i].set( &DAG );

    MINLP.set_dag( &DAG );
    MINLP.add_var( P[0], 1, 20, 0 );
    MINLP.add_var( P[1], 1, 20, 1 );
    MINLP.set_obj( mc::BASE_OPT::MAX, 6*P[0]+P[1] );
    //MINLP.set_obj( mc::BASE_OPT::MIN, -6*P[0]-P[1] );
    MINLP.add_ctr( mc::BASE_OPT::LE, 0.3*pow(P[0]-8,2)+0.04*pow(P[1]-6,4)+0.1*exp(2*P[0])/pow(P[1],4)-56 );
    MINLP.add_ctr( mc::BASE_OPT::LE, 1/P[0]+1/P[1]-sqrt(P[0])*sqrt(P[1])+4 );
    MINLP.add_ctr( mc::BASE_OPT::LE, 2*P[0]-5*P[1]+1 );

    std::cout << MINLP;

    // Setup and solve model
    MINLP.setup();
    MINLP.optimize();
    //MINLP.optimize( nullptr, nullptr, nullptr, nearest );
    MINLP.stats.display();
  }
  
  return 0;
}
