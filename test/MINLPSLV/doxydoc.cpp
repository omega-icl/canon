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
  
int
main
()
{
  mc::FFGraph DAG;
  size_t const NP = 2;
  std::vector<mc::FFVar> P(NP);
  for( auto& Pi : P ) Pi.set( &DAG );
  const unsigned NC = 1;
  std::vector<mc::FFVar> C(NC);
  for( auto& Ci : C ) Ci.set( &DAG );
/*
  mc::NLPSLV_SNOPT NLP;
  NLP.set_dag( &DAG );
  NLP.add_var( P[0], 1, 20, 0 );
  NLP.add_var( P[1], 1, 20, 1 );
  NLP.set_obj( mc::BASE_OPT::MIN, -6*P[0]-P[1] );
  NLP.add_ctr( mc::BASE_OPT::LE, 0.3*pow(P[0]-8,2)+0.04*pow(P[1]-6,4)+0.1*exp(2*P[0])/pow(P[1],4)-56 );
  NLP.add_ctr( mc::BASE_OPT::LE, 1/P[0]+1/P[1]-sqrt(P[0])*sqrt(P[1])+4 );
  NLP.add_ctr( mc::BASE_OPT::LE, 2*P[0]-5*P[1]+1 );

  NLP.options.DISPLEVEL               = 1;
  NLP.setup();
  NLP.solve();
*/
  mc::MINLPSLV<I> MINLP;
  MINLP.set_dag( &DAG );
  MINLP.add_var( P[0], 1, 20, 0 );
  MINLP.add_var( P[1], 1, 20, 1 );
  MINLP.add_par( C[0] );
  MINLP.set_obj( mc::BASE_OPT::MIN, -6*P[0]-P[1] );
  MINLP.add_ctr( mc::BASE_OPT::LE, 0.3*pow(P[0]-C[0],2)+0.04*pow(P[1]-6,4)+0.1*exp(2*P[0])/pow(P[1],4)-56 );
//  MINLP.add_ctr( mc::BASE_OPT::LE, 0.3*pow(P[0]-8,2)+0.04*pow(P[1]-6,4)+0.1*exp(2*P[0])/pow(P[1],4)-56 );
  MINLP.add_ctr( mc::BASE_OPT::LE, 1/P[0]+1/P[1]-sqrt(P[0])*sqrt(P[1])+4 );
  MINLP.add_ctr( mc::BASE_OPT::LE, 2*P[0]-5*P[1]+1 );

  MINLP.options.LINMETH                 = mc::MINLPSLV<I>::Options::CVX;
  MINLP.options.CVRTOL                  =
  MINLP.options.CVATOL                  = 1e-5;
  MINLP.options.DISPLEVEL               = 1;
//  MINLP.options.FEASPUMP                = true;
//  MINLP.options.INCCUT                  = true;
  MINLP.options.MSLOC                   = 4;
  MINLP.options.NLPSLV.DISPLEVEL        = 0;
  MINLP.options.NLPSLV.GRADCHECK        = false;
  MINLP.options.NLPSLV.MAXTHREAD        = 0;
  MINLP.options.MIPSLV.DISPLEVEL        = 0;

  std::cout << MINLP;

  MINLP.setup();
  double dC = 8.;
  MINLP.optimize( nullptr, nullptr, &dC, nearest );
/*
  for( double dC=6.; dC<10.; dC+=1. ){
    MINLP.optimize( nullptr, nullptr, &dC, nearest );
    std::cout << "MINLP LOCAL SOLUTION:\n" << MINLP.get_incumbent();
    //MINLP.stats.display();
  }
*/
  return 0;
}
