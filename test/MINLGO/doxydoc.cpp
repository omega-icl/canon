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

#include "minlgo.hpp"

int main()
{
  mc::FFGraph DAG;
  const unsigned NP = 4; mc::FFVar P[NP];
  for( unsigned i=0; i<NP; i++ ) P[i].set( &DAG );

  mc::MINLGO MINLP;
  typedef mc::MINLGO<I>::Options OPT;

  MINLP.set_dag( &DAG );  // DAG
  MINLP.set_var( NP, P, 1, 5, 0 ); // decision variables
  MINLP.set_obj( mc::BASE_OPT::MIN, (P[0]*P[3])*(P[0]+P[1]+P[2])+P[2] ); // objective
  MINLP.add_ctr( mc::BASE_OPT::GE,  (P[0]*P[3])*P[1]*P[2]-25 );          // constraints
  MINLP.add_ctr( mc::BASE_OPT::EQ,  sqr(P[0])+sqr(P[1])+sqr(P[2])+sqr(P[3])-40 );

  // The MIP and NLP solvers are selected at run time among those compiled in, e.g.
  //   MINLP.options.set_mip_solver( mc::MINLGO<>::MIP::HIGHS );
  //   MINLP.options.set_nlp_solver( mc::MINLGO<>::NLP::IPOPT );
  // after the options are reset to those of a strategy: the defaults are the first compiled in
  std::cout << MINLP;

  // With default options (strategy FSBB): spatial branch-and-bound, with any MIP solver -- the run shown in the
  // documentation of mc::MINLGO
  MINLP.options.MINLPBND.MIPSLV.DISPLEVEL   = 0;
  MINLP.setup();
  MINLP.presolve();
  MINLP.optimize();
  MINLP.stats.display();

  // Strategy NCVX: quadratisation and MIQCQP solution, which needs GUROBI
  MINLP.options.reset( OPT::NCVX );
  if( MINLP.options.MINLPBND.MIPSLV.SOLVER == mc::MINLGO<>::MIP::GUROBI ){
    //MINLP.options.GAMSEXPORT                  = "doxydoc.gms";
    MINLP.options.MINLPBND.MIPSLV.DISPLEVEL   = 0;
    MINLP.setup();
    MINLP.presolve();
    //MINLP.GAMSexport();
    MINLP.optimize();
    MINLP.stats.display();
  }

  // Strategy PWREF: hierarchy of piecewise-linear relaxations and MIP solutions
  MINLP.options.reset( OPT::PWREF );
  MINLP.setup();
  MINLP.presolve();
  MINLP.optimize();
  MINLP.stats.display();

  // Strategy FSBB again, with more rounds of optimization-based bound tightening
  MINLP.options.reset( OPT::FSBB );
  MINLP.options.MINLPBND.OBBTMAX            = 5;
  MINLP.setup();
  MINLP.presolve();
  MINLP.optimize();
  MINLP.stats.display();

  return 0;
}
