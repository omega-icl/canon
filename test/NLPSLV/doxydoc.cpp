// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#ifdef CANON__USE_SNOPT
  #include "nlpslv_snopt.hpp"
#elif  CANON__USE_IPOPT
  #include "nlpslv_ipopt.hpp"
#endif

#if !defined(CANON__USE_SNOPT) && !defined(CANON__USE_IPOPT)
  #error "Define at least one of CANON__USE_SNOPT / CANON__USE_IPOPT"
#endif

int main()
{
  mc::FFGraph DAG;
  const unsigned NP = 2; mc::FFVar P[NP];
  for( unsigned i=0; i<NP; i++ ) P[i].set( &DAG );

#ifdef CANON__USE_SNOPT
  mc::NLPSLV_SNOPT NLP;
  NLP.options.DISPLEVEL = 1;
  NLP.options.FEASTOL   = 1e-8;
  NLP.options.OPTIMTOL  = 1e-8;
  NLP.options.GRADMETH  = mc::NLPSLV_SNOPT::Options::FAD;//FSYM;
#elif CANON__USE_IPOPT
  mc::NLPSLV_IPOPT NLP;
  NLP.options.DISPLEVEL = 5;
  NLP.options.FEASTOL   = 1e-8;
  NLP.options.OPTIMTOL  = 1e-8;
  NLP.options.GRADMETH  = mc::NLPSLV_IPOPT::Options::FAD;//FSYM;
  NLP.options.HESSMETH  = mc::NLPSLV_IPOPT::Options::LBFGS;//EXACT;
#endif

  NLP.set_dag( &DAG );                       // DAG
  NLP.add_var( P[0], 0, 6 );
  NLP.add_var( P[1], 0, 4 );
  NLP.set_obj( mc::BASE_OPT::MAX, P[0]+P[1] );   // objective
  NLP.add_ctr( mc::BASE_OPT::LE, P[0]*P[1]-4. ); // constraints
  NLP.setup();

  double p0[NP] = { 5., 1. };
  NLP.solve( p0 );
  std::cout << NLP.solution();

  return 0;
}
