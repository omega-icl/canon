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

#ifdef CANON__USE_SNOPT
  #include "nlpslv_snopt.hpp"
#elif  CANON__USE_IPOPT
  #include "nlpslv_ipopt.hpp"
#endif

#if !defined(CANON__USE_SNOPT) && !defined(CANON__USE_IPOPT)
  #error "Define at least one of CANON__USE_SNOPT / CANON__USE_IPOPT"
#endif

#if !defined(MC__USE_TORCH)
  #error "Define MC__USE_TORCH"
#endif

#include "ffmlp.hpp"

template <class T>
T PEAK
( T const& x, T const& y )
{
  return 3*pow(1-x,2)*exp(-pow(x,2)-pow(y+1,2))-10*(x/5-pow(x,3)-pow(y,5))*exp(-pow(x,2)-pow(y,2))-(1/3)*exp(-pow(x+1,2)-pow(y,2));
}

double const XL = -3., XU = 3.;
size_t const NX = 2;

////////////////////////////////////////////////////////////////////////
int main()
////////////////////////////////////////////////////////////////////////
{
  // Create ANN
  mc::MLP<I> f;
  //f.read_data( "peak_tanh4_L40_50000.pt", true );
  f.read_data( "peak_relu4_L40_50000.pt", true );
  //f.read_data( "peak_relu2_L20_20000.pt", true );

  // Create DAG
  mc::FFGraph dag;
  std::vector<mc::FFVar> X( NX );
  for( unsigned int i=0; i<NX; i++ ) X[i].set( &dag );
  mc::FFMLP<I> MLP;
  mc::FFVar F = MLP( 0, NX, X.data(), &f );
  //mc::FFVar F = PEAK( X[0], X[1] );
  auto GF = dag.subgraph( 1, &F );
  std::cout << dag;

  // Local optimization
#ifdef CANON__USE_SNOPT
  mc::NLPSLV_SNOPT NLP;
  NLP.options.DISPLEVEL = 0;
  NLP.options.MAXITER   = 200;
  NLP.options.FEASTOL   = 1e-8;
  NLP.options.OPTIMTOL  = 1e-8;
  NLP.options.GRADMETH  = mc::NLPSLV_SNOPT::Options::FAD;
  NLP.options.GRADCHECK = true;
  NLP.options.MAXTHREAD = 0;
#elif  CANON__USE_IPOPT
  mc::NLPSLV_IPOPT NLP;
  NLP.options.DISPLEVEL = 0;
  NLP.options.MAXITER   = 100;
  NLP.options.FEASTOL   = 1e-8;
  NLP.options.OPTIMTOL  = 1e-8;
  NLP.options.GRADMETH  = mc::NLPSLV_IPOPT::Options::BAD;//BSYM;
  NLP.options.HESSMETH  = mc::NLPSLV_IPOPT::Options::EXACT;//LBFGS;//
  NLP.options.GRADCHECK = true;
  NLP.options.MAXTHREAD = 0;
#endif

  NLP.set_dag( &dag );  // DAG
  NLP.set_var( X, XL, XU, 0 ); // decision variables
  NLP.set_obj( mc::BASE_OPT::MIN, F ); // objective
  NLP.setup();

  double X0[NX] = { 0., 0. };
  //NLP.solve( X0 );
  NLP.solve( 256 );
  std::cout << "NLP LOCAL SOLUTION:\n" << NLP.solution();
  std::cout << "FEASIBLE:   " << NLP.is_feasible( 1e-7 )   << std::endl;
  std::cout << "STATIONARY: " << NLP.is_stationary( 1e-7 ) << std::endl;

  return 0;
}
