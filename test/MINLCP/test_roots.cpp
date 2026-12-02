// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Example of mc::MINLCP: all the solutions of a system of nonlinear equations read from a model
// file -- by default roots.mod, a robot kinematics problem with 16 real solutions,
//   4.731e-3*x1*x3 - 0.3578*x2*x3 - 0.1238*x1 + x7 - 1.637e-3*x2 - 0.9338*x4 = 0.3571
//   0.2238*x1*x3   + 0.7623*x2*x3 + 0.2638*x1 - x7 - 0.07745*x2  - 0.6734*x4 = 0.6022
//   x6*x8 + 0.3578*x1 + 4.731e-3*x2 = 0
//   -0.7623*x1 + 0.2238*x2 + 0.3461 = 0
//   x1^2 + x2^2 = 1,  x3^2 + x4^2 = 1,  x5^2 + x6^2 = 1,  x7^2 + x8^2 = 1
// for (x1,...,x8) in [-1,1]^8.
//
// Usage: test_roots [model file]
// roots.mod is read with the AMPL executable (CANON__WITH_AMPL), which writes roots.nl from it;
// roots.nl needs the AMPL MP library only (CANON__WITH_MP): test_roots roots.nl
//
// The solution set is a set of points: the search leaves no inner box, and the undetermined boxes
// gather in one cluster around each solution. The clusters are displayed, with the variables in
// the order of the model file, and written to test_roots_clusters.out; the undetermined boxes are
// written to test_roots.out. The program returns 0 if 16 clusters are found, 1 if not, 2 if the
// model file cannot be read, and 77 if this build has no reader for it.
//
// Needs a MIP solver and a verified interval library (PROFIL, FILIB++ or Boost): mc::Interval does
// not round outwards, and the propagation of the equality constraints then loses solutions.

#include <fstream>
#include <iomanip>
#include <iostream>
#include "minlcp.hpp"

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
 #error "test_roots needs a verified interval library: MC__USE_PROFIL, MC__USE_FILIB or MC__USE_BOOST"
#endif

int main( int argc, char* argv[] )
{
  std::string const model = ( argc > 1? argv[1]: "roots.mod" );

  mc::MINLCP<I> CP;
  try{
    if( !CP.read( model ) ){
      std::cerr << "Cannot read " << model << std::endl;
      return 2;
    }
  }
  catch( mc::ModelReader::Exceptions& e ){
    std::cerr << e.what() << std::endl;
    return 77;
  }

  CP.options.CVTOL              = 1e-6;
  CP.options.MAXITER            = 100;
  CP.options.BRANCHVAR          = mc::SBPSLV<I>::Options::RGREL;
  CP.options.NODEMEAS           = mc::SBPSLV<I>::Options::RELMEANLEN;
  CP.options.MINLPBND.OBBTMAX   = 10;
  CP.options.MINLPBND.OBBTTHRES = 1e-1;
  CP.options.MINLPBND.OBBTBKOFF = 1e-7;

  CP.setup();
  CP.presolve();
  CP.solve();
  CP.stats.display();

  // One cluster of undetermined boxes around each solution
  auto const clusters = CP.clusters();
  std::cout << "No clusters: " << clusters.size() << std::endl;
  for( auto const& X : CP.var() ) std::cout << std::setw(11) << X.name();
  std::cout << std::endl << std::fixed << std::setprecision(6);
  for( auto const& B : clusters ){
    for( auto const& Bi : B ) std::cout << std::setw(11) << mc::Op<I>::mid( Bi );
    std::cout << std::endl;
  }

  std::ofstream onodes( "test_roots.out" );
  CP.output_nodes( onodes );
  std::ofstream oclusters( "test_roots_clusters.out" );
  CP.output_clusters( oclusters );

  return clusters.size() == 16? 0: 1;
}
