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

// Solver chosen by the first of CANON__USE_GUROBI, CANON__USE_CPLEX,
// CANON__USE_HIGHS that is defined.
#if defined(CANON__USE_GUROBI)
 #include "mipslv_gurobi.hpp"
 typedef mc::MIPSLV_GUROBI<I> MIP;
 #define MIPSLV_NAME "gurobi"
 #define MIPSLV_QUAD 1   // Gurobi solves the nonconvex bilinear constraints directly
#elif defined(CANON__USE_CPLEX)
 #include "mipslv_cplex.hpp"
 typedef mc::MIPSLV_CPLEX<I> MIP;
 #define MIPSLV_NAME "cplex"
 #define MIPSLV_QUAD 0   // CPLEX rejects nonconvex quadratic constraints
#elif defined(CANON__USE_HIGHS)
 #include "mipslv_highs.hpp"
 typedef mc::MIPSLV_HIGHS<I> MIP;
 #define MIPSLV_NAME "highs"
 #define MIPSLV_QUAD 0   // HiGHS has no quadratic constraints: linear relaxation only
#else
 #error "Define one of CANON__USE_GUROBI / CANON__USE_CPLEX / CANON__USE_HIGHS"
#endif

int main()
{
  mc::FFGraph DAG;
  size_t const NP = 4, NF = 3;
  std::vector<mc::FFVar> P = DAG.add_vars( NP );
  std::vector<mc::FFVar> F = { (P[0]*P[3])*(P[0]+P[1]+P[2])+P[2],
                               P[0]*P[1]*P[2]*P[3],
                               sqr(P[0])+sqr(P[1])+sqr(P[2])+sqr(P[3]) };
  std::vector<I> IP( NP, I(1.,5.) );

  mc::PolImg<I> Env;
  std::vector<mc::PolVar<I>> POLP( NP );
  for( unsigned i=0; i<NP; i++ ) POLP[i].set( &Env, P[i], IP[i] );
  std::vector<mc::PolVar<I>> POLF( NF );

  Env.options.AGGREG_LQ       = 1;
  Env.options.ALLOW_QUAD      = MIPSLV_QUAD;
  Env.options.SANDWICH_MAXCUT = 5;

  // Breakpoints on P[0] and P[1]: without ALLOW_QUAD, the bilinear terms get
  // piecewise McCormick cuts with binary auxiliaries, so the solver receives a
  // MILP and auxiliary variables (unused when ALLOW_QUAD=1)
  for( double b : { 2., 3., 4. } ){ POLP[0].add_breakpt( b ); POLP[1].add_breakpt( b ); }

  DAG.eval( F, POLF, P, POLP );
  Env.generate_cuts( POLF );
  std::cout << Env;
  std::cout << "Solver: " << MIPSLV_NAME << std::endl;

  try{
    MIP Model;
    Model.set_cuts( &Env );
    Model.options.OUTPUTFILE = "test_MIPSLV_" MIPSLV_NAME ".lp";
    Model.set_objective( POLF[0], MIP::MIN );
    Model.add_constraint( POLF[1], MIP::GE, 25 );
    Model.add_constraint( POLF[2], MIP::EQ, 40 );

    Model.solve();

    // Accept both optimal and suboptimal MIP solutions - could be dangerous?
    if( Model.get_status() == MIP::OPTIMAL
     || Model.get_status() == MIP::SUBOPTIMAL ){
      std::cout << std::scientific << std::setprecision(5);
      std::cout << "Optimal solution:" << std::setw(13) << Model.get_objective() << std::endl;
      std::cout << "Optimal point: ";
      for( auto const& pi : POLP ) std::cout << std::setw(13) << Model.get_variable(pi);
      std::cout << std::endl;
    }
    // Some variables may be unbounded
    else{
      std::cout << "Infeasible or interrupted problem" << std::endl;
    }
  }

#if defined(CANON__USE_GUROBI)
  catch( mc::GRBException const& e ){
    std::cerr << "GRBException - Error code: " << e.getErrorCode() << std::endl
              << e.getMessage() << std::endl;
    return 1;
  }
#elif defined(CANON__USE_CPLEX)
  catch( mc::CPXException const& e ){
    std::cerr << "CPXException - Error code: " << e.getErrorCode() << std::endl
              << e.getMessage() << std::endl;
    return 1;
  }
#endif
  catch( std::exception const& e ){
    std::cerr << e.what() << std::endl;
    return 1;
  }

  return 0;
}
