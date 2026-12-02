// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#undef MC__SELIM_DEBUG_PROCESS

#include <fstream>
#include <sstream>
#include <iomanip>

#include "ffdep.hpp"
#include "ffinv.hpp"
#include "ffexpr.hpp"
#include "ffdagext.hpp"
#include "selim.hpp"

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

///////////////////////////////////////////////////////////////////////////////

int test_selim0()
{
  std::cout << "\n==============================================\ntest_selim0:\n";

  mc::FFGraph DAG;
  const unsigned NX = 3, NF = 2;
  std::vector<mc::FFVar> X(NX);
  for( unsigned i(0); i<NX; i++ ) X[i].set( &DAG );
  std::vector<mc::FFVar> F{ ( 3. * X[0] * sqr( X[2] ) ) / X[1] - 2. * X[0] * X[1] - X[0] - 1,
                              2./X[1] + 3./X[2] - 1. };
  std::cout << DAG;
  for( unsigned i=0; i<NF; ++i )
    DAG.output( DAG.subgraph( 1, &F[i] ) );

  mc::SElimEnv SPE( &DAG );
  //SPE.options.SLIFT.KEEPFACT = false;
  //SPE.options.SLIFT.LIFTDIV  = false;
  //SPE.options.ELIMMLIN       = true;
  //SPE.options.MIPSLV.DISPLEVEL   = 0;
  //SPE.options.MIPSLV.OUTPUTFILE  = "test_selim0.lp";

  //std::map<mc::FFVar const*,double,mc::lt_FFVar> W = { { &X[2], 0. } };
  //SPE.process( NF, F, W, true );
  SPE.process( F );
  std::cout << SPE;

  return 0;
}

///////////////////////////////////////////////////////////////////////////////

int test_selim1()
{
  std::cout << "\n==============================================\ntest_selim1:\n";

  mc::FFGraph DAG;
  const unsigned NX = 5, NF = 4;
  mc::FFVar X[NX];
  for( unsigned i(0); i<NX; i++ ) X[i].set( &DAG );
  mc::FFVar F[NF];
  F[0] = X[0] + X[1] * sqr( X[3] ) + X[1] * exp( X[2] );
  F[1] = exp( 2 * sqrt( X[3] - X[1] ) ) - 1;
  F[2] = sqr( X[0] ) + sqrt( X[1] ) - 1;
  F[3] = sum( NX, X ) - 1;
  std::cout << DAG;

  mc::SElimEnv SPE( &DAG );
  SPE.options.ELIMMLIN       = true;
  SPE.options.MIPSLV.DISPLEVEL   = 1;
  SPE.options.MIPSLV.OUTPUTFILE  = "test_selim1.lp";
  SPE.options.DISPFULL       = false;

  SPE.process( NF, F );
  std::cout << SPE;
  
  return 0;
}

///////////////////////////////////////////////////////////////////////////////

int test_selim2()
{
  std::cout << "\n==============================================\ntest_selim2:\n";

  mc::FFGraph DAG;
  const unsigned NX = 4, NF = 1;
  mc::FFVar X[NX];
  for( unsigned i(0); i<NX; i++ ) X[i].set( &DAG );
  mc::FFVar F[NF];
  F[0] = pow( X[0] + 1 / sqr( X[1] ), 3 );
  std::cout << DAG;

  mc::SLiftVar::t_poly::options.BASIS = mc::SLiftVar::t_poly::Options::MONOM;
  mc::SLiftEnv SPL( &DAG );
  SPL.options.KEEPFACT = true;
  SPL.options.LIFTDIV  = false;
  SPL.options.LIFTIPOW = false;

  SPL.process( NF, F );
  std::cout << SPL;

  std::vector<mc::FFVar> Flift( SPL.Poly() );
  Flift.insert( Flift.end(), SPL.Trans().begin(), SPL.Trans().end() );

  mc::SElimEnv SPE( &DAG );
  SPE.options.ELIMMLIN      = true;
  SPE.options.MIPSLV.DISPLEVEL  = 0;
  SPE.options.MIPSLV.OUTPUTFILE = "test_selim2.lp";

  SPE.process( Flift.size(), Flift.data() );
  std::cout << SPE;

  return 0;
}

///////////////////////////////////////////////////////////////////////////////

int test_selim3()
{
  std::cout << "\n==============================================\ntest_selim3:\n";

  mc::FFGraph DAG;
  const unsigned NX = 4, NF = 1;
  mc::FFVar X[NX];
  for( unsigned i(0); i<NX; i++ ) X[i].set( &DAG );
  mc::FFVar F[NF];
  //F[0] = (X[1]+1)*X[3] - 1;
  //F[0] = (X[1]*X[2] + 1e3*X[0])*X[3] - 1;
  F[0] = (sqr(X[1])*sqr(X[2]+X[0]))*X[3] - 1;
  std::cout << DAG;

  mc::SElimEnv SPE( &DAG );
  SPE.options.ELIMMLIN       = true;
  //SPE.options.SLIFT.KEEPFACT = false;
  //SPE.options.SLIFT.LIFTDIV  = true;
  SPE.options.MIPSLV.DISPLEVEL   = 1;
  SPE.options.MIPSLV.OUTPUTFILE  = "test_selim3.lp";

  SPE.process( NF, F );
  std::cout << SPE;
  
  return 0;
}

///////////////////////////////////////////////////////////////////////////////

int test_selim4()
{
  std::cout << "\n==============================================\ntest_selim4:\n";

  mc::FFGraph DAG;
  const unsigned NX = 11;
  std::vector<mc::FFVar> X(NX);
  mc::FFVar &dP  = X[0].set( &DAG, "dP"  ),
            &fD  = X[1].set( &DAG, "fD"  ),
            &v   = X[2].set( &DAG, "v"   ),
            &Re  = X[3].set( &DAG, "Re"  ),
            &Fv  = X[4].set( &DAG, "Fv"  ),
            &F   = X[5].set( &DAG, "F"   ),
            &L   = X[6].set( &DAG, "L"   ),
            &Dh  = X[7].set( &DAG, "Dh"  ),
            &eps = X[8].set( &DAG, "eps" ),
            &rho = X[9].set( &DAG, "rho" ),
            &mu  = X[10].set( &DAG, "mu" );

  std::vector<mc::FFVar> Eq{ 1/sqrt(fD) + 2*log( eps/(3.7*Dh) + 2.51/(Re*sqrt(fD)) ),
                             Re - Dh*v*rho/mu,
                             dP/L - fD*rho/2*sqr(v)/Dh,
                             Fv - v*mc::PI*mc::sqr(Dh)/4,
                             F - Fv*rho };
  std::cout << DAG;

  mc::SElimEnv SPE( &DAG );
  SPE.options.ELIMLIN        = true;
  SPE.options.ELIMMLIN       = true;
  SPE.options.ELIMNLIN       = { mc::FFInv::Options::SQRT, mc::FFInv::Options::LOG, mc::FFInv::Options::IPOW };

  //SPE.options.SLIFT.KEEPFACT = false;
  //SPE.options.SLIFT.LIFTDIV  = true;
  SPE.options.MIPSLV.DISPLEVEL   = 1;
  SPE.options.MIPSLV.OUTPUTFILE  = "test_selim4.lp";

  SPE.process( Eq, { {L,-1}, {Dh,-1}, {eps,-1}, {rho,-1}, {mu,-1} } );
  std::cout << SPE;
  
  return 0;
}

///////////////////////////////////////////////////////////////////////////////

int test_selim5()
{
  std::cout << "\n==============================================\ntest_selim5:\n";

  mc::FFGraph DAG;
  const unsigned NX = 8;
  auto X = DAG.add_vars( NX, "X" );

  std::vector<mc::FFVar> Eq{ X[4]*(X[0]+0.159040857374844*X[2]) - X[0],
                             X[5]*(X[1]+0.159040857374844*X[3]) - X[1],
                             X[6]*(0.307941026821595*X[0]+X[2]) - X[2],
                             X[7]*(0.307941026821595*X[1]+X[3]) - X[3],
                             X[0] + X[1] - 0.5,
                             X[2] + X[3] - 0.5 };
  std::cout << DAG;

  mc::SElimEnv SPE( &DAG );

  //SPE.options.SLIFT.KEEPFACT = false;
  //SPE.options.SLIFT.LIFTDIV  = true;
  SPE.options.MIPSLV.DISPLEVEL   = 1;
  SPE.options.MIPSLV.OUTPUTFILE  = "test_selim5.lp";

  // Eliminate linear variables first
  SPE.options.ELIMLIN        = true;
  SPE.options.ELIMMLIN       = false;//true;
  SPE.options.ELIMNLIN       = {};

  std::map<mc::FFVar,mc::FFVar,mc::lt_FFVar> varCtr;
  SPE.process( Eq, { {X[0],-1}, {X[2],-1} }, varCtr, false );
  std::cout << SPE;

  // Eliminate multilinear variables next
  for( auto const& [pvar,pctr,paux] : SPE.VarElim() )
    varCtr.insert( { *pvar, *pctr } );
  
  SPE.options.ELIMMLIN       = true;
  SPE.process( Eq, { {X[0],-1}, {X[2],-1} }, varCtr, true );
  std::cout << SPE;

  // Create external operation with cost function
  mc::FFVar Obj = (log(X[0]) - log(X[0]+X[2]))*X[0] + (log(X[2]) - log(X[0]+X[2]))*X[2]
                + (log(X[1]) - log(X[1]+X[3]))*X[1] + (log(X[3]) - log(X[1]+X[3]))*X[3]
                + 0.925356626778358*X[0]*X[6] + 0.746014540096753*X[2]*X[4]
                + 0.925356626778358*X[1]*X[7] + 0.746014540096753*X[3]*X[5];
  for( auto itElim = SPE.VarElim().rbegin(); itElim != SPE.VarElim().rend(); ++itElim ){
    auto const& [pvar, pctr, paux] = *itElim;
    auto pObjComp = DAG.compose( 1, &Obj, 1, pvar, paux );
    Obj = *pObjComp;
    delete[] pObjComp;
  }
  
  mc::FFDAGEXT<I> OpObj;
  std::vector<mc::FFVar> XRed;
  for( auto const* pvar : SPE.VarIndep() )
    XRed.push_back( *pvar );
  mc::DAGEXT<I> DAGObj( &DAG, XRed, {Obj} );
  std::vector<mc::FFVar> F = OpObj( XRed, &DAGObj );

  auto sgF = DAG.subgraph( F );
  auto exF = mc::FFExpr::subgraph( &DAG, sgF );
  std::cout << std::endl;
  std::cout << "Obj = " << exF[0] << std::endl;

  return 0;
}

///////////////////////////////////////////////////////////////////////////////

int main()
{
  try{
    test_selim0();
    test_selim1();
    test_selim2();
    test_selim3();
    test_selim4();
    test_selim5();
  }
  catch( mc::FFBase::Exceptions &eObj ){
    std::cerr << "Error " << eObj.ierr()
              << " in factorable function manipulation:" << std::endl
              << eObj.what() << std::endl
              << "Aborts." << std::endl;
    return eObj.ierr();
  }
  catch( mc::SLiftEnv::Exceptions &eObj ){
    std::cerr << "Error " << eObj.ierr()
              << " in variable lifting manipulation:" << std::endl
              << eObj.what() << std::endl
              << "Aborts." << std::endl;
    return eObj.ierr();
  }
  catch( mc::SElimEnv::Exceptions &eObj ){
    std::cerr << "Error " << eObj.ierr()
              << " in variable elimination manipulation:" << std::endl
              << eObj.what() << std::endl
              << "Aborts." << std::endl;
    return eObj.ierr();
  }
}

