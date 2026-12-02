// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Global optimisation of a neural network saved with torch.save (format in README.md): a dense
// network (ANNmodel, e.g. ackley2d_ANN-TW-h16x16.pt) or a piecewise-linear Kolmogorov-Arnold
// network (KANmodel, e.g. ackley2d_KAN-TITO-h5-g8x8.pt), over the box of its inputs.
//  1. The file is read once by MC++ (mc::NETIO::read_dict, without Torch), and the dictionary is given
//     to an mc::ANN or an mc::KAN (set_data), which maps the raw inputs to the raw outputs.
//  2. The network is inserted in a DAG as an FFANN or FFKAN operation, relaxed by McCormick
//     relaxations (MC), through its expression tree (AUX), or by a superposition model with
//     piecewise-linear summands (PWLS). With AUX, the edges of a KAN are
//     encoded as set by ENCODING: DEFAULT (as the polyhedral image: binary variables), HULL, CONT,
//     BIN or SOS2. The ReLUs of a dense network are encoded exactly, each with a binary variable,
//     for DEFAULT, BIN and SOS2, and relaxed by their convex hull, without integer variables, for
//     HULL and CONT.
//     With PWLS, each variable is partitioned into NDIV intervals, the summands have at most NDIV
//     segments, and they are encoded in the relaxation with continuous variables (CONT, DEFAULT,
//     HULL), binary variables (BIN) or SOS2 variables (SOS2).
//  3. MINLGO minimises (or maximises) the first output, by spatial branch-and-bound (FSBB) or as a
//     single relaxation solved by the MIP solver (NCVX, with Gurobi). With an exact encoding
//     (DEFAULT, BIN, SOS2), the relaxation of the root node of FSBB is the problem itself, as a
//     MIP: the search stops there, to the tolerances of the MIP solver, after the local search and
//     the domain contraction of the presolve. With HULL or CONT, the relaxations are linear
//     programs, and the search branches.
//
// optimize_NN.ipynb does the same in Python.
//
// Usage: ./test_NN <file.pt> [MC|AUX|PWLS] [DEFAULT|HULL|CONT|BIN|SOS2] [MIN|MAX] [FSBB|NCVX] [NDIV=16]

#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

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

#include "kan.hpp"
#include "ann.hpp"
#include "minlgo.hpp"

typedef mc::MINLGO<I> MINLGO;

int main( int argc, char** argv )
{
  if( argc < 2 ){
    std::cerr << "Usage: " << argv[0] << " <file.pt> [MC|AUX|PWLS] [DEFAULT|HULL|CONT|BIN|SOS2] [MIN|MAX] [FSBB|NCVX] [NDIV=16]" << std::endl;
    return 1;
  }
  std::string const file = argv[1], relax = ( argc > 2? argv[2]: "AUX" ), enc = ( argc > 3? argv[3]: "DEFAULT" ),
                    sense = ( argc > 4? argv[4]: "MIN" ), strategy = ( argc > 5? argv[5]: "FSBB" );
  size_t const NDIV = ( argc > 6? std::stoul( argv[6] ): 16 );

  try{
    // Type and sizes of the network, and input box: that of the scaling of the inputs, [0,1] without
    mc::NETIO::Dict D;
    std::string msg;
    if( !mc::NETIO::read_dict( file, D, msg ) ){ std::cerr << file << ": " << msg << std::endl; return 1; }
    size_t const NX = D.widths.front();
    std::vector<double> const XL = ( D.xlower.empty()? std::vector<double>( NX, 0. ): D.xlower ),
                              XU = ( D.xupper.empty()? std::vector<double>( NX, 1. ): D.xupper );

    std::cout << file << ": " << D.type << ", widths";
    for( size_t n : D.widths ) std::cout << " " << n;
    std::cout << std::endl;

    // Network in a DAG, from the raw inputs to the raw outputs
    mc::FFGraph DAG;
    DAG.options.MAXTHREAD = 0;
    std::vector<mc::FFVar> X = DAG.add_vars( NX, "X" );
    mc::ANN<I> ANN;
    mc::KAN<I> KAN;
    mc::FFANN<I> OpANN;
    mc::FFKAN<I> OpKAN;
    mc::FFVar Z;
    bool exactReLU = false;
    typedef mc::FFPWLU<I>::Options ENC;

    // Relaxation of the network operation: McCormick relaxations (MC), its expression tree (AUX), or a
    // superposition model with piecewise-linear summands (PWLS), each variable being partitioned
    // into NDIV intervals, and the summands encoded with continuous, binary or SOS2 variables
    auto set_relax = [&]( auto& Op ){
      if( relax == "MC" )
        Op.options.RELAX = { Op.options.MC };
      else if( relax == "PWLS" ){
        Op.options.RELAX             = { Op.options.PWLS };
        Op.options.PWLINI            = NDIV;
        Op.options.PWLSUP.MAX_SUBDIV = NDIV;
        Op.options.PWLMAX            = 0;
        Op.options.PWLREL            = ( enc == "BIN"? 1: enc == "SOS2"? 2: 0 );
      }
      else
        Op.options.RELAX = { Op.options.AUX };
    };
    if( D.type == "KANmodel" ){
      if( !KAN.set_data( D, &msg ) ){ std::cerr << file << ": " << msg << std::endl; return 1; }
      KAN.options.ENCODING = ( enc == "HULL"? ENC::HULL: enc == "CONT"? ENC::CONT: enc == "BIN"? ENC::BIN:
                               enc == "SOS2"? ENC::SOS2: ENC::DEFAULT );
      set_relax( OpKAN );
      Z = OpKAN( 0, X, &KAN );
    }
    else{
      if( !ANN.set_data( D, &msg ) ){ std::cerr << file << ": " << msg << std::endl; return 1; }
      set_relax( OpANN );
      Z = OpANN( 0, X, &ANN );
      // With AUX, each ReLU is encoded exactly, with a binary variable, for DEFAULT, BIN and SOS2 (the
      // polyhedral image has no SOS2 form of a ReLU); HULL and CONT keep its convex hull
      exactReLU = ( relax == "AUX" && ( enc == "DEFAULT" || enc == "BIN" || enc == "SOS2" ) );
    }

    // Optimisation model
    MINLGO Model;
    Model.set_dag( &DAG );
    Model.add_var( NX, X.data(), XL.data(), XU.data() );
    Model.set_obj( sense == "MAX"? mc::BASE_OPT::MAX: mc::BASE_OPT::MIN, Z );

    Model.options.reset( strategy == "NCVX"? Model.options.NCVX: Model.options.FSBB );
    Model.options.DISPLEVEL                 = 1;
    Model.options.CVATOL                    = 1e-6;
    Model.options.CVRTOL                    = 1e-4;
    Model.options.TIMELIMIT                 = 3600;
    if( exactReLU ) Model.options.MINLPBND.POLIMG.ALLOW_DISJ.insert( mc::FFOp::MAXF );
    Model.options.MINLPSLV.NLPSLV.DISPLEVEL = 0;
    Model.options.MINLPSLV.NLPSLV.GRADMETH  = Model.options.MINLPSLV.NLPSLV.FSYM;

    Model.setup();
    Model.presolve();
    Model.optimize();
    Model.stats.display();

    std::cout << std::scientific << std::setprecision(6) << file << ", " << relax;
    if( relax != "MC" ) std::cout << " " << enc;
    if( relax == "PWLS" ) std::cout << " " << NDIV;
    std::cout << ", " << strategy;
    std::cout << ": " << sense << " = " << Model.get_incumbent_value() << " at (";
    for( size_t i=0; i<NX; i++ ) std::cout << ( i? ",": "" ) << Model.get_incumbent().x[i];
    std::cout << "), bound " << Model.get_best_bound() << std::endl;
    return 0;
  }
  catch( mc::FFBase::Exceptions &eObj ){
    std::cerr << "Error " << eObj.ierr() << " in factorable function manipulation:" << std::endl
              << eObj.what() << std::endl;
    return eObj.ierr();
  }
  catch( MINLGO::Exceptions &eObj ){
    std::cerr << "Error " << eObj.ierr() << " in MINLGO solver:" << std::endl
              << eObj.what() << std::endl;
    return eObj.ierr();
  }
  catch( mc::MIPSLV<I>::Exceptions &eObj ){
    std::cerr << "Error " << eObj.ierr() << " in MIP solver:" << std::endl
              << eObj.what() << std::endl;
    return eObj.ierr();
  }
}
