// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Example of mc::MINLCP: the region where a neural-network surrogate of MATLAB's peaks function is
// within 60% of its maximum -- three disconnected parts, around the three peaks.
//  1. An ANN with 2 inputs, 3 hidden layers of 40 tanh neurons and a linear output is trained on
//     samples of peaks: its weights are the variables of a least-squares problem with a small
//     weight penalty, built with an ANNFit operation in a DAG and solved by NLPSLV with the L-BFGS
//     optimizer of Torch.
//  2. The trained network is imported into an FFANN operation in another DAG, and its maximum fmax
//     over [-3,3]^2 is found by MINLGO (spatial branch-and-bound).
//  3. MINLCP encloses { (x,y) in [-3,3]^2 : f(x,y) >= fmax - 0.6 |fmax| }.
//  4. The inner, outer and undetermined boxes are written to ann_peaks_{inner,outer,open}.out, one
//     box per line (xL xU yL yU), for gnuplot: gnuplot -p ann_peaks.gnu
//
// Needs a MIP solver and a local NLP solver; not LibTorch (NLPSLV_TORCH runs the port of extern/torch).

#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include "annfit.hpp"
#include "ann.hpp"
#include "nlpslv.hpp"
#include "minlgo.hpp"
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
 #include "interval.hpp"
 typedef mc::Interval I;
#endif

double peaks( double const x, double const y )
{
  return 3.*std::pow(1.-x,2)*std::exp(-x*x-std::pow(y+1.,2))
       - 10.*(x/5.-std::pow(x,3)-std::pow(y,5))*std::exp(-x*x-y*y)
       - std::exp(-std::pow(x+1.,2)-y*y)/3.;
}

int main()
{
  // Training data: peaks on a 12x12 grid of [-3,3]^2; inputs scaled to [-1,1], outputs to zero
  // mean and unit variance
  size_t const NG = 12;
  std::vector<double> X0, X1, F;
  for( size_t i=0; i<NG; i++ )
    for( size_t j=0; j<NG; j++ ){
      X0.push_back( -3. + 6.*i/(NG-1) );
      X1.push_back( -3. + 6.*j/(NG-1) );
      F.push_back( peaks( X0.back(), X1.back() ) );
    }
  size_t const ND = F.size();
  double fmean = 0., fstd = 0.;
  for( double f : F ) fmean += f / ND;
  for( double f : F ) fstd += (f-fmean)*(f-fmean) / ND;
  fstd = std::sqrt( fstd );

  // Network with the weights as variables: mean squared error over the data, plus a small penalty
  // on the weights against overfitting
  typedef mc::ANNFit<I> ANNFit;
  ANNFit REG( 2, { {40, ANNFit::TANH}, {40, ANNFit::TANH}, {40, ANNFit::TANH}, {1, ANNFit::LINEAR} } );
  REG.options.ADJOINT = true; // gradient of the loss in the weights by backpropagation
  mc::FFGraph DAG;
  std::vector<mc::FFVar> W = DAG.add_vars( REG.nwei(), "W" );
  mc::FFANNFit<I> OpREG;
  mc::FFVar Loss = 0.;
  for( size_t k=0; k<ND; k++ ){
    mc::FFVar Y = OpREG( 0, { mc::FFVar( &DAG, X0[k]/3. ), mc::FFVar( &DAG, X1[k]/3. ) }, W, &REG );
    Loss += sqr( Y - (F[k]-fmean)/fstd ) / ND;
  }
  for( auto const& w : W ) Loss += 1e-4 * sqr( w );

  // Random initial weights, uniform in +/-1/sqrt(inputs of the neuron) as in Torch
  std::vector<double> W0;
  std::mt19937 gen( 0 );
  size_t nprv = 2;
  for( auto const& [nneu, activ] : REG.layers() ){
    std::uniform_real_distribution<double> U( -1./std::sqrt(nprv), 1./std::sqrt(nprv) );
    for( size_t k=0; k<nneu*(nprv+1); k++ ) W0.push_back( U( gen ) );
    nprv = nneu;
  }

  // Training with the L-BFGS optimizer of Torch
  mc::NLPSLV NLP;
  NLP.set_dag( &DAG );
  NLP.add_var( W );
  NLP.set_obj( mc::BASE_OPT::MIN, Loss );
  NLP.options.SOLVER       = mc::NLPSLV::TORCH;
  NLP.options.TORCH.SOLVER = mc::NLPSLV_TORCH::Options::LBFGS;
  NLP.options.GRADMETH     = mc::NLPSLV::Options::BAD;//BSYM;
  NLP.options.MAXITER      = 500;
  NLP.options.OPTIMTOL     = 1e-7;
  NLP.options.DISPLEVEL    = 1;
  NLP.setup();
  NLP.solve( W0.data() );
  std::cout << "Training: loss " << NLP.solution().f[0] << std::endl;

  // Trained network as an FFANN operation, with the scalings as DAG expressions
  mc::ANN<I> NN;
  NN.set_data( REG.data( NLP.solution().x.data() ) );
  mc::FFGraph DAG2;
  std::vector<mc::FFVar> X = DAG2.add_vars( 2, "X" );
  mc::FFANN<I> OpNN;

  OpNN.options.RELAX             = { OpNN.options.MC };
//  OpNN.options.RELAX             = { OpNN.options.AUX };

//  OpNN.options.RELAX             = { OpNN.options.PWLS };
//  OpNN.options.PWLINI            = 8;
//  OpNN.options.PWLSUP.MAX_SUBDIV = 8;
//  OpNN.options.PWLSUP.USE_ENDRAY = 1;
//  OpNN.options.PWLSUP.USE_CVXCCV = 1;
//  OpNN.options.PWLSUP.USE_SHADOW = 1;
//  OpNN.options.PWLMAX            = 0;
//  OpNN.options.PWLREL            = 0;

//  OpNN.options.RELAX = { OpNN.options.SCM, OpNN.options.AUX };
//  OpNN.options.SCMODORD  = 3;
//  OpNN.options.SCBERNORD = 0;

//  OpNN.options.RELAX             = { OpNN.options.PWCS };
//  OpNN.options.PWCDIV            = 16;
//  OpNN.options.PWCREL            = 0;
//  OpNN.options.PWCSLOPE          = 1;
//  mc::PWCU::options.SLOPEUSE     = 2;
//  OpNN.options.PWCSUP.USE_SHADOW = 1;
//  OpNN.options.PWCSHADOW         = 1;

  mc::FFVar Fhat = fmean + fstd * OpNN( 0, { X[0]/3., X[1]/3. }, &NN );

  // Maximum of the network by spatial branch-and-bound
  mc::MINLGO<I> GO;
  GO.set_dag( &DAG2 );
  GO.add_var( X[0], -3., 3. );
  GO.add_var( X[1], -3., 3. );
  GO.set_obj( mc::BASE_OPT::MAX, Fhat );
  GO.options.reset( GO.options.FSBB );
  GO.options.CVATOL = 1e-6;
  GO.options.CVRTOL = 1e-5;
  GO.setup();
  GO.presolve();
  GO.optimize();
  double const fmax = GO.get_incumbent_value();
  double const fthr = fmax - 0.6*std::fabs( fmax );
  std::cout << "Network maximum: " << fmax << " at (" << GO.get_incumbent().x[0] << "," << GO.get_incumbent().x[1]
            << "), upper bound " << GO.get_best_bound() << "; threshold " << fthr << std::endl;

  // Set enclosure by branch-and-prune
  mc::MINLCP<I> CP;
  CP.set_dag( &DAG2 );
  CP.add_var( X[0], -3., 3. );
  CP.add_var( X[1], -3., 3. );
  CP.add_ctr( mc::BASE_OPT::GE, Fhat - fthr );
  CP.options.CVTOL      = 2e-3;
  CP.options.OUTERBOXES = true;
  CP.options.SBPTHREADS = 1; //8;
  //CP.options.set_mip_solver( mc::MIPSLV<I>::HIGHS );
  CP.setup();
  CP.presolve();
  CP.solve();
  CP.stats.display();

  std::ofstream oopen( "ann_peaks_open.out" ), oinner( "ann_peaks_inner.out" ), oouter( "ann_peaks_outer.out" );
  CP.output_nodes( oopen, oinner, oouter );
  std::cout << CP.inner_boxes().size() << " inner, " << CP.outer_boxes().size() << " outer, "
            << CP.open_boxes().size() + CP.unresolved_boxes().size() << " undetermined boxes written; "
            << CP.clusters().size() << " clusters of undetermined boxes, one around each part of the set" << std::endl;
  return 0;
}
