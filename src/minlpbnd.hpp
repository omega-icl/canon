// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

/*!
\page page_MINLPBND Bounding of Factorable Mixed-Integer Nonlinear Programs using MC++
\author Benoit Chachuat <tt>(b.chachuat@imperial.ac.uk)</tt>
\version 5
\date 2026

Consider a nonlinear optimization problem in the form:
\f{align*}
\mathcal{P}:\quad & \min_{x_1,\ldots,x_n}\ f(x_1,\ldots,x_n)\\
& {\rm s.t.}\ \ g_j(x_1,\ldots,x_n)\ \leq,=,\geq\ 0,\ \ j=1,\ldots,m\\
& \qquad x_i^L\leq x_i\leq x_i^U,\ \ i=1,\ldots,n\,,
\f}
where \f$f, g_1, \ldots, g_m\f$ are factorable, possibly nonlinear, real-valued functions; and \f$x_1, \ldots, x_n\f$ can be either continuous or integer decision variables. The class mc::MINLPBND computes rigorous bounds on the global solution of such (MI)NLP problems using various set arithmetics, as available in <A href="https://projects.coin-or.org/MCpp">MC++</A>.

\section sec_MINLPBND_bound How to Compute a Rigorous Bound on the Global Solution Value of my Optimization Model?

Consider the following MINLP model:
\f{align*}
  \min_{x,y}\ & -6x-y \\
  \text{s.t.} \ & 0.3(x-8)^2+0.04(y-6)^4+0.1\frac{{\rm e}^{2x}}{y^4} \leq 56 \\
                & \frac{1}{x}+\frac{1}{y}-\sqrt{x}\sqrt{y}+4 \leq 0 \\
                & 2x-5y+1 \leq 0 \\
  & 1 \leq x \leq 20\\
  & 1 \leq y \leq 20,\ y\in\mathbb{Z}
\f}

Start by instantiating an mc::MINLPBND class object, which is defined in the header file <tt>minlpbnd.hpp</tt>:

\code
  mc::MINLPBND MINLP;
\endcode

Next, set the variables and objective/constraint functions after creating a DAG of the problem: 

\code
  mc::FFGraph DAG;
  const unsigned NP = 2; mc::FFVar P[NP];
  for( unsigned i=0; i<NP; i++ ) P[i].set( &DAG );

  MINLP.set_dag( &DAG );
  MINLP.add_var( P[0], 1, 20, 0 );
  MINLP.add_var( P[1], 1, 20, 1 );
  MINLP.set_obj( mc::BASE_NLP::MIN, -6*P[0]-P[1] );
  MINLP.add_ctr( mc::BASE_NLP::LE, 0.3*pow(P[0]-8,2)+0.04*pow(P[1]-6,4)+0.1*exp(2*P[0])/pow(P[1],4)-56 );
  MINLP.add_ctr( mc::BASE_NLP::LE, 1/P[0]+1/P[1]-sqrt(P[0])*sqrt(P[1])+4 );
  MINLP.add_ctr( mc::BASE_NLP::LE, 2*P[0]-5*P[1]+1 );
\endcode

Finally, set up the MINLP model relaxation and solve it using:

\code
  MINLP.setup();
  switch( MINLP.relax() ){
    case mc::MINLPBND<I>::MIP::OPTIMAL:
      std::cout << std::endl
                <<"MINLP relaxation bound: " << MINLP.solver()->get_objective() << std::endl;
      for( unsigned i=0; i<NP; i++ ) 
        std::cout << "  " << P[i] << " = " << MINLP.solver()->get_variable( P[i] ) << std::endl;
      MINLP.stats.display();
      break;
    default:
      std::cout << "MINLP relaxation was unsuccessful" << std::endl;
      break;
  }
\endcode

The return value of mc::MINLPBND is per the enumeration mc::MIPSLV<I>::STATUS (also mc::MINLPBND<I>::MIP::STATUS). The MIP solver is selected at run time with mc::MINLPBND::Options::MIPSLV::SOLVER, among the solvers compiled in (GUROBI, CPLEX, HIGHS). The following result is displayed (with the option mc::MINLPBND::Options::MIPSLV::DISPLEVEL defaulting to 1):

\verbatim
#              |  VARIABLES      FUNCTIONS
# -------------+---------------------------
#  LINEAR      |         0              2
#  QUADRATIC   |         0              0
#  POLYNOMIAL  |         0              0
#  GENERAL     |         2              2

MINLP relaxation bound: -63.9709
  X0 = 8.82848
  X1 = 11

#  WALL-CLOCK TIMES
#  CTR PROPAG:       0.00 SEC
#  POL IMAGE:        0.00 SEC
#  MIP SETUP:        0.00 SEC
#  MIP SOLVE:        0.00 SEC, 1 PROBLEMS
\endverbatim

Other options can be modified to tailor the relaxations, tune the MIP solver, set a maximum CPU time, etc. These options can be modified through the public member mc::MINLPBND::options.
*/

//- Enable RLT cuts in addition to quadratization

#ifndef CANON__MINLPBND_HPP
#define CANON__MINLPBND_HPP

#include <stdexcept>
#include <chrono>
#include <functional>

#include "minlpref.hpp"
#include "mipslv.hpp"

#include "polimage.hpp"
#include "scmodel.hpp"
#include "spolybnd.hpp"

//#undef CANON__MINLPBND_DEBUG
//#define CANON__MINLPBND_DEBUG_LIFT
//#define CANON__MINLPBND_SHOW_REDUC

namespace mc
{

//! @brief C++ base class for global bounding of factorable MINLP using MC++
////////////////////////////////////////////////////////////////////////
//! mc::MINLPBND is a C++ class for global bounding of factorable MINLP
//! using MC++
////////////////////////////////////////////////////////////////////////
template< typename T >
class MINLPBND
//#if defined (CANON__WITH_GAMS)
//: protected virtual  GAMSIO,
//  public virtual     MINLPREF<T>
//#else
: protected virtual  ModelReader,
  public virtual     MINLPREF<T>
//#endif
{
  // Typedef's
  typedef SMon< unsigned, std::less<unsigned> > t_mon;
  typedef lt_SMon< std::less<unsigned> > lt_mon;
  
  typedef SPoly< unsigned, std::less<unsigned> > t_poly;
  typedef std::map< t_mon, double, lt_mon > map_poly;
  typedef std::pair< t_mon const*, t_mon const* > t_prodmon;

  typedef SQuadOpt< unsigned, std::less<unsigned> > t_quad;
  typedef lt_SQuad< std::less<unsigned> > lt_quad;

  // Relaxations of polynomials in a polyhedral image, shared with MC++
  typedef SPolyBnd< T, unsigned, std::less<unsigned> > t_bnd;

  typedef SLiftEnv t_lift;
  typedef SElimEnv t_elim;

public:

  //! @brief MIP solver of the polyhedral relaxations, with the solver selected at run time in options.MIPSLV.SOLVER
  typedef MIPSLV<T> MIP;

  //using BASE_NLP::dag;
  using BASE_NLP::set_dag;
  
  using BASE_NLP::par;
  using BASE_NLP::set_par;
  using BASE_NLP::add_par;
  using BASE_NLP::reset_par;
  
  using BASE_NLP::var;
  using BASE_NLP::set_var;
  using BASE_NLP::add_var;
  using BASE_NLP::reset_var;
  using BASE_NLP::update_vartyp;

  using BASE_NLP::set;
  using BASE_NLP::set_obj;
  using BASE_NLP::add_ctr;

  using MINLPREF<T>::problem_class;
  using MINLPREF<T>::dag;
  using MINLPREF<T>::variables;
  using MINLPREF<T>::lifted_variables;
  using MINLPREF<T>::eliminated_variables;
  using MINLPREF<T>::reduced_variables;
  using MINLPREF<T>::invertible_constraints;
  using MINLPREF<T>::contains_dagext;
  using MINLPREF<T>::functions;
  using MINLPREF<T>::variable_bounds;
  using MINLPREF<T>::update_bounds;
  using MINLPREF<T>::update_parameters;
  using MINLPREF<T>::propagate_bounds;
  using MINLPREF<T>::flatten_linear_functions;
  using MINLPREF<T>::flatten_quadratic_functions;
  using MINLPREF<T>::flatten_polynomial_functions;
  using MINLPREF<T>::lift_polynomial_subexpressions;
  using MINLPREF<T>::quadratize_polynomial_functions;
  using MINLPREF<T>::eliminate_invertible_constraints;
  using MINLPREF<T>::export_model;

  using ModelReader::read;

protected:

  using MINLPREF<T>::_dag;
  using MINLPREF<T>::_issetup;
  using MINLPREF<T>::_objsense;

  using MINLPREF<T>::_nP;
  using MINLPREF<T>::_Pvar;
  using MINLPREF<T>::_Pval;
  using MINLPREF<T>::_Pbnd;

  using MINLPREF<T>::_nX;
  using MINLPREF<T>::_nX0;
  using MINLPREF<T>::_nX1;
  using MINLPREF<T>::_Xvar;
  using MINLPREF<T>::_Xbnd;
  using MINLPREF<T>::_Xtyp;
  using MINLPREF<T>::_Xlin;
  using MINLPREF<T>::_Xquad;
  using MINLPREF<T>::_Xpol;
  using MINLPREF<T>::_Xgal;
  using MINLPREF<T>::_Xlift;
  using MINLPREF<T>::_Xelim;
  //using MINLPREF<T>::_Xobj;
  
  using MINLPREF<T>::_nF;
  using MINLPREF<T>::_Fvar;
  using MINLPREF<T>::_Fbnd;
  using MINLPREF<T>::_Flin;
  using MINLPREF<T>::_Fquad;
  using MINLPREF<T>::_Fpol;
  using MINLPREF<T>::_Fgal;
  using MINLPREF<T>::_Fops;
  using MINLPREF<T>::_Fallops;
  using MINLPREF<T>::_Fsquad;
  using MINLPREF<T>::_lifted_values;

  using MINLPREF<T>::_SQenv;

  //! @brief Constraint propagation as in MINLPREF, timed in Stats::walltime_cprop
  int _propagate_bounds
    ()
    {
      auto const tstart = stats.start();
      int const flag = MINLPREF<T>::_propagate_bounds();
      stats.walltime_cprop += stats.walltime( tstart );
      return flag;
    }
  using MINLPREF<T>::_dwk;
  using MINLPREF<T>::_Iwk;
  using MINLPREF<T>::_CPbnd;
  using MINLPREF<T>::_IINF;

  using MINLPREF<T>::_tstart;

protected:

  //! @brief environment for sparse quadratic form
  t_quad                    _SCQenv;
  //! @brief Maps of the monomials to their variables in the DAG, one for each relaxation method: the
  //!        same monomial key means different monomials with different bases or scalings. They are
  //!        free variables, not expressions: they give the monomials of the polyhedral image an
  //!        identity from a relaxation to the next, which their breakpoints need
  std::map< int, std::map< t_mon, FFVar, lt_mon > > _Xmonmeth;
  //! @brief Map of the monomials of the relaxation method being processed
  std::map< t_mon, FFVar, lt_mon >* _pXmon;
  //! @brief DAG variables of the monomials that take part in the cuts of the polyhedral image, and
  //!        of the model variables that these monomials are in
  std::set< FFVar::pt_idVar > _Xmonpart;
  //! @brief Model variables that the cuts of the polyhedral image tie to the scaled variables of
  //!        the Chebyshev models, which the monomials are in
  std::set< FFVar::pt_idVar > _Xmonlink;

  //! @brief Polyhedral image environment
  PolImg<T>                 _POLenv;
  //! @brief Polyhedral image constant parameters
  std::vector< PolVar<T> >  _POLPvar;
  //! @brief Polyhedral image decision variables
  std::vector< PolVar<T> >  _POLXvar;
  //! @brief Variables that the monomials are in, in polyhedral image: model variables or scaled variables
  std::map< unsigned, PolVar<T> > _POLXop;
  //! @brief Map of monomials in polyhedral image
  std::map< t_mon, PolVar<T>, lt_mon > _POLXmon;
  //! @brief Map of monomial products in polyhedral image
  std::map< t_prodmon, PolVar<T>, lt_quad > _POLXprodmon;
  //! @brief Polyhedral image function variables
  std::vector< PolVar<T> >  _POLFvar;
  //! @brief Storage vector for function evaluation in polyhedral relaxation arithmetic
  std::vector< PolVar<T> >  _POLwk;

  //! @brief Chebyshev model environment
  SCModel<T>* _SCMenv;
  //! @brief Chebyshev variables
  std::vector< SCVar<T> >   _SCMXvar;
  //! @brief Chebyshev constraint variables
  std::vector< SCVar<T> >   _SCMFvar;
  //! @brief Storage vector for function evaluation in Chebyshev arithmetic
  std::vector< SCVar<T> >   _SCMwk;

  //! @brief MIP solver
  MIP*                      _MIPSLV;

public:

  //! @brief Constructor
  MINLPBND
    ()
    : _pXmon( nullptr ),
      _SCMenv( nullptr ),
      _MIPSLV( nullptr )
    { _MIPSLV = new MIP; }

  //! @brief Destructor
  virtual ~MINLPBND
    ()
    {
      // Release the MIP solver of _SCQenv before _MIPSLV: both may hold a Gurobi
      // environment, and if _MIPSLV is deleted first, Gurobi process-global state is
      // freed before _SCQenv's destructor runs.
      _SCQenv.release_mip();
      delete _MIPSLV;
      delete _SCMenv;
    }

  //! @brief Copy constructor using deep-copy semantics for prepared MINLP state
  MINLPBND
    ( MINLPBND<T> const& src )
    : MINLPBND()
    { deep_copy_from( src ); }

  //! @brief Assignment operator using deep-copy semantics for prepared MINLP state
  MINLPBND<T>& operator=
    ( MINLPBND<T> const& src )
    {
      if( this != &src ) deep_copy_from( src );
      return *this;
    }

  //! @brief Deep-copy current reformulated MINLP state and options from another MINLPBND
  //!        Active runtime relaxation / solver state is intentionally reset.
  void deep_copy_from
    ( MINLPBND<T> const& src,
      bool const copy_stats = true,
      std::ostream& os = std::cout );

  //! @brief MINLPBND options
  struct Options
  : public MINLPREF<T>::Options
  {
    using MINLPREF<T>::Options::TIMELIMIT;
    using MINLPREF<T>::Options::DISPLEVEL;
    using MINLPREF<T>::Options::POLY;
    using typename MINLPREF<T>::Options::POLYREL;

    //! @brief Reset to the default options of a bounder in a complete search (mc::MINLGO, mc::MINLCP): the bounder of the presolve if <a>presolve</a>, else that of the search; with <a>reduced</a>, for a reduced-space search where variables are eliminated through invertible equality constraints; with <a>nonconvex</a>, for a relaxation that retains quadratic, nonlinear and disjunctive terms for the MIP solver
    void reset_search
      ( bool const presolve, bool const reduced=false, bool const nonconvex=false );

    //! @brief Reset options
    void reset
      ()
      {
        MINLPREF<T>::Options::reset();

        RELAXMETH               = { DRL };

        SUBSETDRL               = 0;
        SUBSETSCM               = 0;

        OBBTMIG                 = 1e-6;
        OBBTMAX                 = 5;
        OBBTTHRES               = 5e-2;
        OBBTBKOFF               = 1e-7;
        OBBTLIN                 = 1;
        OBBTCONT                = true;
        BKPTDELTA               = 0.;
        BKPTVARS                = ALLVARS;

        LINCTRSEP               = false;
        BCHPRIM                 = 0;

        SCMODPROP               = 3;
        SCMODCUTS               = 0;
        SCMODDMAX               = BASE_OPT::INF;
        SCMODEL.reset();
        SCMODEL.MIXED_IA        = true;
        SCMODEL.MIG_ATOL        = 1e-13; // compatibility with Gurobi
        
        POLIMG.reset();
        POLIMG.BREAKPOINT_TYPE  = PolImg<T>::Options::BIN;
        POLIMG.ALLOW_DISJ       = {};
        
        MIPSLV.reset();
        MIPSLV.SAFEBND          = MIP::SAFELP; // proven LP bounds in lower bounding and OBBT
        MIPSLV.DISPLEVEL        = 0;
        //MIPSLV.DUALRED        = 1;
        //MIPSLV.PRESOLVE       = 1;
        MIPSLV.TIMELIMIT        = TIMELIMIT;
        
        SCPOLY.reset();
      }

    //! @brief Constructor
    Options()
      { reset(); }

    //! @brief Assignment operator
    Options& operator=
      ( Options const& options )
      {
        MINLPREF<T>::Options::operator=( options );
        RELAXMETH     = options.RELAXMETH;
        SUBSETDRL     = options.SUBSETDRL;
        SUBSETSCM     = options.SUBSETSCM;
        OBBTMIG       = options.OBBTMIG;
        OBBTMAX       = options.OBBTMAX;
        OBBTTHRES     = options.OBBTTHRES;
        OBBTBKOFF     = options.OBBTBKOFF;
        OBBTLIN       = options.OBBTLIN;
        OBBTCONT      = options.OBBTCONT;
        BKPTDELTA     = options.BKPTDELTA;
        BKPTVARS      = options.BKPTVARS;
        LINCTRSEP     = options.LINCTRSEP;
        BCHPRIM       = options.BCHPRIM;
        SCMODPROP     = options.SCMODPROP;
        SCMODCUTS     = options.SCMODCUTS;
        SCMODDMAX     = options.SCMODDMAX;
        SCMODEL       = options.SCMODEL;
        POLIMG        = options.POLIMG;
        SCPOLY        = options.SCPOLY;
        MIPSLV        = options.MIPSLV;
        return *this ;
      }

    //! @brief Relaxation strategy
    enum RELAX{
      DRL=0,  //!< McCormick-derived polyhedral cuts
      DRLQ,   //!< McCormick-derived polyhedral and quadratic cuts
      SCDRL,  //!< Chebyshev-derived polyhedral cuts (controlled by parameters SCMODPROP and SCMODCUT)
      SCQ     //!< Chebyshev-derived polyhedral and quadratic cuts (controlled by parameters SCMODPROP and SCMODCUT)
    };

    //! @brief Options for the polynomial parts of the sparse Chebyshev models of the functions (relaxations SCDRL and SCQ): their monomials and the cuts of their quadratic forms
    struct SCPOLY_OPTIONS
    : public POLYREL
    {
      //! @brief Products of the basis functions of a monomial (see mc::SPolyBnd::monomial)
      typedef typename t_bnd::PRODUCT_TYPE PRODUCT_TYPE;
      static constexpr PRODUCT_TYPE BILINEAR    = t_bnd::BILINEAR;
      static constexpr PRODUCT_TYPE MULTILINEAR = t_bnd::MULTILINEAR;
      //! @brief Bases of the monomials (see mc::SPoly::Options)
      static constexpr int MONOM = t_poly::Options::MONOM;
      static constexpr int CHEB  = t_poly::Options::CHEB;

      //! @brief Reset options
      void reset
        ()
        {
          POLYREL::reset();
          this->SQUAD.BASIS = t_quad::Options::CHEB;
          this->SQUAD.ORDER = t_quad::Options::INC;
          this->SQUAD.REDUC = false;
          BASIS             = CHEB;
          SCALE             = true;
          PRODUCT           = BILINEAR;
        }

      //! @brief Constructor
      SCPOLY_OPTIONS()
        { reset(); }

      //! @brief Basis of the monomials that the cuts of SCDRL are linear in: CHEB, products of Chebyshev polynomials in the scaled variables of the models; MONOM, monomials, in the scaled variables with SCALE and in the model variables otherwise. The models are always propagated in the Chebyshev basis (SCMODEL) and converted afterwards; the basis of the quadratic forms of SCQ is SQUAD.BASIS, with the same meaning [Default: CHEB]
      int BASIS;
      //! @brief Whether the monomials of the monomial basis (BASIS for SCDRL, SQUAD.BASIS for SCQ) are in the variables scaled to [-1,1], rather than in the model variables. The model variables (SCALE off) are refused in this release, see MINLPBND::refused_options: a relaxation with them throws MINLPREF::Exceptions::OPTION [Default: true]
      bool SCALE;
      //! @brief How a monomial with three basis functions or more is relaxed by SCDRL. BILINEAR: a chain of binary products, each with its bilinear envelopes and a variable; the monomials share the partial products that they have in common, and these take breakpoints in refine_polrelax. MULTILINEAR: the envelopes of the multilinear term, where the ranges of the basis functions are all centred at zero, as those of the Chebyshev polynomials are, and the chain otherwise (see mc::FFSPoly::Options::PRODUCT). The monomials in the model variables (BASIS = MONOM without SCALE) are chains whatever this option: they are the expressions of the DAG, shared with the factors of the model [Default: BILINEAR]
      PRODUCT_TYPE PRODUCT;
    };

    //! @brief Relaxation methods
    std::set<RELAX> RELAXMETH;
    //! @brief Exclusion from decomposition-relaxation-linearization: 0: none; 1: non-polynomial functions; 2: polynomial functions
    unsigned SUBSETDRL;
    //! @brief Exclusion from Chebyshev model: 0: none; 1: non-polynomial functions; 2: polynomial functions
    unsigned SUBSETSCM;
    //! @brief Minimum variable range for application of bounds tighteneting
    double   OBBTMIG;
    //! @brief Maximum rounds of optimization-based bounds tighteneting
    unsigned OBBTMAX;
    //! @brief Threshold for repeating optimization-based bounds tighteneting (minimum relative reduction in any variable)
    double   OBBTTHRES;
    //! @brief Backoff of tightened variable bounds to compensate for numerical errors
    double   OBBTBKOFF;
    //! @brief Whether to apply optimization-based bounds tighteneting on: 0: linear constraints only; 1: linear constraints first; 2: joint linear & nonlinear constraints
    unsigned OBBTLIN;
    //! @brief Whether to relax binary/integer variables as continuous during optimization-based bounds tighteneting
    bool     OBBTCONT;
    //! @brief Variables given breakpoints by refine_polrelax
    enum BKPT_VARS{
      ALLVARS=0,  //!< Every variable of the polyhedral image that takes part in cuts, intermediate factors of the DAG and monomials of the polynomial relaxations (DRLQ, SCDRL, SCQ) included
      MODELVARS,  //!< Variables of the reformulated model only: original, lifted and auxiliary variables
      ORIGVARS    //!< Variables of the original model only
    };
    //! @brief Breakpoints added by refine_polrelax around the point of the relaxation: besides the point itself, at the point -/+ width/BKPTDELTA, where width is that of the interval between breakpoints that holds the point (as in the adaptive partitioning of Nagarajan et al., 2019); 0 for the point only [Default: 0]
    double   BKPTDELTA;
    //! @brief Variables given breakpoints by refine_polrelax (BKPT_VARS) [Default: ALLVARS]
    int      BKPTVARS;
    //! @brief Whether to separate linear constraints prior to relaxation
    bool     LINCTRSEP;
    //! @brief Set higher branch priority to primary variables (e.g. over auxiliary variables in quadratization)
    unsigned BCHPRIM;
    //! @brief Chebyhev model propagation order (0: no propag.)
    unsigned SCMODPROP;
    //! @brief Chebyhev model cut order (0: same as propag.)
    unsigned SCMODCUTS;
    //! @brief Chebyhev model maximum diameter for cut generation
    double   SCMODDMAX;
    //! @brief CModel options
    typename SCModel<T>::Options SCMODEL;
    //! @brief PolImg (polyhedral relaxation) options
    typename PolImg<T>::Options POLIMG;
    //! @brief Options for the polynomial parts of the Chebyshev models: monomials of SCDRL (SCPOLY.BASIS, SCPOLY.SCALE, SCPOLY.PRODUCT), quadratisation of SCQ (SCPOLY.SQUAD, incl. its basis SCPOLY.SQUAD.BASIS) and cuts of its quadratic forms (SCPOLY.DCCUTS, SCPOLY.DCTOL, SCPOLY.DCMAXRATIO, SCPOLY.PSDCUTS)
    SCPOLY_OPTIONS SCPOLY;
    //! @brief MIPSLV (mixed-integer optimization) options, incl. the solver in MIPSLV.SOLVER -- with safe bounds MIPSLV.SAFEBND = SAFELP by default (proven bounds of the LP relaxations and of the bound tightening LPs, backed-off bounds of the MIP relaxations), see mc::MIPSLV
    typename MIP::Options MIPSLV;

    //! @brief Display
    void display
      ( std::ostream& out=std::cout )
      const;
  } options;

  //! @brief MINLPBND computational statistics
  struct Stats
  : MINLPREF<T>::Stats
  {
    using MINLPREF<T>::Stats::start;
    using MINLPREF<T>::Stats::walltime;
    using MINLPREF<T>::Stats::to_time;

    //! @brief Reset statistics
    void reset()
      { walltime_cprop = walltime_polimg = walltime_setmip = walltime_slvmip =
        std::chrono::microseconds(0); total_slvmip = 0; }
    //! @brief Display statistics
    void display
      ( std::ostream& os = std::cout )
      const
      { os << std::fixed << std::setprecision(2) << std::right
           << std::endl
           << "#  WALL-CLOCK TIMES" << std::endl
           << "#  CTR PROPAG: " << std::setw(10) << to_time( walltime_cprop )  << " SEC" << std::endl
           << "#  POL IMAGE:  " << std::setw(10) << to_time( walltime_polimg ) << " SEC" << std::endl
           << "#  MIP SETUP:  " << std::setw(10) << to_time( walltime_setmip ) << " SEC" << std::endl
           << "#  MIP SOLVE:  " << std::setw(10) << to_time( walltime_slvmip ) << " SEC, "
                                << total_slvmip << " PROBLEMS" << std::endl   << std::endl; }
    //! @brief Cumulated wall-clock time for constraint propagation (in microseconds)
    std::chrono::microseconds walltime_cprop;
    //! @brief Cumulated wall-clock time for polyhedral relaxation construction (in microseconds)
    std::chrono::microseconds walltime_polimg;
    //! @brief Cumulated wall-clock time for setting-up MIP model (in microseconds)
    std::chrono::microseconds walltime_setmip;
    //! @brief Cumulated wall-clock time for solving MIP model (in microseconds)
    std::chrono::microseconds walltime_slvmip;
    //! @brief Total number of MIP model solves
    unsigned total_slvmip;
  } stats;

  //! @brief Setup optimization model before bounding
  void setup
    ( std::ostream& os=std::cout );

  //! @brief Propagate bounds, starting with variable subdomain <a>Xbnd</a>, with optional model constants <a>Pval</a>, for the incumbent value <a>Finc</a>, and using the options specified in <a>MINLPREF::Options::CPMAX</a> and <a>MINLPREF::Options::CPTHRES</a> -- returns updated variable bounds <a>X</a>
  bool propagate_bounds
    ( T const* Xbnd=nullptr, double const* Pval=nullptr, double const* Finc=nullptr,
      const bool resetbnd=true, std::ostream& os=std::cout )
    {
      auto tstart = stats.start();
      bool flag = MINLPREF<T>::propagate_bounds( Xbnd, Pval, Finc, resetbnd, os );
      stats.walltime_cprop += stats.walltime( tstart );
      return flag;
    }

  //! @brief Set polyhedral relaxation
  void init_polrelax
    ();

  //! @brief Update polyhedral relaxation cuts
  void update_polrelax
    ( unsigned const addcut=2, bool const contcuts=false, bool const resetcut=true );

  //! @brief Refine the polyhedral relaxation by adding breakpoints to the variables selected by
  //!        options.BKPTVARS: at the point of the last relaxation (and around it with
  //!        options.BKPTDELTA), and at the point <a>Xinc</a> of the original variables if given.
  //!        If none of these is new, the widest interval between breakpoints of each variable is
  //!        bisected. Returns the number of breakpoints added, 0 only if every interval is too
  //!        narrow to be divided. The variables that take part in cuts include the monomials of the
  //!        polynomial relaxations (DRLQ, SCDRL, SCQ), which keep their breakpoints from a
  //!        relaxation to the next, and the variables that these monomials are in: the model
  //!        variables, or with SCDRL and SCQ the scaled variables of the Chebyshev models
  unsigned refine_polrelax
    ( double const* Xinc=nullptr, bool const resetcuts=true );

  //! @brief Violation scores of the model variables at the point of the last relaxation, for the
  //!        selection of a branching variable. The violation of a nonlinear operation w = f(y) of the
  //!        DAG that has cuts in the polyhedral image is |w - f(y)|, at the values of w and of its
  //!        operands y in the relaxation; it is shared among the model variables that the operands
  //!        depend on -- through their expressions for the lifted and eliminated variables --, in
  //!        equal parts with <a>width</a> false, or in proportion to their widths relative to
  //!        <a>Xroot</a> otherwise, a variable of zero width taking no share. The scores are the sums
  //!        of the shares, divided by the largest one; a variable without violation has no score.
  //!        Returns false where the last relaxation has no solution or no operation is violated beyond
  //!        Options::MIPSLV::FEASTOL (relative to |f(y)| if larger than 1). The operations relaxed
  //!        through the DAG are scored: those of the relaxation method DRL, and of DRLQ for the
  //!        functions without quadratic form; not the monomials of DRLQ, SCDRL and SCQ. An external
  //!        operation w = F(y) -- the mc::FFDAGEXT operation of the reduced model, a neural network
  //!        -- is scored result by result, whatever its relaxation: the violation |w_j - F_j(y)| of
  //!        result j is shared among the model variables behind the operands that F_j depends on
  //!        nonlinearly, or behind all those it depends on if none is, or behind all the operands if
  //!        the operation does not give its dependencies; what the operation holds inside is not
  //!        scored
  bool violation_scores
    ( std::map<unsigned,double>& scores, T const* Xroot=nullptr, bool const width=true );

  //! @brief Scores of integer variables by probing, with the violation scores <a>scores</a> of the
  //!        model variables in the subdomain <a>X</a> (see violation_scores). An integer variable is
  //!        in no violated operation where it only switches other variables through linear
  //!        constraints, yet splitting it may narrow the variables that are: for each variable of
  //!        <a>cand</a> that is integer and not fixed in <a>X</a>, the two halves of its range are
  //!        propagated through the constraints in turn (constraint propagation only, with the
  //!        incumbent value <a>Finc</a>), and its score is the share of the violation scores that
  //!        the propagation removes, sum_k s_k (1 - w'_k/w_k) with w_k the width of variable k in
  //!        <a>X</a> and w'_k after propagation, averaged over the two halves; a half found
  //!        infeasible removes all of it. A variable that is not probed keeps half its violation
  //!        score, for the bisection of its own range. The scores are divided by the largest one.
  //!        Returns the number of propagations; the bounds held by the bounder are left as they were
  unsigned probing_scores
    ( std::map<unsigned,double>& scores, std::set<unsigned> const& cand, T const* X,
      double const* Pval=nullptr, double const* Finc=nullptr );

  //! @brief Setup and solve model relaxation in the variable subdomain <a>Xbnd</a>, with optional model constants <a>Pval</a>, for the incumbent value <a>Finc</a> at point <a>Xinc</a>, and applying <a>nref</a> breakpoint refinements
  int relax_model
    ( T const* Xbnd=nullptr, double const* Pval=nullptr, double const* Finc=nullptr,
      double const* Xinc=nullptr, unsigned const nref=0, bool const resetbnd=true,
      bool const reinit=true, std::string const gmsfile="", std::ostream& os=std::cout );

  //! @brief Setup and solve model relaxation in the variable subdomain <a>Xbnd</a> at a given point <a>Xval</a>, with optional model constants <a>Pval</a>, for the incumbent value <a>Finc</a> at point <a>Xinc</a>, and applying <a>nref</a> breakpoint refinements
  int relax_eval
    ( double const* Xval, T const* Xbnd=nullptr, double const* Pval=nullptr, double const* Finc=nullptr,
      double const* Xinc=nullptr, unsigned const nref=0, bool const resetbnd=true,
      bool const reinit=true, std::ostream& os=std::cout );

  //! @brief Setup and solve bound reduction problems using polyhedral relaxations of optimization model, starting with variable subdomain <a>Xbnd</a>, with optional model constants <a>Pval</a>, for the incumbent value <a>Finc</a>, and using the options specified in <a>MINLPBND::Options::OBBTMAX</a> and <a>MINLPBND::Options::OBBTTHRES</a> -- returns updated variable bounds <a>X</a>, and number of iterative refinements <a>nred</a>
  int reduce_bounds
    ( unsigned& nred, T* Xbnd=nullptr, double const* Pval=nullptr, double const* Finc=nullptr,
      bool const resetbnd=true, bool const reinit=true );

  //! @brief Enclose the range of the model functions over the variable subdomain <a>Xbnd</a>, with optional model constants <a>Pval</a>, by forward evaluation in interval arithmetic and, with <a>scmord</a> > 0, in sparse Chebyshev model arithmetic of that order for the functions in <a>Fndx</a> (all the functions if null); the two enclosures of a function are intersected. The ranges the functions are constrained to play no part. A function that cannot be evaluated has enclosure [-BASE_OPT::INF,BASE_OPT::INF]. If <a>Xenc</a> is given, it returns the subdomain of the original variables within their declared bounds, where the range of a variable eliminated by eliminate_invertible_constraints encloses its expression in the other variables. Returns false, leaving <a>Fenc</a> and <a>Xenc</a> unchanged, if the subdomain is empty within the declared variable bounds
  bool enclose_functions
    ( std::vector<T>& Fenc, T const* Xbnd=nullptr, double const* Pval=nullptr,
      unsigned const scmord=0, std::set<unsigned> const* Fndx=nullptr,
      std::vector<T>* Xenc=nullptr );

  //! @brief Bound function <a>iF</a> of the model from above (<a>uplo</a> true) or from below over the variable subdomain <a>Xbnd</a>, with optional model constants <a>Pval</a>, by maximising or minimising its polyhedral relaxation with the ranges of all the functions ignored: the bound holds at every point of the subdomain, whether or not it satisfies the constraints. With <a>setup</a> false, the relaxation of the previous call is solved again for another function or direction, and <a>Xbnd</a>, <a>Pval</a>, <a>reinit</a> are not used. The bound is returned in <a>Fbnd</a> when the status returned is MIP::OPTIMAL or MIP::SUBOPTIMAL -- proven for an LP relaxation with the safe bounds of options.MIPSLV.SAFEBND -- and the point of the relaxation, for the original variables, in <a>Xsol</a> if given (left empty without a solution)
  int bound_function
    ( unsigned const iF, bool const uplo, double& Fbnd, T const* Xbnd=nullptr,
      double const* Pval=nullptr, bool const setup=true, bool const reinit=true,
      std::vector<double>* Xsol=nullptr );

  //! @brief Value of function <a>iF</a> of the model at the point <a>Xval</a> of the original variables, with optional model constants <a>Pval</a> -- NaN if it cannot be evaluated
  double eval_function
    ( unsigned const iF, double const* Xval, double const* Pval=nullptr );

  //! @brief Reduce the model: constraint propagation from the subdomain <a>Xbnd</a> of the original variables (their declared bounds if null), with optional model constants <a>Pval</a>, then, with <a>level</a> 1 or 2, elimination of variables through invertible equality constraints for a reduced-space search. On return, <a>Xbnd</a> holds the propagated bounds. Returns false if constraint propagation finds the model infeasible, in which case nothing is eliminated
  bool reduce_model
    ( int const level, T* Xbnd=nullptr, double const* Pval=nullptr, std::ostream& os=std::cout );

  //! @brief Reformulate the model by <a>level</a> -- -1 (or below): none, the model as it is read; 0: the polynomial subexpressions written back in their monomials, with their factors kept and without auxiliary variable nor constraint, so that a monomial written in several places is one node of the DAG, and the linear functions flattened -- level 1 with options.SLIFT.NOAUXIL, whatever that option holds; 1: lifting of polynomial subexpressions preserving factorization, then flattening of the linear, quadratic and polynomial functions; 2: as 1, with quadratization of the polynomial functions; 3: as 1, without preserving factorization and with lifting of divisions; 4: as 3, with quadratization. With options.SLIFT.NOAUXIL, the lifting of levels 1 to 4 introduces no auxiliary variable nor constraint either: the polynomial subexpressions are written back in their monomials, with the factors kept (levels 1, 2) or expanded (3, 4), and the quadratic and polynomial functions are not flattened after it. Then, unless <a>redcuts</a> is 0, search and append reduction constraints of order |<a>redcuts</a>|, with divisions if <a>redcuts</a> < 0: this sets options.SRED.ORDER and options.SRED.NODIV. options.TIMELIMIT is the time allowed for the whole, and holds the time left on return
  void reformulate_model
    ( int const level, int const redcuts=0, std::ostream& os=std::cout );

    //! @brief Test whether all variables of a given type are bounded
  bool bounded_domain
    ( double const& maxdiam, FFDep::TYPE const type )
    const;

  //! @brief Get const pointer to MIP solver
  MIP const* relax_solver
    ()
    const
    { return _MIPSLV; }

  //! @brief Get non-const pointer to MIP solver
  MIP * relax_solver
    ()
    { return _MIPSLV; }

  //! @brief Reason for which the setting <a>opt</a> of the options is refused, empty if it is not. Refused in this release: the Chebyshev models converted to the monomial basis in the model variables -- SCPOLY.BASIS = MONOM with the method SCDRL, or SCPOLY.SQUAD.BASIS = MONOM with the method SCQ, and SCPOLY.SCALE off. MC++ 5.2.1 returns a wrong polynomial for a model in several variables there (corrected in MC++ 5.2.2)
  static std::string refused_options
    ( Options const& opt );

private:

  //! @brief Update MINLPREF baseclass options
  virtual void _update_options
    ();

  //! @brief Time point to enable TIMELIMIT option
  //std::chrono::time_point<std::chrono::system_clock> _tstart;

  //! @brief Setup and solve model relaxation in the variable subdomain <a>Xbnd</a> at a given point <a>Xval</a>, with optional model constants <a>Pval</a>, for the incumbent value <a>Finc</a> at point <a>Xinc</a>, and applying <a>nref</a> breakpoint refinements
  int _solve_relax
    ( double const* Xval, T const* Xbnd, double const* Pval, double const* Finc,
      double const* Xinc, unsigned const nref, bool const resetbnd,
      bool const reinit, std::string const gmsfile, std::ostream& os );

  //! @brief Test if bounds are tight
  bool _tight
    ();

 //! @brief Tighten variable bounds in optimization model using polyhedral relaxation
  int _reduce
    ();
  //! @brief Solve bound reduction problem for lower/upper <a>uplo</a> bound on variable <a>ix</a>
  int _reduce
    ( unsigned const ix, bool const uplo );

  //! @brief Set model linear cuts
  void _set_cuts_LIN
   ();

  //! @brief Whether an operation of the DAG is scored by violation_scores: nonlinear in its operands
  static bool _scored_operation
    ( FFOp const* pop );
  //! @brief Value of an operation of the DAG at the values <a>yval</a> of its operands, in <a>fval</a>;
  //!        false if it cannot be evaluated or is not finite
  bool _eval_operation
    ( FFOp const* pop, std::vector<double>& yval, double& fval )
    const;
  //! @brief Values <a>fval</a> of the results of an external operation of the DAG at the values
  //!        <a>yval</a> of its operands, and for each result the positions <a>ydep</a> of the operands
  //!        it depends on nonlinearly -- of those it depends on if none is, and of all the operands if
  //!        the operation is not evaluated in mc::FFDep; false if it cannot be evaluated
  bool _eval_external
    ( FFOp const* pop, std::vector<double>& yval, std::vector<double>& fval,
      std::vector<std::set<unsigned>>& ydep )
    const;

  //! @brief Set model McCormick-derived cuts
  void _set_cuts_DRL
    ( bool const SQuadCuts );

  //! @brief Set model Chebyshev-derived cuts
  void _set_cuts_SCM
    ( bool const SQuadCuts );

  //! @brief Set the variables of the monomials <a>monomials</a> -- a set of monomials or a coefficient map, in basis <a>BASIS</a> and in the scaled variables of the Chebyshev models if <a>SCALED</a> -- in the polyhedral image, with the cuts of their basis functions and products if <a>relax</a>
  template <typename MON>
  void _set_mon
    ( MON const& monomials, int const BASIS, bool const SCALED, bool const relax );

  //! @brief Record the variables of the monomials of the current relaxation method as taking part in cuts
  void _record_mon
    ();

  //! @brief Append cuts for quadratic form in polynomial image
  void _set_cuts_SQ
    ( t_quad& SQenv, std::set<unsigned> const& ndxF, bool const chkrem,
      typename Options::POLYREL const& POLYOPT );

  //! @brief Append cuts for Chebyshev models in polynomial image
  void _set_cuts_SCDRL
    ( std::set<unsigned> const& ndxF );

  //! @brief Get the DAG variable of monomial <a>mon</a> from the monomial map <a>*_pXmon</a> of the current relaxation method, or add one to the map if absent: a free variable, or the expression of the monomial in the model variables if <a>indag</a>
  FFVar const& _get_mon
    ( t_mon const& mon, bool const indag );

  //! @brief Monomial of an entry in a set of monomials or in a coefficient map
  static t_mon const& _mon_of
    ( t_mon const& mon )
    { return mon; }
  template <typename C>
  static t_mon const& _mon_of
    ( std::pair<t_mon const,C> const& moncoef )
    { return moncoef.first; }

  //! @brief Options of the cuts for quadratic forms in the monomials (mc::SPolyBnd), from those of a polynomial relaxation
  typename t_bnd::QuadOptions _quadcuts_options
    ( typename Options::POLYREL const& POLYOPT, bool const DC )
    const;

  //! @brief Function computing Hausdorff distance between intervals
  template <typename U> static double _dH
    ( U const& X, U const& Y );
  //! @brief Function computing relative reduction between interval vectors
  template <typename U> static double _reducrel
    ( unsigned const n, U const* Xred, U const* X );
  //! @brief Function computing relative reduction between interval vectors
  template <typename U> static double _reducrel
    ( unsigned const n, U const* Xred, const U*X, U const* X0 );
};

template <typename T>
inline void
MINLPBND<T>::deep_copy_from
( MINLPBND<T> const& src, bool const copy_stats, std::ostream& os )
{
  if( this == &src ) return;

  MINLPREF<T>::deep_copy_from( src, os );

  options = src.options;
  MINLPREF<T>::options = options;

  if( copy_stats ) stats = src.stats;
  else             stats.reset();

  // Reset transient relaxation runtime state. This avoids sharing any
  // active solver/model handles across threads while preserving the
  // prepared reformulated MINLP held in the MINLPREF base class.
  _SCQenv = t_quad();
  _Xmonmeth.clear();
  _pXmon = nullptr;
  _Xmonpart.clear();
  _Xmonlink.clear();

  _POLenv.reset();
  _POLenv.options = options.POLIMG;
  _POLPvar.clear();
  _POLXvar.clear();
  _POLXop.clear();
  _POLXmon.clear();
  _POLXprodmon.clear();
  _POLFvar.clear();
  _POLwk.clear();

  if( _SCMenv ){
    delete _SCMenv;
    _SCMenv = nullptr;
  }
  _SCMXvar.clear();
  _SCMFvar.clear();
  _SCMwk.clear();

  if( _MIPSLV ) delete _MIPSLV;
  _MIPSLV = new MIP;
  _MIPSLV->options = options.MIPSLV;
}

template <typename T>
inline void
MINLPBND<T>::setup
( std::ostream& os )
{
  MINLPREF<T>::options = options;
  MINLPREF<T>::setup( os );
  stats.reset();
}

template <typename T>
inline void
MINLPBND<T>::_update_options
()
{
  MINLPREF<T>::options = options;
  //stats.reset();
}

template <typename T>
inline std::string
MINLPBND<T>::refused_options
( Options const& opt )
{
  if( !opt.SCPOLY.SCALE
   && ( ( opt.RELAXMETH.count( Options::SCDRL ) && opt.SCPOLY.BASIS == t_quad::Options::MONOM )
     || ( opt.RELAXMETH.count( Options::SCQ ) && opt.SCPOLY.SQUAD.BASIS == t_quad::Options::MONOM ) ) )
    return "the Chebyshev models in the monomial basis need the scaled variables in this release -- set SCPOLY.SCALE"
           " (key MINLPBND.SCPOLYSCALE = 1 in an option file of MINLGO), or keep the Chebyshev basis: MC++ 5.2.1"
           " converts a model in several variables to the model variables wrongly";
  return std::string();
}

template <typename T>
inline bool
MINLPBND<T>::bounded_domain
( double const& maxdiam, FFDep::TYPE const type )
const
{
  switch( type ){
    case FFDep::L: for( auto i : _Xlin  ) if( Op<T>::diam( _Xbnd[i] ) >= maxdiam ) return false; break;
    case FFDep::Q: for( auto i : _Xquad ) if( Op<T>::diam( _Xbnd[i] ) >= maxdiam ) return false; break;
    case FFDep::P: for( auto i : _Xpol  ) if( Op<T>::diam( _Xbnd[i] ) >= maxdiam ) return false; break;
    case FFDep::R:
    case FFDep::N: for( auto i : _Xgal  ) if( Op<T>::diam( _Xbnd[i] ) >= maxdiam ) return false; break;
  }
  return true;
}

template <typename T>
inline void
MINLPBND<T>::Options::reset_search
( bool const presolve, bool const reduced, bool const nonconvex )
{
  Options& O = *this;

  // Relaxation
  O.reset();
  O.LINCTRSEP                 = 1;
  O.RELAXMETH                 = { O.DRL };
  O.SUBSETDRL                 = O.SUBSETSCM = 0;

  // Quadratic, nonlinear and disjunctive terms are retained for the MIP solver in a nonconvex
  // Relaxation only, and never in presolve
  if( !presolve && nonconvex ){
    O.POLIMG.ALLOW_QUAD                                    = 1;
    O.POLIMG.ALLOW_NLIN                                    = { FFOp::IPOW, FFOp::DPOW, FFOp::CHEB, FFOp::SQRT, FFOp::EXP,  FFOp::LOG,
                                                                        FFOp::COS,  FFOp::SIN,  FFOp::TAN,  FFOp::ACOS, FFOp::ASIN, FFOp::ATAN, 
                                                                        FFOp::TANH }; //FFOp::FABS, FFOp::MINF, FFOp::MAXF };
    O.POLIMG.ALLOW_DISJ                                    = { FFOp::FABS, FFOp::FSTEP, FFOp::MINF, FFOp::MAXF };
  }
  else{
    O.POLIMG.ALLOW_QUAD                                    = 0;
    O.POLIMG.ALLOW_NLIN                                    = {};
    O.POLIMG.ALLOW_DISJ                                    = {};
  }
  O.POLIMG.AGGREG_LQ          = 1;
  O.POLIMG.SANDWICH_RTOL      = 1e-3;
  O.POLIMG.SANDWICH_MAXCUT    = 5;
  O.POLIMG.SANDWICH_ADDBKPT   = 1;
  O.BCHPRIM                   = 0;

  // Bound tightening and constraint propagation
  O.OBBTLIN                   = ( presolve? 1: 2 );
  O.OBBTCONT                  = 1;
  O.OBBTMAX                   = 2;
  O.OBBTTHRES                 = 2e-1;
  O.OBBTBKOFF                 = 1e-7;
  O.OBBTMIG                   = 1e-6;
  O.CPMAX                     = 20;
  O.CPTHRES                   = 1e-10;
  O.NCOCUTS                   = 0;
  O.NCOADIFF                  = O.FSA;
  O.DISPLEVEL                 = 1;

  // Elimination of variables
  O.ELIMDISCR                 = 0;
  // Reduced space: an elimination only where the inverse is unique over the variable ranges, which also
  // Refuses quotients by an expression whose range contains zero
  O.ELIMGSBND                 = ( reduced? 1: 0 );
  O.ELIMLINCTR                = 0;
  O.ELIMLINPREF               = 1;
  if( !reduced ){
    O.SELIM.ELIMLIN             = 1;
    O.SELIM.ELIMMLIN            = 0;
    O.SELIM.ELIMNLIN            = {};
  }
  else{
    O.SELIM.ELIMLIN             = 1;
    O.SELIM.ELIMMLIN            = 1;
    O.SELIM.ELIMNLIN            = { mc::FFInv::Options::INV, mc::FFInv::Options::SQRT, mc::FFInv::Options::EXP, mc::FFInv::Options::LOG, mc::FFInv::Options::RPOW };
  }
  O.OPELIM.RELAX              = { O.OPELIM.MC };
  O.OPELIM.SBLIN              = 0;
  O.OPELIM.SBSEED             = 42;
  O.OPELIM.SCMODORD           = 3;
  O.OPELIM.SCBERNORD          = 0;
  O.OPELIM.PWCDIV             = 16;
  O.OPELIM.PWCREL             = 0;
  O.OPELIM.PWCSLOPE           = 1;
  O.OPELIM.PWCSHADOW          = 1;
  O.OPELIM.PWLINI             = 16;
  O.OPELIM.PWLMAX             = 16;
  O.OPELIM.PWLREL             = 0;
  O.OPELIM.PWLSHADOW          = 1;

  // Lifting, reduction constraints, quadratization
  O.SLIFT.LIFTDIV             = 0;
  O.SLIFT.LIFTIPOW            = 0;
  O.SLIFT.KEEPFACT            = 1;

  O.REDELIM                   = 0;
  O.SRED.ORDER                = 1;

  O.SCPOLY.SCALE              = 0;
  O.SCMODPROP                 = 15;
  O.SCMODEL.MIG_ATOL          = 1e-10;
  O.SCMODEL.MIG_RTOL          = 1e-10;

  O.POLY.SQUAD.BASIS          = O.POLY.SQUAD.MONOM;
  O.POLY.SQUAD.ORDER          = O.POLY.SQUAD.DEC;
  O.POLY.SQUAD.PREPROC        = 1;
  O.POLY.SQUAD.REDUC          = 0;
  O.POLY.SQUADOPTIM           = 0;
  O.POLY.PSDCUTS              = 0;
  O.POLY.DCCUTS               = 0;
  O.SCPOLY.PSDCUTS            = 0;
  O.SCPOLY.DCCUTS             = 0;

  // The common options of the MIP solver (safe bounds: the default, SAFELP),
  // Then those of each MIP solver
  O.MIPSLV.MIPRELGAP          = 1e-3;
  O.MIPSLV.MIPABSGAP          = 1e-5;
  O.MIPSLV.DISPLEVEL          = ( !presolve && nonconvex? 1: 0 );
  O.MIPSLV.OUTPUTFILE         = "";
  O.MIPSLV.THREADS            = 0;
#ifdef CANON__USE_GUROBI
  O.MIPSLV.GUROBI.PRESOLVE    = -1;
  O.MIPSLV.GUROBI.LPWARMSTART = 2;
  O.MIPSLV.GUROBI.FUNCNONLINEAR = 1;
  O.MIPSLV.GUROBI.FUNCMAXVAL  = 1e6;
  O.MIPSLV.GUROBI.PWLRELGAP   = 1e-5;
  O.MIPSLV.GUROBI.OBBT        = -1;
  O.MIPSLV.GUROBI.HEURISTICS  = 5e-2;
  O.MIPSLV.GUROBI.QCPEQFACTOR = 1;
  O.MIPSLV.GUROBI.SCALEFLAG   = -1;
  O.MIPSLV.GUROBI.MIPFOCUS    = 0;
  O.MIPSLV.GUROBI.NUMERICFOCUS = 0;
#endif
#ifdef CANON__USE_CPLEX
  O.MIPSLV.CPLEX.PRESOLVE     = true;
  O.MIPSLV.CPLEX.MIPFOCUS     = 0;
  O.MIPSLV.CPLEX.NUMERICFOCUS = false;
#endif
}

template <typename T>
inline bool
MINLPBND<T>::reduce_model
( int const level, T* X, double const* Pval, std::ostream& os )
{
  // Domain contraction for both linear and nonlinear constraints
  if( !propagate_bounds( X, Pval, nullptr, true, os ) ) return false;
  for( unsigned i=0; X && i<_nX0; i++ ) X[i] = _Xbnd[i];

  // Elimination of variables
  if( level >= 1 && level <= 2 )
    eliminate_invertible_constraints( true, os );
  return true;
}

template <typename T>
inline void
MINLPBND<T>::reformulate_model
( int const level, int const redcuts, std::ostream& os )
{
  auto const tstart = stats.start();
  double const timelimit = options.TIMELIMIT;

  // Lifting & quadratization & flattening. Level 0 is level 1 without auxiliary variables
  // (SLIFT.NOAUXIL, set for this call only): the model as it is written, in a single form
  if( level >= 0 && level <= 4 ){
    struct Restore{ bool& ref; bool const val; ~Restore(){ ref = val; } }
      restore{ options.SLIFT.NOAUXIL, options.SLIFT.NOAUXIL };
    if( level == 0 ) options.SLIFT.NOAUXIL = true;
    if( level <= 2 ){
      options.SLIFT.LIFTDIV  = 0;
      options.SLIFT.LIFTIPOW = 0;
      options.SLIFT.KEEPFACT = 1;
    }
    else{
      options.SLIFT.LIFTDIV  = 1;
      options.SLIFT.LIFTIPOW = 0;
      options.SLIFT.KEEPFACT = 0;
    }
    lift_polynomial_subexpressions( true, os );
    flatten_linear_functions( true );
    if( level == 2 || level == 4 )
      quadratize_polynomial_functions( true, os );
    // Without auxiliary variables (SLIFT.NOAUXIL), the lifting has written the polynomial
    // subexpressions back in their monomials, with their factors kept at levels 0 to 2 and
    // expanded at levels 3 and 4: flattening the functions would expand the factors kept, which no
    // auxiliary variable stands for
    else if( !options.SLIFT.NOAUXIL ){
      flatten_quadratic_functions( true );
      flatten_polynomial_functions( true );
    }
  }

  // Search for reduction constraints, in the time left: of order |redcuts|, with divisions if
  // redcuts < 0
  options.TIMELIMIT = timelimit - stats.to_time( stats.walltime( tstart ) );
  if( redcuts ){
    options.SRED.ORDER = ( redcuts > 0? redcuts: -redcuts );
    options.SRED.NODIV = ( redcuts > 0 );
    this->append_reduction_constraints( true, os );
  }
}

template <typename T>
inline bool
MINLPBND<T>::enclose_functions
( std::vector<T>& Fenc, T const* X, double const* Pval, unsigned const scmord,
  std::set<unsigned> const* Fndx, std::vector<T>* Xenc )
{
  if( !_issetup ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::SETUP );
  if( _nP && !Pval && _Pval.size() != _nP )
    throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::PARAM );

  // Variable bounds: the subdomain within the declared bounds, lifted variables from their expressions
  if( !update_bounds( X, Pval, nullptr, true ) ) return false;

  // Interval enclosures
  std::vector<T> Fval( _nF, T( -BASE_OPT::INF, BASE_OPT::INF ) );
  for( unsigned j=0; j<_nF; j++ ){
    try{
      T Fj;
      if( _nP ) _dag->eval( this->_Fops[j], _Iwk, 1, &_Fvar[j], &Fj, _nX, _Xvar.data(), _Xbnd.data(),
                            _nP, _Pvar.data(), _Pbnd.data() );
      else      _dag->eval( this->_Fops[j], _Iwk, 1, &_Fvar[j], &Fj, _nX, _Xvar.data(), _Xbnd.data() );
      if( Op<T>::l(Fj) <= Op<T>::u(Fj) ) Fval[j] = Fj; // not NaN
    }
    catch(...){}
  }

  // Sparse Chebyshev model enclosures
  if( scmord ){
    SCModel<T> SCMenv( scmord );
    SCMenv.options = options.SCMODEL;
    std::vector<SCVar<T>> SCMXvar( _nX ), SCMPvar( _nP ), SCMwk;
    for( unsigned i=0; i<_nX; i++ ){
      SCMXvar[i].set( &SCMenv, i, _Xbnd[i] );
      if( SCMenv.scalvar().at(i) <= options.SCMODEL.MIG_ATOL )
        SCMXvar[i] = _Xbnd[i];
    }
    for( unsigned i=0; i<_nP; i++ ) SCMPvar[i] = _Pval[i];

    for( unsigned j=0; j<_nF; j++ ){
      if( Fndx && !Fndx->count( j ) ) continue;
      try{
        SCVar<T> Fj;
        if( _nP ) _dag->eval( this->_Fops[j], SCMwk, 1, &_Fvar[j], &Fj, _nX, _Xvar.data(), SCMXvar.data(),
                              _nP, _Pvar.data(), SCMPvar.data() );
        else      _dag->eval( this->_Fops[j], SCMwk, 1, &_Fvar[j], &Fj, _nX, _Xvar.data(), SCMXvar.data() );
        T const Bj = Fj.B();
        T Ij;
        if( Op<T>::l(Bj) <= Op<T>::u(Bj) && Op<T>::inter( Ij, Bj, Fval[j] ) ) Fval[j] = Ij;
      }
      catch(...){}
    }
  }

  // Subdomain of the original variables, the eliminated ones from their expressions
  if( Xenc ){
    std::vector<T> Xval( _Xbnd.begin(), _Xbnd.begin()+_nX0 );
    for( auto const& [i,Fi] : _Xelim ){
      if( i >= _nX0 ) continue;
      try{
        T Xi;
        auto sgi = _dag->subgraph( 1, &Fi );
        if( _nP ) _dag->eval( sgi, _Iwk, 1, &Fi, &Xi, _nX, _Xvar.data(), _Xbnd.data(), _nP, _Pvar.data(), _Pbnd.data() );
        else      _dag->eval( sgi, _Iwk, 1, &Fi, &Xi, _nX, _Xvar.data(), _Xbnd.data() );
        T Ii;
        if( Op<T>::l(Xi) <= Op<T>::u(Xi) && Op<T>::inter( Ii, Xi, Xval[i] ) ) Xval[i] = Ii;
      }
      catch(...){}
    }
    Xenc->swap( Xval );
  }

  Fenc.swap( Fval );
  return true;
}

template <typename T>
inline int
MINLPBND<T>::bound_function
( unsigned const iF, bool const uplo, double& Fbnd, T const* X, double const* Pval,
  bool const setup, bool const reinit, std::vector<double>* Xsol )
{
  if( !_issetup ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::SETUP );
  if( iF >= _nF ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::INTERN );
  _tstart = stats.start();
  if( Xsol ) Xsol->clear();

  if( setup ){
    if( _nP && !Pval ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::PARAM );

    // The function ranges are freed while the relaxation is set up: the bounds are then propagated
    // forward only, and the relaxation holds every point of the subdomain
    std::vector<double> Flow( _nF, -BASE_OPT::INF ), Fupp( _nF, BASE_OPT::INF );
    this->_Flow.swap( Flow );
    this->_Fupp.swap( Fupp );
    bool feas = false;
    try{
      feas = update_bounds( X, Pval, nullptr, true ) && _propagate_bounds() >= 0;
      if( feas ){
        _MIPSLV->options = options.MIPSLV;
        if( reinit ) init_polrelax();
        update_polrelax( 2, false, reinit? false: true );
      }
    }
    catch(...){
      this->_Flow.swap( Flow );
      this->_Fupp.swap( Fupp );
      throw;
    }
    this->_Flow.swap( Flow );
    this->_Fupp.swap( Fupp );
    if( !feas ) return MIP::INFEASIBLE;
  }

  // Maximise or minimise the relaxed function
  auto tMIP = stats.start();
  _MIPSLV->set_objective( _POLFvar[iF], uplo? BASE_OPT::MAX: BASE_OPT::MIN );
  _MIPSLV->options.TIMELIMIT = options.TIMELIMIT - stats.to_time( stats.walltime( _tstart ) );
  _MIPSLV->solve();
  stats.walltime_slvmip += stats.walltime( tMIP );
  stats.total_slvmip ++;

  int const flag = _MIPSLV->get_status();
  if( flag != MIP::OPTIMAL && flag != MIP::SUBOPTIMAL ) return flag;
  Fbnd = _MIPSLV->get_objective_bound();
  if( Xsol && _MIPSLV->has_solution() ){
    Xsol->resize( _nX0 );
    for( unsigned i=0; i<_nX0; i++ ){
      try{ (*Xsol)[i] = _MIPSLV->get_variable( _Xvar[i] ); }
      catch(...){ (*Xsol)[i] = Op<T>::mid( _Xbnd[i] ); } // variable not in the relaxation
    }
  }
  return flag;
}

template <typename T>
inline double
MINLPBND<T>::eval_function
( unsigned const iF, double const* Xval, double const* Pval )
{
  if( !_issetup ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::SETUP );
  if( iF >= _nF ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::INTERN );
  if( _nP && !Pval && _Pval.size() != _nP )
    throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::PARAM );
  // Original variables at the point; lifted variables, if any, from their expressions in index order
  std::vector<double> Xfull( _nX, 0. );
  for( unsigned i=0; i<_nX0; i++ ) Xfull[i] = Xval[i];
  double const* P = Pval? Pval: _Pval.data();
  try{
    std::vector<double> dwk;
    for( auto const& [i,Fi] : _Xlift ){
      auto sgi = _dag->subgraph( 1, &Fi );
      if( _nP ) _dag->eval( sgi, dwk, 1, &Fi, &Xfull[i], _nX, _Xvar.data(), Xfull.data(), _nP, _Pvar.data(), P );
      else      _dag->eval( sgi, dwk, 1, &Fi, &Xfull[i], _nX, _Xvar.data(), Xfull.data() );
    }
    double Fval = 0.;
    auto sgF = _dag->subgraph( 1, &_Fvar[iF] );
    if( _nP ) _dag->eval( sgF, dwk, 1, &_Fvar[iF], &Fval, _nX, _Xvar.data(), Xfull.data(), _nP, _Pvar.data(), P );
    else      _dag->eval( sgF, dwk, 1, &_Fvar[iF], &Fval, _nX, _Xvar.data(), Xfull.data() );
    return Fval;
  }
  catch(...){
    return std::numeric_limits<double>::quiet_NaN();
  }
}

template <typename T>
inline int
MINLPBND<T>::relax_eval
( double const* Xval, T const* X, double const* Pval, double const* Finc, double const* Xinc, const unsigned nref,
  const bool resetbnd, bool const reinit, std::ostream& os )
{
  return _solve_relax( Xval, X, Pval, Finc, Xinc, nref, resetbnd, reinit, "", os );
}

template <typename T>
inline int
MINLPBND<T>::relax_model
( T const* X, double const* Pval, double const* Finc, double const* Xinc, const unsigned nref,
  const bool resetbnd, bool const reinit, std::string const gmsfile, std::ostream& os )
{
  return _solve_relax( nullptr, X, Pval, Finc, Xinc, nref, resetbnd, reinit, gmsfile, os );
}

template <typename T>
inline int
MINLPBND<T>::_solve_relax
( double const* Xval, T const* X, double const* Pval, double const* Finc, double const* Xinc, const unsigned nref,
  const bool resetbnd, bool const reinit, std::string const gmsfile, std::ostream& os )
{
  if( !_issetup ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::SETUP );
  _tstart = stats.start();

  // Update parameter values
  if( _nP && !Pval ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::PARAM );
  update_parameters( Pval );

  // Update variable bounds
  if( !update_bounds( X, Pval, Finc, resetbnd ) ) return MIP::INFEASIBLE;
  int cpred = _propagate_bounds();
  if( cpred < 0 ) return MIP::INFEASIBLE;

  // Reset polyhedral image, LP variables and cuts
  _MIPSLV->options = options.MIPSLV;
  if( reinit ) init_polrelax(); // <<== COULD PASS Xinc HERE TOO??
  update_polrelax( 2, false, reinit? false: true );
#ifdef CANON__MINLPBND_DEBUG
  std::cout << _POLenv;
#endif

  // Write relaxed model to GAMS file
  if( !gmsfile.empty() ){
    GAMSWRITER<T> GMS;
    GMS.set_cuts( &_POLenv, true );
    for( unsigned i=0; i<_nX0; i++ ){
      GMS.set_variable( _POLXvar[i], Xinc? &Xinc[i]: nullptr );
#ifdef CANON__MINLPBND_DEBUG_INITIALS
      if( Xinc ) std::cout << "Xinc[ " << i << "] = " << Xinc[i] << std::endl;
#endif
    }
    if( Xinc ){
      auto const Xfull = _lifted_values( Xinc, Pval );
      for( auto const& [i,Fi] : _Xlift ){
        if( std::isnan( Xfull[i] ) ) continue;
        GMS.set_variable( _POLXvar[i], &Xfull[i] );
#ifdef CANON__MINLPBND_DEBUG_INITIALS
        std::cout << "Xinc[ " << i << "] = " << Xfull[i] << std::endl;
#endif
      }
    }
    GMS.set_objective( _POLFvar[0], _objsense>0? BASE_OPT::MAX: BASE_OPT::MIN );
    GMS.write( gmsfile );
    if( options.MIPSLV.DISPLEVEL > 0 )
      os << std::endl << "# WRITING MIP MODEL TO FILE " << gmsfile << std::endl;
    return MIP::OTHER;
  }

  // Set-up variable initial guess and branch priority
  std::vector<double> Xfull;
  if( Xinc ) Xfull = _lifted_values( Xinc, Pval );
  auto set_start = [&](){
    // An image that the MIP solver refused -- a variable range that is not a number -- leaves no
    // model to set: the relaxation fails with status OTHER below, without an exception
    if( _MIPSLV->refused() ) return;
    for( unsigned i=0; i<_nX0; i++ ){
#ifdef CANON__MINLPBND_DEBUG_INITIALS
      std::cout << "Initialize " << _POLXvar[i] << "(DAG: " << _POLXvar[i].var() << ")" << std::endl;
#endif
      if( !_MIPSLV->set_variable( _POLXvar[i], Xinc? &Xinc[i]: nullptr, options.BCHPRIM, true ) )
        throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::INTERN );
#ifdef CANON__MINLPBND_DEBUG_INITIALS
      if( Xinc ) std::cout << "Xinc[ " << i << "] = " << Xinc[i] << std::endl;
#endif
    }
    for( auto const& [i,Fi] : _Xlift ){
      if( !Xinc || std::isnan( Xfull[i] ) ) continue;
      if( !_MIPSLV->set_variable( _POLXvar[i], &Xfull[i], 0, true ) )
        throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::INTERN );
#ifdef CANON__MINLPBND_DEBUG_INITIALS
      std::cout << "Xinc[ " << i << "] = " << Xfull[i] << std::endl;
#endif
    }
  };
  set_start();

  // Set-up extra constraints in MIP solver for point value -- they stay in the MIP model, so the
  // solution remains available from relax_solver(), until the next relaxation is set up
  auto set_point = [&](){
    for( unsigned i=0; Xval && i<_nX; i++ ){
      // No constraint on a variable that has been eliminated or does not participate in the relaxation
      if( _Xelim.count( i ) ) continue;
      // variables that take part in cuts: those of the polynomial relaxations are appended to the
      // image without an operation of the DAG, which does not mark them
      auto itv = _POLenv.Vars().find( _Xvar[i].id() );
      if( itv == _POLenv.Vars().end()
       || !( itv->second->has_cuts() || _Xmonpart.count( itv->first ) || _Xmonlink.count( itv->first ) ) ) continue;
      _MIPSLV->add_constraint( *(itv->second), EQ, Xval[i] );
#ifdef CANON__MINLPBND_DEBUG
      std::cout << "Add constraint: " << _Xvar[i] << " = " << Xval[i] << std::endl;
#endif
    }
  };
  set_point();

  bool hasfloor = false;
  double floor = 0., backoff = 0.;
  for( unsigned iref=0; ; iref++ ){
    // Set-up relaxed objective, options, and solve polyhedral relaxation
    auto tMIP = stats.start();
    // Without an objective, the relaxation is a feasibility problem with zero objective
    if( _objsense ) _MIPSLV->set_objective( _POLFvar[0], _objsense>0? BASE_OPT::MAX: BASE_OPT::MIN );
    else            _MIPSLV->set_objective( 0, (PolVar<T> const*)nullptr, (double const*)nullptr, BASE_OPT::MIN );
    if( hasfloor ) _MIPSLV->set_objective_floor( floor, backoff );
    _MIPSLV->options.TIMELIMIT = options.TIMELIMIT - stats.to_time( stats.walltime( _tstart ) );
    _MIPSLV->solve();
    stats.walltime_slvmip += stats.walltime( tMIP );
    stats.total_slvmip ++;

    // Break if relaxation unsuccessful or refinement iteration exceeded
    // Accept both optimal and suboptimal MIP solutions - could be dangerous?
    if( iref >= nref || !_MIPSLV->has_solution()
     || ( _MIPSLV->get_status() != MIP::OPTIMAL
       && _MIPSLV->get_status() != MIP::SUBOPTIMAL ) ) break;

    // With safe bounds, the bound of this pass also holds for the refined relaxations, whose MIP
    // bounds cannot be proven: they are backed off by the correction measured on this pass
    if( _MIPSLV->options.SAFEBND != MIP::NOSAFE ){
      floor    = _MIPSLV->get_objective_bound();
      backoff  = _MIPSLV->bound_correction();
      if( !std::isfinite( backoff ) ) backoff = 0.;
      hasfloor = std::isfinite( floor );
    }

    // Refine relaxation via additional breakpoints, and pass the refined cuts to the MIP solver
    refine_polrelax( Xinc );
    update_polrelax( 2, false, false );
    set_start();
    set_point();
#ifdef CANON__MINLPBND_DEBUG
    std::cout << _POLenv;
    { int dum; std::cout << "PAUSED --"; std::cin >> dum; }
#endif
  }

  return _MIPSLV->get_status();
}

template <typename T>
inline int
MINLPBND<T>::_reduce
( unsigned const ix, bool const uplo )
{
#ifdef CANON__MINLPBND_DEBUG
  std::cout << "\nTIGHTENING OF VARIABLE " << ix << (uplo?"U":"L") << ":\n";
//  std::cout << _POLenv;
#endif
  // Set-up lower/upper bound objective, options, and solve polyhedral relaxation
  auto tMIP = stats.start();
  _MIPSLV->set_objective( _POLXvar[ix], (uplo? BASE_OPT::MAX: BASE_OPT::MIN) );
  _MIPSLV->options.TIMELIMIT = options.TIMELIMIT - stats.to_time( stats.walltime( _tstart ) );
  _MIPSLV->solve();
  stats.walltime_slvmip += stats.walltime( tMIP );
  stats.total_slvmip ++;

  return _MIPSLV->get_status();
}

template <typename T>
inline bool
MINLPBND<T>::_tight
()
{
  // test if current bounds are tight
  for( unsigned i=0; i<_nX; i++ )
    if( Op<T>::diam( _Xbnd[i] ) > options.OBBTMIG ) return false;
  return true;
}

template <typename T>
inline int
MINLPBND<T>::_reduce
()
{
  // solve reduction subproblems from closest to farthest from bounds
  std::multimap<double,std::pair<unsigned,bool>> vardomred, vardomredupd;
  std::pair<unsigned,bool> varini;
  for( unsigned i=0; i<_nX; i++ ){
    // do not reduce variable whose domain is less than OBBTMIG
    if( Op<T>::diam( _Xbnd[i] ) < options.OBBTMIG ) continue;
    // do not reduce variable that is eliminated through invertible constraints
    if( _Xelim.count( i ) ) continue;
    // do not reduce variable that does not participate in relaxation
    auto itv = _POLenv.Vars().find( _Xvar[i].id() );
    if( itv == _POLenv.Vars().end() || !itv->second->has_cuts() ) continue;
    
    varini.first = i;
    varini.second = false; // lower bound
    double dist = 1.;
    vardomred.insert( std::pair<double,std::pair<unsigned,bool>>(dist,varini) );
    varini.second = true;  // upper bound
    vardomred.insert( std::pair<double,std::pair<unsigned,bool>>(dist,varini) );
#ifdef CANON__MINLPBND_DEBUG
    std::cout << "Reduction candidate: " << _Xvar[i] << std::endl;
#endif
  }
  
  // anything to reduce?
  if( vardomred.empty() ) return MIP::OPTIMAL;

  [[maybe_unused]] unsigned nred=0; // displayed with CANON__MINLPBND_DEBUG
  for( ; !vardomred.empty(); nred++ ){
    // upper/lower range reduction for current subproblem
    auto itv = vardomred.begin();
    unsigned const ix = (*itv).second.first;
    bool const uplo  = (*itv).second.second;
    double xL = Op<T>::l( _Xbnd[ix] ), xU = Op<T>::u( _Xbnd[ix] );
    _reduce( ix, uplo );

    // Accept both optimal and suboptimal MIP solutions - could be dangerous?
    if( _MIPSLV->get_status() == MIP::OPTIMAL
     || _MIPSLV->get_status() == MIP::SUBOPTIMAL ){
      switch( (int)uplo ){
       case false: // lower bound
        xL = _MIPSLV->get_objective_bound();
        if( options.OBBTBKOFF > 0. )
          xL -= options.OBBTBKOFF + std::fabs(xL)*options.OBBTBKOFF;
        if( _Xtyp[ix] > 0 ) xL = std::ceil( xL );
        if( !Op<T>::inter(  _Xbnd[ix], _Xbnd[ix], T(xL,xU+1.) ) ) _Xbnd[ix] = xU;
        break;
       case true: // upper bound
        xU = _MIPSLV->get_objective_bound();
        if( options.OBBTBKOFF > 0. )
          xU += options.OBBTBKOFF + std::fabs(xU)*options.OBBTBKOFF;;
        if( _Xtyp[ix] > 0 ) xU = std::floor( xU );
        if( !Op<T>::inter(  _Xbnd[ix], _Xbnd[ix], T(xL-1.,xU) ) ) _Xbnd[ix] = xL;
        break;
      }
        
#ifdef CANON__MINLPBND_DEBUG
      std::cout << "  UPDATED RANGE OF VARIABLE #" << ix << ": " << _Xbnd[ix] << std::endl;
#endif
      // update map of candidate reduction subproblems -- distances from the solution if any
      vardomredupd.clear();
      bool const hassol = _MIPSLV->has_solution();
      for( ++itv; itv!=vardomred.end(); ++itv ){
        if( !hassol ){
          vardomredupd.insert( *itv );
          continue;
        }
        try{
          unsigned const ix = (*itv).second.first;
          bool const uplo  = (*itv).second.second;
          double dist = ( uplo? std::fabs( _MIPSLV->get_variable( _Xvar[ix] ) - Op<T>::u( _Xbnd[ix] ) ):
                                std::fabs( _MIPSLV->get_variable( _Xvar[ix] ) - Op<T>::l( _Xbnd[ix] ) ) )
                        / Op<T>::diam( _Xbnd[ix] ); // consider relative distance to bound
          if( dist <= options.OBBTTHRES ) continue;
          if( dist > (*itv).first ) dist = (*itv).first;
          vardomredupd.insert( std::pair<double,std::pair<unsigned,bool>>(dist,std::make_pair(ix,uplo)) );
        }
        catch( typename MIP::Exceptions& e ){
          // keep the candidate with its current distance if its value is unavailable
          vardomredupd.insert( *itv );
        }
      }
      vardomred.swap( vardomredupd );
      continue;
    }

    // Some variables may be unbounded
    else if( _MIPSLV->get_status() != MIP::UNBOUNDED
          && _MIPSLV->get_status() != MIP::INFORUNBND ){
#ifdef CANON__MINLPBND_PAUSE_INFEASIBLE
      int dum; std::cout << "Infeasible or interrupted problem - PAUSED"; std::cin >> dum;
#endif
      break;
    }
    
    vardomred.erase( itv );
  }
#ifdef CANON__MINLPBND_DEBUG
  std::cout << "SOLVED " << nred << " RANGE REDUCTION LPs OUT OF " << 2*_nX << std::endl;
#endif

  return _MIPSLV->get_status();
}

template <typename T>
inline int
MINLPBND<T>::reduce_bounds
( unsigned& nred, T* X, double const* Pval, double const* Finc, const bool resetbnd,
  bool const reinit )
{
  if( !_issetup ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::SETUP );
  _tstart = stats.start();

  // Update parameter values
  if( _nP && !Pval ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::PARAM );
  update_parameters( Pval );

  // Update variable bounds
  if( !update_bounds( X, Pval, Finc, resetbnd ) ) return MIP::INFEASIBLE;
  int cpred = _propagate_bounds();
  if( cpred < 0 ) return MIP::INFEASIBLE;
  if( _tight() ){
    for( unsigned i=0; X && i<_nX0; i++ ) X[i] = _Xbnd[i];
    return MIP::OPTIMAL;
  }

  nred = 0;
  double vred = 0.;
  int flag = MIP::OPTIMAL;
  if( options.OBBTMAX > 0 ){

    // Reset polyhedral image, LP variables and cuts
    _MIPSLV->options = options.MIPSLV;
    if( reinit ) init_polrelax();
#ifdef CANON__MINLPBND_DEBUG
    std::cout << _POLenv;
#endif
#ifdef CANON__MINLPBND_SHOW_REDUC
    std::cout << "\nOriginal Box:\n";
    for( unsigned i=0; i<_nX; i++ ){
      if( _Xelim.count( i ) ) continue;
        std::cout << _Xvar[i] << " = " << _Xbnd[i] << std::endl;
    }
#endif

    // Main loop for relaxation and domain reduction
    std::vector<T> Xbnd0 = _Xbnd, Xbnd1( _nX );
    for( ; nred < options.OBBTMAX; nred++ ){
      Xbnd1 = _Xbnd;

      // Optimization-based domain reduction considering linear functions only
      if( !_Flin.empty() && options.OBBTLIN < 2 ){
        update_polrelax( 0, options.OBBTCONT, true );
#ifdef CANON__MINLPBND_DEBUG
        //std::cout << *_dag;
        std::cout << _POLenv;
#endif
        flag = _reduce();
        if( flag != MIP::OPTIMAL   && flag != MIP::SUBOPTIMAL
         && flag != MIP::UNBOUNDED && flag != MIP::INFORUNBND ) break;

        // Constraint propagation-based domain reduction considering all functions
        cpred = _propagate_bounds();
        if( cpred < 0 ){
          flag = MIP::INFEASIBLE;
          break;
        }
        if( _tight() ){
          flag = MIP::OPTIMAL;
          break;
        }
      }
    
      // Optimization-based domain reduction considering nonlinear functions as well
      if( options.OBBTLIN > 0 ){
        if( !_Flin.empty() && options.OBBTLIN < 2 )
          update_polrelax( 1, options.OBBTCONT, false );
        else
          update_polrelax( 2, options.OBBTCONT, true );
#ifdef CANON__MINLPBND_DEBUG
        //std::cout << *_dag;
        std::cout << _POLenv;
#endif
        flag = _reduce();
        if( flag != MIP::OPTIMAL   && flag != MIP::SUBOPTIMAL
         && flag != MIP::UNBOUNDED && flag != MIP::INFORUNBND ) break;

        // Constraint propagation-based domain reduction considering all functions
        cpred = _propagate_bounds();
        if( cpred < 0 ){
#ifdef CANON__MINLPBND_SHOW_REDUC
          std::cout << "Infeasibility during constraint propagation (" << cpred << ")\n";
#endif
          flag = MIP::INFEASIBLE;
          break;
        }
        if( _tight() ){
          flag = MIP::OPTIMAL;
          break;
        }
      }
    
      // Check reduction ratio
      vred = _reducrel( _nX, _Xbnd.data(), Xbnd1.data(), Xbnd0.data() );
      if( vred < options.OBBTTHRES ) break;
#ifdef CANON__MINLPBND_SHOW_REDUC
      std::cout << "Reduction #" << nred+1 << ": "
                << std::fixed << std::setprecision(2) << vred*1e2 << "%\n";
      std::cout << "\nReduced Box:\n";
      for( unsigned i=0; i<_nX; i++ ){
        if( _Xelim.count( i ) ) continue;
        std::cout << _Xvar[i] << " = " << _Xbnd[i] << std::endl;
      }
      { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif
    }
  }
  
  // Update user bounds <a>X</a>
  for( unsigned i=0; X && i<_nX0; i++ ) X[i] = _Xbnd[i];

#ifdef CANON__MINLPBND_SHOW_REDUC
  std::cout << "Reduction #" << nred+1 << ": (" << flag << ") "
            << std::fixed << std::setprecision(2) << vred*1e2 << "%\n";
  std::cout << "\nReduced Box:\n";
  for( unsigned i=0; i<_nX; i++ ){
   if( _Xelim.count( i ) ) continue;
    std::cout << _Xvar[i] << " = " << _Xbnd[i] << std::endl;
  }
  { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif

  return flag;
}

template <typename T>
inline void
MINLPBND<T>::init_polrelax
()
{
  auto tstart = stats.start();

  // Reset polyhedral image
  _POLenv.reset();
  _POLenv.options = options.POLIMG;
  _Xmonpart.clear();
  _Xmonlink.clear();

  // Set polyhedral dependent variables
  _POLFvar.clear();
  auto itF = _Fvar.begin();
  for( unsigned i=0; itF!=_Fvar.end(); ++itF, i++ ){
    _POLFvar.push_back( PolVar<T>( &_POLenv, *itF, _Fbnd[i], true ) );
    //std::cout << "_POLFvar[" << i << "]: " << _POLFvar[i] << " <- " << *itF << std::endl;
  }

  // Set polyhedral parameters: variables of the image fixed at their values, since the cuts of
  // an operation are written in the image variables of its operands, constants of the DAG aside
  if( _nP && _Pval.size() != _nP ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::PARAM );
  _POLPvar.clear();
  auto itP = _Pvar.begin();
  for( unsigned i=0; itP!=_Pvar.end(); ++itP, i++ ){
    _POLPvar.push_back( PolVar<T>( &_POLenv, *itP, T( _Pval[i] ), true ) );
    //std::cout << "_POLPvar[" << i << "]: " << _POLPvar[i] << " <- " << *itP << std::endl;
  }

  // Set polyhedral main variables
  _POLXvar.clear();
  auto itX = _Xvar.begin();
  for( unsigned i=0; itX!=_Xvar.end(); ++itX, i++ ){
    _POLXvar.push_back( PolVar<T>( &_POLenv, *itX, _Xbnd[i], (_Xtyp[i]? false: true) ) );
    //std::cout << "_POLXvar[" << i << "]: " << _POLXvar[i] << " <- " << *itX << std::endl;
  }

  // Initialize relevant environments to construct relaxations
  for( auto const& meth : options.RELAXMETH ){
    switch( meth ){
    
      // Add McCormick-derived polyhedral cuts
      default:
      case Options::DRL:
      case Options::DRLQ:
        break;

     // Add Chebyshev-derived polyhedral cuts
     case Options::SCDRL:
     case Options::SCQ:
       // Chebyshev model environment reset
       if( _SCMenv && (_SCMenv->setvar().size() != _nX || _SCMenv->maxord() != options.SCMODPROP) ){
         _SCMXvar.clear();
         delete _SCMenv; _SCMenv = nullptr;   
       }
       if( !_SCMenv ){
         // Set Chebyshev model
         _SCMenv = new SCModel<T>( options.SCMODPROP );
         _SCMenv->options = options.SCMODEL;
         _SCMXvar.resize( _nX );
       }
       break;
    }
  }
  
  stats.walltime_polimg += stats.walltime( tstart );
}

template <typename T>
inline void
MINLPBND<T>::update_polrelax
( unsigned const addcuts, bool const contcuts, bool const resetcuts )
{
  auto tstart = stats.start();

  // Reset polyhedral cuts
  if( resetcuts ){
    _POLenv.reset_cuts();
    _Xmonpart.clear();
    _Xmonlink.clear();
  }

  // Reset monomial vectors
  _POLXop.clear();
  _POLXmon.clear();
  _POLXprodmon.clear();

  // UPDATE PARAMETERS???
  
  // Update polyhedral main variables
  auto itX = _POLXvar.begin();
  for( unsigned i=0; itX!=_POLXvar.end(); ++itX, i++ ){
    itX->update( _Xbnd[i] );
    //std::cout << "_POLXvar[" << i << "]: " << _POLXvar[i] << " in " << itX->range() << std::endl;
  }

  // Update polyhedral dependents with a new set of cuts: their ranges are those of the last
  // relaxation otherwise, over another subdomain, and only the linear and McCormick-derived cuts
  // propagate them anew -- they are intersected with the function bounds below
  if( resetcuts )
    for( unsigned i=0; i<_nF; i++ ) _POLFvar[i].update( _Fbnd[i] );

  // Add linear cuts
  if( addcuts != 1 ) _set_cuts_LIN();

  // Add nonlinear cuts
  if( addcuts > 0 ) for( auto && meth : options.RELAXMETH ){
    // Monomials of each method are kept apart
    _POLXop.clear();
    _POLXmon.clear();
    _POLXprodmon.clear();
    _pXmon = &_Xmonmeth[meth];
    switch( meth ){

      // Add McCormick-derived polyhedral cuts
      default:
      case Options::DRL:
        // Add polyhedral cuts
        _set_cuts_DRL( false );
        break;

      // Add McCormick-derived polyhedral and quadratic cuts
      case Options::DRLQ:
        // Add polyhedral cuts
        _set_cuts_DRL( true );
        break;

      // Add Chebyshev-derived polyhedral cuts
      case Options::SCDRL:
        // Add polyhedral cuts
        _set_cuts_SCM( false );
        break;

      // Add Chebyshev-derived polyhedral and quadratic cuts
      case Options::SCQ:
        // Add quadratic cuts
        _set_cuts_SCM( true );
        break;
    }
  }

  // Update polyhedral dependent bounds
  for( unsigned i=0; i<_nF; i++ ){
    T Fupdi = _Fbnd[i];
    if( Op<T>::inter( Fupdi, _Fbnd[i], _POLFvar[i].range() ) )
      _POLFvar[i].update( Fupdi );
    else
      _POLFvar[i].update( _Fbnd[i] );
  }

  stats.walltime_polimg += stats.walltime( tstart );

  // Input cuts in MIP solver
  auto CONTRELAX = _MIPSLV->options.CONTRELAX;
  _MIPSLV->options.CONTRELAX = contcuts;
  tstart = stats.start();
  _MIPSLV->set_cuts( &_POLenv, true );
  stats.walltime_setmip += stats.walltime( tstart );
  _MIPSLV->options.CONTRELAX = CONTRELAX;
}

template <typename T>
inline unsigned
MINLPBND<T>::refine_polrelax
( double const* Xinc, bool const resetcuts )
{
  auto tstart = stats.start();

  // Variables of the image given breakpoints: those that take part in cuts, among the selected.
  // The cuts of the monomials of the polynomial relaxations are appended to the image without an
  // operation of the DAG, which does not mark their variables: these are recorded in _Xmonpart
  auto incuts = [&]( typename PolImg<T>::t_Vars::const_iterator itv ){
    return itv->second->has_cuts() || _Xmonpart.count( itv->first );
  };
  std::set<typename PolVar<T>::t_idVar> sel;
  size_t const nsel = ( options.BKPTVARS == Options::ORIGVARS? _nX0: _nX );
  if( options.BKPTVARS != Options::ALLVARS )
    for( unsigned i=0; i<nsel && i<_nX; i++ ){
      auto itv = _POLenv.Vars().find( _Xvar[i].id() );
      if( itv != _POLenv.Vars().end() ) sel.insert( itv->second->id() );
    }
  std::vector<PolVar<T>*> vars;
  for( auto itv=_POLenv.Vars().begin(); itv!=_POLenv.Vars().end(); ++itv ){
    if( !incuts( itv ) ) continue;
    if( options.BKPTVARS != Options::ALLVARS && !sel.count( itv->second->id() ) ) continue;
    vars.push_back( itv->second );
  }

  // Add a breakpoint, counted if new
  unsigned nadd = 0;
  auto add = [&]( PolVar<T>* pv, double const x ){
    if( !std::isfinite( x ) ) return;
    size_t const n0 = pv->breakpts().size();
    pv->add_breakpt( x );
    nadd += pv->breakpts().size() - n0;
  };

  // Interval between breakpoints (or bounds) that holds x, x excluded from its ends
  auto active = [&]( PolVar<T> const* pv, double const x ){
    double xl = Op<T>::l( pv->range() ), xu = Op<T>::u( pv->range() );
    for( double const b : pv->breakpts() ){
      if( b < x && b > xl ) xl = b;
      if( b > x && b < xu ) xu = b;
    }
    return std::make_pair( xl, xu );
  };

  // Breakpoints at the point of the relaxation, and around it. A variable whose cuts all have a
  // coefficient or a right-hand side that is not finite -- a product of very wide ranges, say --
  // is not in the relaxation, which these cuts are left out of: it has no value there
  if( _MIPSLV->has_solution() ){
    for( auto pv : vars ){
      double Xval;
      try{ Xval = _MIPSLV->get_variable( *pv ); }
      catch( typename MIP::Exceptions const& e ){
        if( e.ierr() == MIP::Exceptions::VARIABLE ) continue;
        throw;
      }
      auto const [xl,xu] = active( pv, Xval );
      add( pv, Xval );
      if( options.BKPTDELTA > 0. ){
        double const d = ( xu - xl ) / options.BKPTDELTA;
        if( Xval - d > xl ) add( pv, Xval - d );
        if( Xval + d < xu ) add( pv, Xval + d );
      }
#ifdef CANON__MINLPBND_SHOW_BREAKPTS
      std::cout << pv->name() << " " << Xval << " " << pv->range() << std::scientific << std::setprecision(4);
      for( auto it = pv->breakpts().begin(); it!=pv->breakpts().end(); ++it )
        std::cout << "  " << *it;
      std::cout << std::endl;
#endif
    }
  }

  // Breakpoints at the incumbent
  if( Xinc ){
    for( unsigned i=0; i<_nX0; i++ ){
      auto itv = _POLenv.Vars().find( _Xvar[i].id() );
      if( itv == _POLenv.Vars().end() ) continue;
      if( options.BKPTVARS != Options::ALLVARS && !sel.count( itv->second->id() ) ) continue;
      add( itv->second, Xinc[i] );
    }
  }

  // Nothing new: bisect the widest interval of each variable, so that the relaxation changes
  if( !nadd ){
    for( auto pv : vars ){
      double xl = Op<T>::l( pv->range() ), wmax = 0., xmid = 0.;
      std::vector<double> ends( pv->breakpts().begin(), pv->breakpts().end() );
      ends.push_back( Op<T>::u( pv->range() ) );
      for( double const xu : ends ){
        if( xu <= xl ) continue;
        if( xu - xl > wmax ){ wmax = xu - xl; xmid = 0.5 * ( xl + xu ); }
        xl = xu;
      }
      if( wmax > 0. && std::isfinite( wmax ) ) add( pv, xmid );
    }
  }

  // Copies of the model variables, with the breakpoints of the image
  for( unsigned i=0; i<_nX; i++ ){
    auto itv = _POLenv.Vars().find( _Xvar[i].id() );
    if( itv == _POLenv.Vars().end() || !incuts( itv ) ) continue;
    _POLXvar[i].update( _Xbnd[i] );
  }

  // Reset polyhedral cuts
  if( resetcuts ){
    _POLenv.reset_cuts();
    _Xmonpart.clear();
    _Xmonlink.clear();
  }
  stats.walltime_polimg += stats.walltime( tstart );
  return nadd;
}

template <typename T>
inline bool
MINLPBND<T>::violation_scores
( std::map<unsigned,double>& scores, T const* Xroot, bool const width )
{
  scores.clear();
  if( !_issetup || !_MIPSLV || !_MIPSLV->has_solution() ) return false;

  // Model variables that a DAG variable depends on: a model variable itself, a lifted or eliminated
  // variable the model variables of its expression, a parameter or a constant none, and the result
  // of an operation those of its operands
  std::map<FFVar::pt_idVar,unsigned> ndx;
  for( unsigned i=0; i<_nX; i++ ) ndx[_Xvar[i].id()] = i;
  std::map<FFVar::pt_idVar,std::set<unsigned>> memo;
  std::function<std::set<unsigned> const&( FFVar const& )> deps
  = [&]( FFVar const& X ) -> std::set<unsigned> const& {
    auto itm = memo.find( X.id() );
    if( itm != memo.end() ) return itm->second;
    std::set<unsigned> D;
    auto itn = ndx.find( X.id() );
    if( X.cst() ){}
    else if( itn != ndx.end() ){
      unsigned const i = itn->second;
      auto itl = _Xlift.find( i ), ite = _Xelim.find( i );
      if(      itl != _Xlift.end() ) D = deps( itl->second );
      else if( ite != _Xelim.end() ) D = deps( ite->second );
      else if( i < _nX0 )            D.insert( i );
    }
    else if( X.opdef().first && X.opdef().first->type != FFOp::VAR ){
      for( FFVar const* pY : X.opdef().first->varin ){
        std::set<unsigned> const& Dy = deps( *pY );
        D.insert( Dy.begin(), Dy.end() );
      }
    }
    return memo.emplace( X.id(), std::move( D ) ).first->second;
  };

  // Share of a model variable in a violation
  auto weight = [&]( unsigned const i ){
    double const d = Op<T>::diam( _Xbnd[i] );
    if( !( d > 0. ) ) return 0.;
    if( !width ) return 1.;
    double const d0 = ( Xroot? Op<T>::diam( Xroot[i] ): d );
    return ( std::isfinite( d ) && std::isfinite( d0 ) && d0 > 0.? std::min( d / d0, 1. ): 1. );
  };

  // Shares of the model variables of a set in a violation
  auto share = [&]( double const viol, std::set<unsigned> const& D ){
    double wsum = 0.;
    for( unsigned const i : D ) wsum += weight( i );
    if( !( wsum > 0. ) ) return;
    for( unsigned const i : D ){
      double const wi = weight( i );
      if( wi > 0. ) scores[i] += viol * wi / wsum;
    }
  };

  // Values of the operands of an operation in the relaxation, clipped to their ranges in the image
  std::vector<double> yval;
  auto operands = [&]( FFOp const* pop ){
    yval.resize( pop->varin.size() );
    for( size_t k=0; k<pop->varin.size(); k++ ){
      FFVar const* pY = pop->varin[k];
      if( pY->cst() ){ yval[k] = pY->num().val(); continue; }
      auto itY = _POLenv.Vars().find( pY->id() );
      if( itY == _POLenv.Vars().end() ) return false;
      try{ yval[k] = _MIPSLV->get_variable( *itY->second ); }
      catch(...){ return false; }
      T const& Y = itY->second->range();
      yval[k] = std::min( std::max( yval[k], Op<T>::l( Y ) ), Op<T>::u( Y ) );
    }
    return true;
  };

  // Violation of every scored operation with cuts, at the values of the relaxation
  double const FEASTOL = options.MIPSLV.FEASTOL;
  std::set<FFOp const*> extdone;
  std::vector<double> fext;
  std::vector<std::set<unsigned>> ydep;
  for( auto const& [id,pW] : _POLenv.Vars() ){
    if( !pW->has_cuts() ) continue;
    FFOp const* pop = pW->var().opdef().first;
    if( !pop ) continue;

    // An external operation, met at the first of its results in the image: every result with cuts is
    // scored, its violation shared among the model variables behind the operands it depends on
    if( pop->type >= FFOp::EXTERN ){
      if( !extdone.insert( pop ).second || !operands( pop ) || !_eval_external( pop, yval, fext, ydep ) ) continue;
      for( size_t j=0; j<pop->varout.size(); j++ ){
        auto itW = _POLenv.Vars().find( pop->varout[j]->id() );
        if( itW == _POLenv.Vars().end() || !itW->second->has_cuts() || !std::isfinite( fext[j] ) ) continue;
        double wval = 0.;
        try{ wval = _MIPSLV->get_variable( *itW->second ); }
        catch(...){ continue; }
        double const viol = std::fabs( wval - fext[j] );
        if( !( viol > FEASTOL * std::max( 1., std::fabs( fext[j] ) ) ) ) continue;
        std::set<unsigned> D;
        for( unsigned const k : ydep[j] ){
          std::set<unsigned> const& Dk = deps( *pop->varin[k] );
          D.insert( Dk.begin(), Dk.end() );
        }
        share( viol, D );
      }
      continue;
    }
    if( !_scored_operation( pop ) || !operands( pop ) ) continue;

    // Value of the result in the relaxation, and of the operation at the values of the operands
    double wval = 0., fval = 0.;
    try{ wval = _MIPSLV->get_variable( *pW ); }
    catch(...){ continue; }
    if( !_eval_operation( pop, yval, fval ) ) continue;
    double const viol = std::fabs( wval - fval );
    if( !( viol > FEASTOL * std::max( 1., std::fabs( fval ) ) ) ) continue;

    // Shares of the model variables that the operands depend on
    share( viol, deps( pW->var() ) );
  }

  // Scores relative to the largest one
  double smax = 0.;
  for( auto const& [i,si] : scores ) smax = std::max( smax, si );
  if( !( smax > 0. ) || !std::isfinite( smax ) ){ scores.clear(); return false; }
  for( auto& [i,si] : scores ) si /= smax;
  return true;
}

template <typename T>
inline unsigned
MINLPBND<T>::probing_scores
( std::map<unsigned,double>& scores, std::set<unsigned> const& cand, T const* X,
  double const* Pval, double const* Finc )
{
  if( !_issetup || !X || scores.empty() || cand.empty() ) return 0;

  // A variable keeps half its violation score, for the bisection of its own range, unless probed
  std::map<unsigned,double> const viol = scores;
  for( auto& [k,sk] : scores ) sk *= 0.5;

  // The bounds of the bounder, which the propagations overwrite, are those of the node bounded last
  std::vector<T> const Xbnd0 = _Xbnd, Fbnd0 = this->_Fbnd;
  std::vector<T> P( _nX0 );
  unsigned nprobe = 0;
  for( unsigned const i : cand ){
    if( i >= _nX0 || !_Xtyp[i] ) continue;
    double const l = std::ceil( Op<T>::l( X[i] ) - 1e-9 ), u = std::floor( Op<T>::u( X[i] ) + 1e-9 );
    if( !( u - l >= 1. ) || !std::isfinite( u - l ) ) continue;
    double const m = std::floor( 0.5 * ( l + u ) );
    double gain = 0.;
    for( unsigned side=0; side<2; side++ ){
      for( unsigned k=0; k<_nX0; k++ ) P[k] = X[k];
      P[i] = ( side? T( m + 1., u ): T( l, m ) );
      bool feas = true;
      try{ feas = update_bounds( P.data(), Pval, Finc, true ) && _propagate_bounds() >= 0; }
      catch(...){ ++nprobe; continue; }
      ++nprobe;
      for( auto const& [k,sk] : viol ){
        double const w0 = Op<T>::diam( X[k] );
        if( !( w0 > 0. ) || !std::isfinite( w0 ) ) continue;
        double const w = ( feas? std::min( w0, Op<T>::diam( _Xbnd[k] ) ): 0. );
        gain += 0.5 * sk * ( 1. - w / w0 );
      }
    }
    if( gain > 0. ) scores[i] = gain;
  }
  _Xbnd = Xbnd0;
  this->_Fbnd = Fbnd0;

  // Scores relative to the largest one
  double smax = 0.;
  for( auto const& [k,sk] : scores ) smax = std::max( smax, sk );
  if( smax > 0. && std::isfinite( smax ) )
    for( auto& [k,sk] : scores ) sk /= smax;
  return nprobe;
}

template <typename T>
inline bool
MINLPBND<T>::_scored_operation
( FFOp const* pop )
{
  switch( pop->type ){
    case FFOp::CNST:  case FFOp::VAR:   case FFOp::PLUS:  case FFOp::SHIFT: case FFOp::NEG:
    case FFOp::MINUS: case FFOp::SCALE: case FFOp::INTER: case FFOp::EXTERN:
      return false;
    case FFOp::TIMES:
      return !pop->varin[0]->cst() && !pop->varin[1]->cst();
    case FFOp::DIV:
      return !pop->varin[1]->cst();
    default:
      return true;
  }
}

template <typename T>
inline bool
MINLPBND<T>::_eval_operation
( FFOp const* pop, std::vector<double>& yval, double& fval )
const
{
  // The operands are pointed at the values given, as in the evaluation of the DAG, and restored
  // after, in reverse order where an operand appears twice; the DAG is that of this bounder
  size_t const n = pop->varin.size();
  if( n != yval.size() || pop->varout.size() != 1 ) return false;
  std::vector<void*> val0( n );
  std::vector<unsigned> mov0( n );
  for( size_t k=0; k<n; k++ ){
    val0[k] = pop->varin[k]->val();
    mov0[k] = pop->varin[k]->mov();
    pop->varin[k]->val() = &yval[k];
    pop->varin[k]->mov() = 0;
  }
  FFVar const* pres = pop->varout.front();
  void* const rval0 = pres->val();
  unsigned const rmov0 = pres->mov();
  std::vector<double> wk( n );
  std::vector<unsigned> wkmov( n );
  bool ok = true;
  try{ pop->evaluate( &fval, 0u, wk.data(), wkmov.data() ); }
  catch(...){ ok = false; }
  pres->val() = rval0;
  pres->mov() = rmov0;
  for( size_t k=n; k-- > 0; ){
    pop->varin[k]->val() = val0[k];
    pop->varin[k]->mov() = mov0[k];
  }
  return ok && std::isfinite( fval );
}

template <typename T>
inline bool
MINLPBND<T>::_eval_external
( FFOp const* pop, std::vector<double>& yval, std::vector<double>& fval,
  std::vector<std::set<unsigned>>& ydep )
const
{
  // The operands are pointed at the values given, as in _eval_operation, then at independent
  // dependency variables numbered by their position; operands and results are restored after
  size_t const n = pop->varin.size(), m = pop->varout.size();
  if( n != yval.size() || !m ) return false;
  std::vector<void*> val0( n ), res0( m );
  std::vector<unsigned> mov0( n ), rmov0( m );
  for( size_t k=0; k<n; k++ ){
    val0[k] = pop->varin[k]->val();
    mov0[k] = pop->varin[k]->mov();
    pop->varin[k]->val() = &yval[k];
    pop->varin[k]->mov() = 0;
  }
  for( size_t j=0; j<m; j++ ){
    res0[j]  = pop->varout[j]->val();
    rmov0[j] = pop->varout[j]->mov();
  }

  fval.assign( m, std::numeric_limits<double>::quiet_NaN() );
  std::vector<double> wk( n );
  std::vector<unsigned> wkmov( n );
  bool ok = true;
  try{ pop->evaluate_external( fval.data(), nullptr, wk.data(), wkmov.data() ); }
  catch(...){ ok = false; }

  std::vector<FFDep> depvar( n ), depres( m ), depwk( n );
  bool okdep = ok;
  if( ok ){
    for( size_t k=0; k<n; k++ ){
      depvar[k].indep( k );
      pop->varin[k]->val() = &depvar[k];
      pop->varin[k]->mov() = 0;
    }
    try{ pop->evaluate_external( depres.data(), nullptr, depwk.data(), wkmov.data() ); }
    catch(...){ okdep = false; }
  }

  for( size_t j=m; j-- > 0; ){
    pop->varout[j]->val() = res0[j];
    pop->varout[j]->mov() = rmov0[j];
  }
  for( size_t k=n; k-- > 0; ){
    pop->varin[k]->val() = val0[k];
    pop->varin[k]->mov() = mov0[k];
  }
  if( !ok ) return false;

  ydep.assign( m, std::set<unsigned>() );
  for( size_t j=0; j<m; j++ ){
    if( okdep ){
      for( auto const& [k,typ] : depres[j].dep() )
        if( k >= 0 && (size_t)k < n && typ != FFDep::L ) ydep[j].insert( k );
      if( ydep[j].empty() )
        for( auto const& [k,typ] : depres[j].dep() )
          if( k >= 0 && (size_t)k < n ) ydep[j].insert( k );
    }
    else
      for( size_t k=0; k<n; k++ ) ydep[j].insert( k );
  }
  return true;
}

template <typename T>
inline void
MINLPBND<T>::_set_cuts_LIN
()
{
 // Add polyhedral cuts for each linear function
 //_POLFvar.resize( _nF );
 for( unsigned j=0; options.LINCTRSEP && j<_nF; j++ ){
   if( _Flin.find( j ) == _Flin.end() ) continue;
   try{
#ifdef CANON__MINLPBND_DEBUG_DRL
      _dag->output( _Fops[j] );
      auto exFj  = FFExpr::subgraph( _dag, _Fops[j] );
      std::cout << "F[" << j << "] = " << exFj[0] << std::endl;
      std::cout << "F[" << j << "]: " << _POLFvar[j] << "  " << _POLFvar[j].var() << std::endl;
#endif
     if( _nP ) _dag->eval( _Fops[j], _POLwk, 1, &_Fvar[j], &_POLFvar[j], _nX, _Xvar.data(), _POLXvar.data(),
                           _nP, _Pvar.data(), _POLPvar.data() );
     else      _dag->eval( _Fops[j], _POLwk, 1, &_Fvar[j], &_POLFvar[j], _nX, _Xvar.data(), _POLXvar.data() );
     // Update bounds of intermediate factors from constraint propagation results
     if( options.CPMAX ){
       _dag->wkextract( _Fops[j], _Iwk, _Fallops, _CPbnd );
       for( unsigned i=0; i<_Fops[j].len_tap-_Fops[j].len_wrk; i++ ){
          if( Op<T>::inter( _Iwk[i], _Iwk[i], _POLwk[i].range() ) ){ // intersection needed for externals
#ifdef CANON__MINLPBND_DEBUG_DRL
            std::cout << _POLwk[i].var() << " " << _POLwk[i] << " " << _POLwk[i].range() << " => " << _Iwk[i] << std::endl;
#endif
           _POLwk[i].update( _Iwk[i] );
         }
       }
     }
     // Generate cuts
     _POLenv.generate_cuts( 1, &_POLFvar[j], false );
   }
   catch(...){
     // No cut added for function #j in case DAG evaluation failed
     continue;
   }
 }
#ifdef CANON__MINLPBND_DEBUG_LIN
 std::cout << _POLenv;
 { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif
}

template <typename T>
inline void
MINLPBND<T>::_set_cuts_DRL
( bool const SQuadCuts )
{
  // Subset of functions to be relaxed -- with quadratic cuts, the functions whose quadratic forms
  // were computed by quadratize_polynomial_functions are relaxed from these forms (in _SQenv, in
  // the order of _Fsquad), whatever their class in the current model
  std::set<unsigned> Frel, Fsalg;
  if( SQuadCuts ) Fsalg = _Fsquad;
  for( unsigned j=0; j<_nF; j++ ){
    if( ( options.LINCTRSEP       && _Flin.find( j ) != _Flin.end() )   // exclude cut of linear function
     || ( options.SUBSETDRL == 1  && _Fgal.find( j ) != _Fgal.end() )   // exclude cut of non-polynomial function
     || ( options.SUBSETDRL == 2  && _Fgal.find( j ) == _Fgal.end() )   // exclude cut of polynomial function
     || Fsalg.count( j ) )                                               // exclude function with quadratic form
      continue;
    Frel.insert( j );
  }
  if( Frel.empty() && Fsalg.empty() ) return;

  // Add polyhedral cuts for selected functions
  bool const USEMOVE_SAVE = _dag->options.USEMOVE;
  if( options.CPMAX ) _dag->options.USEMOVE = false; // Disable move for constraint propagation
  for( unsigned j : Frel ){
    try{
#ifdef CANON__MINLPBND_DEBUG_DRL
      _dag->output( _Fops[j] );
      auto exFj  = FFExpr::subgraph( _dag, _Fops[j] );
      std::cout << "F[" << j << "] = " << exFj[0] << std::endl;
      std::cout << "F[" << j << "]: " << _POLFvar[j] << "  " << _POLFvar[j].var() << std::endl;
#endif
      if( _nP ) _dag->eval( _Fops[j], _POLwk, 1, &_Fvar[j], &_POLFvar[j], _nX, _Xvar.data(), _POLXvar.data(),
                            _nP, _Pvar.data(), _POLPvar.data() );
      else      _dag->eval( _Fops[j], _POLwk, 1, &_Fvar[j], &_POLFvar[j], _nX, _Xvar.data(), _POLXvar.data() );
  
      // Update bounds of intermediate factors from constraint propagation results
      if( options.CPMAX ){
        _dag->wkextract( _Fops[j], _Iwk, _Fallops, _CPbnd );
        //for( unsigned i=0; i<_Iwk.size(); i++ ){
        for( unsigned i=0; i<_Fops[j].len_tap-_Fops[j].len_wrk; i++ ){
          if( Op<T>::inter( _Iwk[i], _Iwk[i], _POLwk[i].range() ) ){ // intersection needed for externals
#ifdef CANON__MINLPBND_DEBUG_DRL
            std::cout << _POLwk[i].var() << " " << _POLwk[i] << " " << _POLwk[i].range() << " => " << _Iwk[i] << std::endl;
#endif
            _POLwk[i].update( _Iwk[i] );
          }
        }
      }

      // Generate cuts
      _POLenv.generate_cuts( 1, &_POLFvar[j], false );
#ifdef CANON__MINLPBND_DEBUG_DRL
      std::cout << "Cuts for F[" << j << "]\n";
      std::cout << _POLenv;
#endif
    }
    
    catch(...){
      // No cut added for function #j in case DAG evaluation failed
      continue;
    }
  }
  if( options.CPMAX ) _dag->options.USEMOVE = USEMOVE_SAVE;

  // Add polyhedral cuts for quadratised polynomial functions
  if( SQuadCuts && !Fsalg.empty() ){
    if( _SQenv.nFct() != Fsalg.size() )
      throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::INTERN );

    // Options of the quadratic forms, which may have changed since they were computed -- except
    // their basis: the forms and their monomials are in the basis that they were computed in
    int const BASIS = _SQenv.options.BASIS;
    _SQenv.options = options.POLY.SQUAD;
    _SQenv.options.BASIS = BASIS;

    // Set monomial vector from quadratic form into polyhedral image: variables with their ranges,
    // in the model variables and in the basis of the forms
    _set_mon( _SQenv.SetMon(), BASIS, false, false );

    // Add cuts for quadratic form into polynomial image
    _set_cuts_SQ( _SQenv, Fsalg, false, options.POLY );
    _record_mon();
  }

#ifdef CANON__MINLPBND_DEBUG_DRL
  std::cout << _POLenv;
  { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif
}

template <typename T>
inline void
MINLPBND<T>::_set_cuts_SCM
( bool const SQuadCuts )
{
  // Basis that the models are converted to: that of the quadratic forms (SCQ), or that of the
  // monomials of the linear cuts (SCDRL)
  int const BASIS = ( SQuadCuts? options.SCPOLY.SQUAD.BASIS: options.SCPOLY.BASIS );

  // A setting that is refused, before any model is converted
  if( std::string const why = refused_options( options ); !why.empty() )
    throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::OPTION, why );

  // Subset of functions to be relaxed
  std::set<unsigned> ndxF;
  for( unsigned j=0; j<_nF; j++ ){
    if( ( options.LINCTRSEP      && _Flin.find( j ) != _Flin.end() )   // exclude cut of linear function
     || ( options.SUBSETSCM == 1 && _Fgal.find( j ) != _Fgal.end() )   // exclude cut of non-polynomial function
     || ( options.SUBSETSCM == 2 && _Fgal.find( j ) == _Fgal.end() ) ) // exclude cut of polynomial function
      continue;
    ndxF.insert( j );
  }
  if( ndxF.empty() ) return;

  // Update sparse Chebyshev variable bounds
  for( unsigned i=0; i<_nX; i++ ){
    _SCMXvar[i].set( _SCMenv, i, _Xbnd[i] );
    if( _SCMenv->scalvar().at(i) <= options.SCMODEL.MIG_ATOL )
      _SCMXvar[i] = _Xbnd[i];
  }

  // Compute sparse Chebyshev model for each nonlinear function
  const unsigned MAXORD = (!options.SCMODCUTS || options.SCMODCUTS > options.SCMODPROP)?
                          options.SCMODPROP: options.SCMODCUTS;

  // Parameters: constants at their values
  std::vector<SCVar<T>> SCMPvar( _nP );
  for( unsigned i=0; i<_nP; i++ ) SCMPvar[i] = _Pval[i];

  _SCMFvar.assign( _nF, 0. );
  for( auto itF=ndxF.begin(); itF!=ndxF.end(); ){
    unsigned const j = *itF;
    try{
      if( _nP ) _dag->eval( _Fops[j], _SCMwk, 1, &_Fvar[j], &_SCMFvar[j], _nX, _Xvar.data(), _SCMXvar.data(),
                            _nP, _Pvar.data(), SCMPvar.data() );
      else      _dag->eval( _Fops[j], _SCMwk, 1, &_Fvar[j], &_SCMFvar[j], _nX, _Xvar.data(), _SCMXvar.data() );
#ifdef CANON__MINLPBND_DEBUG_SCM
      std::cout << "Chebyshev model for function F[" << j << "]: " << _SCMFvar[j];
#endif
      // Test for too large Chebyshev bounds or NaN
      if( !(Op<SCVar<T>>::diam(_SCMFvar[j]) <= options.SCMODDMAX) ) throw(0);

      // Convert and simplify sparse Chebyshev model
      switch( BASIS ){
       case t_quad::Options::MONOM:
       {
        // The remainder of the Chebyshev model is kept with the converted polynomial: set() resets it
        // unless it is given, and the bound of the terms that the conversion leaves out comes on top
        auto&& [coefmon,bndrem] = _SCMFvar[j].to_monomial( options.SCPOLY.SCALE, options.SCMODEL.MIG_ATOL, options.SCMODEL.MIG_RTOL, MAXORD );
        T const bndmod = _SCMFvar[j].R();
        _SCMFvar[j].set( coefmon, bndmod + bndrem );
        break;
       }
       case t_quad::Options::CHEB:
        _SCMFvar[j].simplify( options.SCMODEL.MIG_ATOL, options.SCMODEL.MIG_RTOL, MAXORD );
        break;
      }
    }

    catch( int ecode ){
#ifdef CANON__MINLPBND_DEBUG_SCM
      std::cout << "Chebyshev model bound too weak!\n";
#endif
      T IFvarj;
      Op<T>::inter( IFvarj, _IINF, _SCMFvar[j].B() );
      _SCMFvar[j] = IFvarj;
      itF = ndxF.erase( itF ); // Exclude polynomial from quadratization and cuts
      continue;
    }

    catch(...){
#ifdef CANON__MINLPBND_DEBUG_SCM
      std::cout << "Chebyshev model for function F[" << j << "]: failed" << std::endl;
#endif
      // No cut added for constraint #j in case evaluation failed
      _SCMFvar[j] = _IINF;
      itF = ndxF.erase( itF ); // Exclude polynomial from quadratization and cuts
      continue;
    }

    ++itF; // Increment only if current index wasn't erased from ndxF already
  }
 
  // The monomials are in the scaled variables of the models, except in the monomial basis without
  // scaling
  bool const scaled = ( BASIS == t_quad::Options::CHEB || options.SCPOLY.SCALE );

  // Apply decomposition-linearization-relaxation to Chebyshev-derived cuts
  if( !SQuadCuts ){
    // Set monomials from Chebyshev models into polyhedral image, with the cuts of their basis
    // functions and products; the models share them
    for( unsigned j : ndxF )
      _set_mon( _SCMFvar[j].coefmon(), BASIS, scaled, true );

    // Add Chebyshev-derived cuts to polynomial image
    _set_cuts_SCDRL( ndxF );
    _record_mon();
  }
 
  // Apply quadratisation to Chebyshev-derived cuts
  else{
    // Perform quadratisation of polynomial part of sparse Chebyshev models
    _SCQenv.reset();
    _SCQenv.options = options.SCPOLY.SQUAD;
    _SCQenv.process( ndxF, _SCMFvar.data(), &SCVar<T>::coefmon, BASIS ); // basis of the models, set above
#ifdef CANON__MINLPBND_DEBUG_SCM
    double viol = _SCQenv.check( ndxF, _SCMFvar.data(), &SCVar<T>::coefmon, BASIS );
    std::cout << "violation: " << viol << std::endl << _SCQenv << std::endl;
    {std::cout << "PAUSED, ENTER <1> TO CONTINUE "; int dum; std::cin >> dum; }
#endif

    // Set monomial vector from quadratic forms into polyhedral image: variables with their ranges
    _set_mon( _SCQenv.SetMon(), BASIS, scaled, false );

    // Add quadratic cuts into polynomial image
    _set_cuts_SQ( _SCQenv, ndxF, true, options.SCPOLY );
    _record_mon();
  }

#ifdef CANON__MINLPBND_DEBUG_SCM
 std::cout << _POLenv;
 { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif
}

template <typename T>
inline void
MINLPBND<T>::_set_cuts_SCDRL
( std::set<unsigned> const& ndxF )
{
  // Add Chebyshev-derived cuts for selected expressions: linear in the monomials, within the remainder
  for( unsigned j : ndxF )
    t_bnd::add_monomial_cuts( &_POLenv, nullptr, _POLFvar[j], _SCMFvar[j].R(), _SCMFvar[j].coefmon(), _POLXmon );

#ifdef CANON__MINLPBND_DEBUG_SCDRL
  std::cout << _POLenv;
  { int dum; std::cin >> dum; }
#endif
}

template <typename T>
template <typename MON>
inline void
MINLPBND<T>::_set_mon
( MON const& monomials, int const BASIS, bool const SCALED, bool const relax )
{
  // Variables that the monomials are in: the model variables themselves, or the scaled variables of
  // the Chebyshev models, each a variable over [-1,1] with a linear cut to its model variable
  auto addvar = [&]( t_mon const& mon ){
    for( auto const& [ivar,iord] : mon.expr ){
      if( _POLXop.count( ivar ) ) continue;
      if( !SCALED ){
        _POLXop.emplace( ivar, _POLXvar[ivar] );
        continue;
      }
      auto const itop = _POLXop.emplace( ivar, PolVar<T>( &_POLenv, _get_mon( t_mon( ivar ), false ), T(-1e0,1e0), true ) ).first;
      _POLenv.add_cut( nullptr, PolCut<T>::EQ, _SCMenv->refvar().at(ivar), _POLXvar[ivar],  1.,
                       itop->second, -_SCMenv->scalvar().at(ivar) );
      _Xmonlink.insert( _Xvar[ivar].id() );
    }
  };
  for( auto const& entry : monomials ) addvar( _mon_of( entry ) );

  // Monomials in the model variables themselves that are relaxed here: they are the expressions
  // of these variables in the DAG, so that they are one with the factors of the model that
  // another method relaxes (DRL). Those that have their cuts already are taken as they are,
  // down to the basis functions and the partial products of the chains
  bool const indag = ( relax && !SCALED );
  if( indag ){
    auto seed = [&]( t_mon const& mon ){
      if( mon.tord < 2 || _POLXmon.count( mon ) ) return;
      auto const itv = _POLenv.Vars().find( _get_mon( mon, true ).id() );
      if( itv != _POLenv.Vars().end() && itv->second->has_cuts() ) _POLXmon.emplace( mon, *itv->second );
    };
    for( auto const& entry : monomials ){
      t_mon part;
      for( auto const& [ivar,iord] : _mon_of( entry ).expr ){
        seed( t_mon( ivar, iord ) );
        part += t_mon( ivar, iord );
        seed( part );
      }
    }
  }

  // Variables of the monomials (mc::SPolyBnd::add_monomial_variables). With relax, each is the
  // product of the basis functions of its variables with their cuts: a chain of bilinear terms,
  // or a multilinear term (options.SCPOLY.PRODUCT), whose envelopes need the ranges centred at
  // zero that the Chebyshev polynomials have; a chain for the expressions of the DAG, which are
  // built as chains. Otherwise, variables with their ranges for the quadratic forms to define.
  // They are variables of the DAG rather than auxiliary variables of the image, so that they keep
  // their breakpoints from a relaxation to the next (see refine_polrelax)
  t_bnd::add_monomial_variables( &_POLenv, monomials, BASIS, _POLXop, _POLXmon,
    indag? t_bnd::BILINEAR: options.SCPOLY.PRODUCT, relax,
    [this,indag]( t_mon const& mon, T const& range ){ return PolVar<T>( &_POLenv, _get_mon( mon, indag ), range, true ); } );

  // The expressions relaxed here have their cuts: another method does not make them again
  if( indag )
    for( auto const& [mon,polvar] : _POLXmon ){
      if( mon.tord < 2 ) continue;
      auto const itv = _POLenv.Vars().find( polvar.var().id() );
      if( itv != _POLenv.Vars().end() ) itv->second->set_cuts();
    }

#ifdef CANON__MINLPBND_DEBUG_MON
  std::cout << "Monomial map:" << std::endl;
  for( auto const& [mon,polvar] : _POLXmon )
    std::cout << " " << mon.display(BASIS) << " == " << polvar
              << " (DAG: " << polvar.var() << "): " << polvar.range() << std::endl;
  std::cout << _POLenv;
  { int dum; std::cout << "PAUSED --"; std::cin >> dum; }
#endif
}

template <typename T>
inline void
MINLPBND<T>::_record_mon
()
{
  // Variables of the monomials of this relaxation, for refine_polrelax: the cuts appended to the
  // image without an operation of the DAG do not mark their variables as taking part in cuts
  for( auto const& [mon,polvar] : _POLXmon )
    if( polvar.id().first != PolVar<T>::AUXCONT && polvar.id().first != PolVar<T>::AUXINT )
      _Xmonpart.insert( polvar.var().id() );
}

template <typename T>
inline FFVar const&
MINLPBND<T>::_get_mon
( t_mon const& mon, bool const indag )
{
  auto itXmon = _pXmon->find( mon );
  if( itXmon != _pXmon->end() ) return itXmon->second;

  // A free variable of the DAG for a monomial of a relaxation method, made once: the monomial is
  // not an expression of the DAG
  if( !indag || mon.tord < 2 ){
    FFVar Xmon( _dag );
    return _pXmon->emplace( mon, *_dag->find_var( Xmon ) ).first->second;
  }

  // The expression of a monomial in the model variables: a chain of bilinear terms in the order
  // of the variables, as mc::SPolyBnd::add_monomial_variables relaxes it
  std::map< unsigned, FFVar > Xvar1;
  for( auto const& [ivar,iord] : mon.expr ) Xvar1.emplace( ivar, _Xvar[ivar] );
  FFVar Xmon = t_bnd::monomial( mon, t_poly::Options::MONOM, Xvar1, false, t_bnd::BILINEAR );
  return _pXmon->emplace( mon, *_dag->find_var( Xmon ) ).first->second;
}


template <typename T>
inline void
MINLPBND<T>::_set_cuts_SQ
( t_quad& SQenv, std::set<unsigned> const& ndxF, bool const chkrem,
  typename MINLPBND<T>::Options::POLYREL const& POLYOPT )
{
  // Add cuts for entries in MatFct. A function whose coefficients hold parameters has one
  // quadratic form for each parameter monomial in its coefficients, at consecutive positions
  // (see mc::SQuad::ParFct): they are combined at the current parameter values
  auto itF = ndxF.cbegin();
  auto const& ParFct = SQenv.ParFct();
  unsigned const nquad = SQenv.MatFct().size();
  t_quad::map_SQuad matpar;
  // Products of two monomials separately (DCCUTS 0 or 2) and parts of the forms decomposed into
  // squares (DCCUTS 1 or 2), as mc::FFSPoly does
  std::vector<typename t_bnd::QuadOptions> vqopt;
  for( bool const DC : { false, true } ){
    if( DC? !POLYOPT.DCCUTS: POLYOPT.DCCUTS == 1 ) continue;
    vqopt.push_back( _quadcuts_options( POLYOPT, DC ) );
  }
  for( unsigned iquad=0; iquad<nquad; ){
    if( itF == ndxF.cend() )
      throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::INTERN );
    unsigned const iquad0 = iquad, ipol = ParFct[iquad].first;
    for( ; iquad < nquad && ParFct[iquad].first == ipol; ++iquad ){}
    bool const single = ( iquad == iquad0+1 && !ParFct[iquad0].second.tord );
    if( !single ){
      matpar.clear();
      for( unsigned k=iquad0; k<iquad; ++k ){
        double const parval = MINLPREF<T>::_parmon_value( ParFct[k].second );
        for( auto const& [ijmon,coef] : SQenv.MatFct()[k] ) matpar[ijmon] += parval * coef;
      }
    }
    auto const& mat = ( single? SQenv.MatFct()[iquad0]: matpar );
    // Cuts of the function within the remainder of its quadratic form
    for( auto const& qopt : vqopt )
      t_bnd::add_quadratic_cuts( &_POLenv, nullptr, _POLFvar[*itF], chkrem? _SCMFvar[*itF].R(): T(0.), mat,
                                 _POLXmon, _POLXprodmon, qopt );
    ++itF;
  }

  // Check entries in MatRed
#ifdef CANON__MINLPBND_DEBUG_SQ
  unsigned ired = 0;
#endif
  for( auto const& mat : SQenv.MatRed() ){
    for( auto const& qopt : vqopt )
      t_bnd::add_quadratic_cuts( &_POLenv, nullptr, PolCut<T>::EQ, mat, _POLXmon, _POLXprodmon, qopt );
#ifdef CANON__MINLPBND_DEBUG_SQ
    std::cout << "Reduction cuts #" << ++ired << std::endl;
#endif
  }

  // Check entries in MatPSD
  if( POLYOPT.PSDCUTS ){
#ifdef CANON__MINLPBND_DEBUG_SQ
    unsigned ipsd = 0;
#endif
    SQenv.tighten( POLYOPT.PSDCUTS>1? true: false );
    auto const qoptpsd = _quadcuts_options( POLYOPT, false );
    for( auto const& mat : SQenv.MatPSD() ){
      t_bnd::add_quadratic_cuts( &_POLenv, nullptr, PolCut<T>::GE, mat, _POLXmon, _POLXprodmon, qoptpsd );
#ifdef CANON__MINLPBND_DEBUG_SQ
      std::cout << "PSD cuts #" << ++ipsd << std::endl;
#endif
    }
  }
}

template <typename T>
inline typename MINLPBND<T>::t_bnd::QuadOptions
MINLPBND<T>::_quadcuts_options
( typename MINLPBND<T>::Options::POLYREL const& POLYOPT, bool const DC )
const
{
  typename t_bnd::QuadOptions qopt;
  qopt.DCCUTS     = DC;
  qopt.DCTOL      = POLYOPT.DCTOL;
  qopt.DCMAXRATIO = POLYOPT.DCMAXRATIO;
  qopt.INF        = BASE_OPT::INF;
  return qopt;
}

template <typename T>
template <typename U>
inline double
MINLPBND<T>::_dH
( U const& X, U const& Y )
{
  return std::max( std::fabs(Op<U>::l(X)-Op<U>::l(Y)),
                   std::fabs(Op<U>::u(X)-Op<U>::u(Y)) );
}

template <typename T>
template <typename U>
inline double
MINLPBND<T>::_reducrel
( unsigned const n, U const* Xred, U const* X )
{
  double drel = 0.;
  for( unsigned ip=0; ip<n; ip++ )
    drel = std::max( drel, _dH( Xred[ip], X[ip] ) / Op<T>::diam( X[ip] ) );
  return drel;
}

template <typename T>
template <typename U>
inline double
MINLPBND<T>::_reducrel
( unsigned const n, U const* Xred, U const* X, U const* X0 )
{
  double drel = 0.;
  for( unsigned ip=0; ip<n; ip++ )
    drel = std::max( drel, _dH( Xred[ip], X[ip] ) / Op<T>::diam( X0[ip] ) );
  return drel;
}

template <typename T>
inline
void
MINLPBND<T>::Options::display
( std::ostream& out )
const
{
  // Display MINLPREF Options
  MINLPREF<T>::Options::display( out );
  
  // Display MINLPBND Options
  out << std::left;
  out << std::setw(60) << "  POLYHEDRAL RELAXATION APPROACH" << "[";
  for( auto && meth : RELAXMETH ){
   switch( meth ){
    case DRL:    out << " DRL";    break;
    case DRLQ:   out << " DRLQ";   break;
    case SCDRL:  out << " SCDRL";  break;
    case SCQ:    out << " SCQ";    break;
   }
  }
  out << " ]" << std::endl;
  out << std::setw(60) << "  ORDER OF CHEBYSHEV MODEL PROPAGATION";
  switch( SCMODPROP ){
   case 0:  out << "-\n"; break;
   default: out << SCMODPROP << std::endl; break;
  }
  out << std::setw(60) << "  ORDER OF CHEBYSHEV-DERIVED CUTS";
  if( !SCMODCUTS)
    switch( SCMODPROP ){
     case 0:  out << "-\n"; break;
     default: out << SCMODPROP << std::endl; break;
    }
  else 
    switch( SCMODCUTS ){
     case 0:  out << "-\n"; break;
     default: out << std::min(SCMODPROP,SCMODCUTS) << std::endl; break;
    }
  out << std::setw(60) << "  BREAKPOINTS AROUND THE RELAXATION POINT (WIDTH/DELTA)";
  if( BKPTDELTA > 0. ) out << BKPTDELTA << std::endl;
  else                 out << "-\n";
  out << std::setw(60) << "  VARIABLES GIVEN BREAKPOINTS"
      << ( BKPTVARS == ORIGVARS? "ORIGINAL": BKPTVARS == MODELVARS? "MODEL": "ALL" ) << std::endl;
  out << std::setw(60) << "  MAXIMUM OPTIMIZATION-BASED REDUCTION LOOPS"
      << OBBTMAX << std::endl;
  out << std::setw(60) << "  THRESHOLD FOR OPTIMIZATION-BASED REDUCTION LOOP"
      << std::fixed << std::setprecision(0)
      << OBBTTHRES*1e2 << "%\n";
  out << std::setw(60) << "  BACKOFF FOR OPTIMIZATION-BASED REDUCTION"
      << std::scientific << std::setprecision(1)
      << OBBTBKOFF << std::endl;
  out << std::setw(60) << "  MIP SOLVER"
      << MIP::name( MIPSLV.SOLVER ) << std::endl;
}

} // end namescape mc

#endif
