// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

/*!
\page page_SQUADOPT Decomposition of Sparse Polynomials into Quadratic Forms with Fewest Auxiliary Variables
\author Benoit Chachuat
\version 5
\date 2026
\bug mc::SQuadOpt::optimize only working with default argument OnlyminOrd=2 presently.

The class mc::SQuadOpt defined in <tt>squadopt.hpp</tt> derives from the class mc::SQuad of MC++ (<tt>squad.hpp</tt>), which reformulates sparse multivariate polynomials into a set of quadratic forms via the introduction of auxiliary variables, with a heuristic decomposition that needs no solver: the algorithm, the processing of the polynomials, their parameters and the options of the decomposition are described on the page of mc::SQuad in the documentation of MC++. mc::SQuadOpt adds the search for a decomposition with the fewest auxiliary variables, by mixed-integer programming with mc::MIPSLV. An object of mc::SQuadOpt is used as one of mc::SQuad:

\code
      #include "squadopt.hpp"
      ...
      mc::SQuadOpt<> SQF;
      SQF.process( NP, P, &mc::SPoly<>::mapmon );
      SQF.optimize();
\endcode


\section sec_SQUADOPT_optim How do I minimize the number of auxiliary variables in my reformulation?

Having decomposed a set of multivariate polynomials into quadratic forms using the heuristic algorithm of mc::SQuad (Algorithm 1 on its page in the documentation of MC++), one may seek to further improve the decomposition by minimizing the number of auxiliary variables needed. Altough computing such a minimal decomposition is NP-hard in general, it can be automated using mixed-integer programming (MIP) and may be tractable for simple multivariate polynomials. The MIP model implemented in class mc::SQuadOpt is the following, with bilinear terms that only GUROBI can handle among the MIP solvers of mc::MIPSLV (the option <tt>MIPSLV.SOLVER</tt> must be mc::MIPSLV::GUROBI, its default in mc::SQuadOpt):

\f{align*}
\displaystyle\min_{\boldsymbol{z},\boldsymbol{\nu}^{\rm L},\boldsymbol{\nu}^{\rm R},\boldsymbol{\beta},\boldsymbol{\omega}^{\rm L},\boldsymbol{\omega}^{\rm R}}\ & \sum_{k=1}^{n_a} z_k\\
\displaystyle\text{s.t.}\ \ \
& \sum_{i=1}^{n_x+k-1} \nu^{\rm L}_{k,i} = z_k,\ \ k=1\ldots n_a\\
& \sum_{i=1}^{n_x+k-1} \nu^{\rm R}_{k,i} = z_k,\ \ k=1\ldots n_a\\
& \sum_{i=1}^{n_x+n_a} \omega^{\rm L}_{j,i} = 1,\ \ j=1\ldots n_m\\
& \sum_{i=1}^{n_x+n_a} \omega^{\rm R}_{j,i} \leq 1,\ \ j=1\ldots n_m\\
& \omega^{\rm L}_{j,k} \leq z_k,\ \ j=1\ldots n_m,\ \ k=1\ldots n_a\\
& \omega^{\rm R}_{j,k} \leq z_k,\ \ j=1\ldots n_m,\ \ k=1\ldots n_a\\
& \beta_{k,i} = \nu^{\rm L}_{k,i} + \nu^{\rm R}_{k,i} + \sum_{l=1}^{k-1} \left(\nu^{\rm L}_{k,n_x+l} + \nu^{\rm R}_{k,n_x+l}\right) \beta_{l,i},\ \ i=1\ldots n_x,\ \ k=1\ldots n_a\\
& \alpha_{j,i} = \omega^{\rm L}_{j,i} + \omega^{\rm R}_{j,i} + \sum_{l=1}^{n_a} \left(\omega^{\rm L}_{j,n_x+l} + \omega^{\rm R}_{j,n_x+l}\right) \beta_{l,i},\ \ i=1\ldots n_x,\ \ j=1\ldots n_m\\
& z_k, \nu^{\rm L}_{k,i}, \nu^{\rm R}_{k,i}, \omega^{\rm L}_{j,i}, \omega^{\rm R}_{j,i}\in\{0,1\},\ \beta_{k,i}\in[0,\max\{\alpha_{j,i}: j=1\ldots n_m\}],\ \ i=1\ldots n_x+n_a,\ \ j=1\ldots n_m,\ \ k=1\ldots n_a
\f}
where the following sets and variables are used:
- \f$n_m\f$, number of monomial terms to decompose, given by \f$m_{j} := \xi_1^{\alpha_{j,1}}\cdots \xi_{n_x}^{\alpha_{j,n_x}},\ j = 1\ldots n_m\f$
- \f$n_x\f$, original number of variables, \f$x_i=\xi_i,\ i=1\ldots n_x\f$
- \f$n_a\f$, maximal number of auxiliary variables; e.g., determined using the heuristic approach of mc::SQuad
- \f$z_k\f$, whether the auxiliary \f$\xi_{n_x+k},\ k=1\ldots n_a\f$ is used in decomposition
- \f$\nu^{\rm L}_{k,i},\nu^{\rm R}_{k,i}\f$, whether the variable or auxiliary \f$\xi_{i},\ i=1\ldots n_x+k-1\f$ decomposes the auxiliary \f$\xi_{n_x+k},\ k=1\ldots n_a\f$
- \f$\beta_{k,i}\f$, degree of variable \f$\xi_{i},\ i=1\ldots n_x\f$ in the auxiliary \f$\xi_{n_x+k},\ k=1\ldots n_a\f$
- \f$\omega^{\rm L}_{j,i}, \omega^{\rm R}_{j,i}\f$, whether the variable or auxiliary \f$\xi_{i}, i=1\ldots n_x+n_a\f$ decomposes the monomial \f$m_{j},\ j = 1\ldots n_m\f$
.

The following symmetry breaking constraints may also be used to expedite convergence:

\f{align*}
& z_k \geq z_{k+1},\ \ k=1\ldots n_a-1\\[.5em]
& \beta_{k,i} \leq z_k\ \max\{\alpha_{j,i}: j=1\ldots n_m\},\ \ i=1\ldots n_x,\ \ k=1\ldots n_a\\
& \sum_{i=1}^{n_x} \beta_{k,i} \leq \sum_{i=1}^{n_x} \beta_{k+1,i} + (1-z_{k+1})\left(\max\left\{\sum_{i=1}^{n_x}\alpha_{j,i}: j=1\ldots n_m\right\}-1\right),\ \ k=1\ldots n_a-1\\
& \sum_{i=1}^{n_x} \beta_{k,i} \leq \max\left\{\sum_{i=1}^{n_x}\alpha_{j,i}: j=1\ldots n_m\right\}-1\ \ k=1\ldots n_a-1\\[.5em]
& (\overline{\nu}^{\rm L}_k-i)\, \nu^{\rm L}_{k,i} = 0,\ \ i=1\ldots n_x+k-1,\ \ k=1\ldots n_a\\
& (\overline{\nu}^{\rm U}_k-i)\, \nu^{\rm U}_{k,i} = 0,\ \ i=1\ldots n_x+k-1,\ \ k=1\ldots n_a\\
& \overline{\nu}^{\rm L}_k \leq \overline{\nu}^{\rm U}_k,\ \ k=1\ldots n_a\\
& \overline{\nu}^{\rm U}_k \leq \overline{\nu}^{\rm U}_{k+1},\ \ k=1\ldots n_a-1\\
& \overline{\nu}^{\rm L}_k \leq \overline{\nu}^{\rm L}_{k+1} - 1 + (n_x+k) (\overline{\nu}^{\rm U}_{k+1}-\overline{\nu}^{\rm U}_k),\ \ k=1\ldots n_a-1\\
& 0 \leq \overline{\nu}^{\rm L}_k, \overline{\nu}^{\rm U}_k \leq n_x+k-1,\ \ k=1\ldots n_a\\[.5em]
& (\overline{\omega}^{\rm L}_j-i)\, \omega^{\rm L}_{j,i} = 0,\ \ i=1\ldots n_x+n_a,\ \ j=1\ldots n_m\\
& (\overline{\omega}^{\rm U}_j-i)\, \omega^{\rm U}_{j,i} = 0,\ \ i=1\ldots n_x+n_a,\ \ j=1\ldots n_m\\
& \overline{\omega}^{\rm L}_j \leq \overline{\omega}^{\rm U}_j,\ \ j=1\ldots n_m\\
& 0 \leq \overline{\omega}^{\rm L}_j, \overline{\omega}^{\rm U}_j \leq n_x+n_a,\ \ j=1\ldots n_m
\f}
where the following extra variables are used:
- \f$\overline{\nu}^{\rm L}_k,\overline{\nu}^{\rm R}_k\f$, index \f$i=1\ldots n_x+k-1\f$ of variable or auxiliary \f$\xi_{i}\f$ decomposing the auxiliary \f$\xi_{n_x+k},\ k=1\ldots n_a\f$
- \f$\overline{\omega}^{\rm L}_j,\overline{\omega}^{\rm R}_j\f$, index \f$i=1\ldots n_x+n_a\f$ of variable or auxiliary \f$\xi_{i}\f$ decomposing the monomial \f$m_{j},\ j = 1\ldots n_m\f$
.

Continuing the illustrative example on the page of mc::SQuad -- the polynomial \f$(x_0+x_1^2-2x_2)^3\f$ --, a minimal quadratic form is computed by calling the method <a>mc::SQuadOpt::optimize</a>:
\code
      SQF.optimize();
      std::cout << "\nSparse quadratic forms:\n" << SQF;
\endcode
By default, this optimization may be warm-started with the heuristic decomposition obtained from the method <a>mc::SQuad::process</a>. In particular, the redundant constraints are ignored. The final line displays the minimal quadratic forms:
\verbatim
Sparse quadratic forms:

  9 Monomials: [ 1 [0] [1] [2] [0]^2 [1]^2 [2]^2 [0]·[1]^2 [1]^4 ]

  Quadratic form for P[0]:
    1.00000e+00    ( [0] ; [0]^2 )
    1.20000e+01    ( [0] ; [2]^2 )
    3.00000e+00    ( [0] ; [0]·[1]^2 )
    3.00000e+00    ( [0] ; [1]^4 )
   -6.00000e+00    ( [2] ; [0]^2 )
   -8.00000e+00    ( [2] ; [2]^2 )
   -1.20000e+01    ( [2] ; [0]·[1]^2 )
   -6.00000e+00    ( [2] ; [1]^4 )
    1.20000e+01    ( [1]^2 ; [2]^2 )
    1.00000e+00    ( [1]^2 ; [1]^4 )

  Quadratic form for P[1]:
   -1.00000e+00    ( 1 ; 1 )
    2.00000e+00    ( [1] ; [1] )

  Auxiliary quadratic form #1:
    1.00000e+00    ( 1 ; [1]^2 )
   -1.00000e+00    ( [1] ; [1] )

  Auxiliary quadratic form #2:
    1.00000e+00    ( 1 ; [0]·[1]^2 )
   -1.00000e+00    ( [0] ; [1]^2 )

  Auxiliary quadratic form #3:
    1.00000e+00    ( 1 ; [2]^2 )
   -1.00000e+00    ( [2] ; [2] )

  Auxiliary quadratic form #4:
    1.00000e+00    ( 1 ; [1]^4 )
   -1.00000e+00    ( [1]^2 ; [1]^2 )

  Auxiliary quadratic form #5:
    1.00000e+00    ( 1 ; [0]^2 )
   -1.00000e+00    ( [0] ; [0] )
\endverbatim

These results, therfore, show that a minimum of 5 auxiliary variables only are needed to decompose the multivariate polynomials into quadratic forms: \f$\xi_4:=x_0^2, \xi_5:=x_1^2, \xi_6:=x_2^2, \xi_7:=x_0\cdot x_1^2, \xi_8:=x_1^4\f$. The resulting decomposition is given by:
\f{align*}
  q_0(\xi_0,\ldots,\xi_8) =\ & \xi_1\cdot\xi_4 + 12 \xi_1\cdot\xi_6 + 3 \xi_1\cdot\xi_7 + 3 \xi_1\cdot\xi_8 - 6 \xi_3\cdot\xi_4 - 8 \xi_3\cdot\xi_6 - 12 \xi_3\cdot\xi_7 - 6 \xi_3\cdot\xi_8 + 12 \xi_3 \xi_7 + 12 \xi_5\cdot\xi_6 + \xi_5\cdot\xi_8\\
  q_1(\xi_0,\ldots,\xi_8) =\ & - \xi_0^2 + 2 \xi_2^2
\f}
with the following 8 auxiliary quadratic constraints are also generated:
\f{align*}
  \xi_0\cdot\xi_4 - \xi_1^2 =\ & 0\\
  \xi_0\cdot\xi_5 - \xi_2^2 =\ & 0\\
  \xi_0\cdot\xi_6 - \xi_3^2 =\ & 0\\
  \xi_0\cdot\xi_7 - \xi_1\cdot\xi_5 =\ & 0\\
  \xi_0\cdot\xi_8 - \xi_5^2 =\ & 0\\
\f}

Note that this minimal decomposition is currently implemented for polynomials expressed in monomial basis only.


\section sec_SQUADOPT_opt What are the options in mc::SQuadOpt and how do I set them?

The public member mc::SQuadOpt::options holds the options of mc::SQuad -- <tt>BASIS</tt>, <tt>ORDER</tt>, <tt>PREPROC</tt>, <tt>REDUC</tt>, <tt>CHKTOL</tt>, <tt>DISPLEN</tt> -- and those of the optimization:

<TABLE border="1">
 <TR><TH><b>Name</b>  <TD><b>Type</b> <TD><b>Default</b> <TD><b>Description</b>
 <TR><TD><tt>mc::SQuadOpt::Options::MIPFIXEDBASIS</tt> <TD><tt>bool</tt> <TD>false <TD>Whether to restrict the candidate monomials to the basis of the heuristic decomposition
 <TR><TD><tt>mc::SQuadOpt::Options::MIPSYMCUTS</tt> <TD><tt>unsigned</tt> <TD>2 <TD>Level of symmetry breaking cuts in the MIP model
 <TR><TD><tt>mc::SQuadOpt::Options::MIPSLV</tt> <TD><tt>mc::MIPSLV<mc::Interval>::Options</tt> <TD>see below <TD>Options of the MIP solver (see mc::MIPSLV). The solver <tt>MIPSLV.SOLVER</tt> is GUROBI, the only one that handles the bilinear terms of the MIP model: another solver is refused with mc::SQuadOpt::Exceptions::MIPQUAD. The other defaults are those of mc::MIPSLV, except: <tt>FEASTOL</tt> and <tt>OPTIMTOL</tt> 1e-7, <tt>MIPRELGAP</tt> and <tt>MIPABSGAP</tt> 1e-3, <tt>TIMELIMIT</tt> 600 s, and <tt>GUROBI.HEURISTICS</tt> 0.2. With <tt>MIPSLV.DISPLEVEL</tt> greater than 1, the MIP model is also displayed before and after the solve
</TABLE>

The options belong to the object and are copied with it; the same object is read by the members of mc::SQuad (mc::SQuad::options refers to it).


\section sec_SQUADOPT_err What Errors Can Be Encountered during the Optimization?

An object of type mc::SQuadOpt::Exceptions is thrown by mc::SQuadOpt::optimize; the members inherited from mc::SQuad throw mc::SQuad::Exceptions.

<TABLE border="1">
 <TR><TH><b>Number</b> <TD><b>Description</b>
 <TR><TH><tt>1</tt> <TD>MIP solver selected in <tt>MIPSLV.SOLVER</tt> not compiled in
 <TR><TH><tt>2</tt> <TD>MIP solver selected in <tt>MIPSLV.SOLVER</tt> cannot handle the bilinear terms of the MIP model: only GUROBI can
 <TR><TH><tt>-33</tt> <TD>Internal error
</TABLE>
*/

// bug: optimization with fixed basis needs warm-start enabled

#ifndef CANON__SQUADOPT_HPP
#define CANON__SQUADOPT_HPP

#include "squad.hpp"
#include "interval.hpp"
#include "mipslv.hpp"
#if defined(__GLIBC__)
  #include <fenv.h>
#endif

#undef  CANON__SQUAD_CHECK_START

namespace mc
{
//! @brief C++ class for reformulation of sparse polynomial models as a set of quadratic forms with the fewest auxiliary variables
////////////////////////////////////////////////////////////////////////
//! mc::SQuadOpt derives from the class mc::SQuad of MC++, which
//! reformulates sparse polynomial models as a set of quadratic forms
//! via the introduction of auxiliary variables (lifting) with a
//! heuristic decomposition. It adds the minimization of the number of
//! auxiliary variables by mixed-integer programming (mc::MIPSLV), with
//! the options of its solver.
////////////////////////////////////////////////////////////////////////
template <typename KEY=unsigned, typename COMP=std::less<unsigned>>
class SQuadOpt
: public SQuad<KEY,COMP>
////////////////////////////////////////////////////////////////////////
{
public:

  typedef SQuad<KEY,COMP> t_Base;
  using typename t_Base::t_SMon;
  using typename t_Base::t_SPoly;
  using typename t_Base::set_SVar;
  using typename t_Base::set_SMon;
  using typename t_Base::set_pSMon;
  using typename t_Base::map_SPoly;
  using typename t_Base::key_SQuad;
  using typename t_Base::set_SQuad;
  using typename t_Base::map_SQuad;
  using typename t_Base::vecmap_SPoly;
  typedef MIPSLV<Interval> t_MIP;

  //! @brief Options of mc::SQuadOpt: those of mc::SQuad and those of the optimization -- of each object, copied with it
  struct Options
  : public t_Base::Options
  {
    //! @brief Reset options
    void reset
      ()
      {
        t_Base::Options::reset();
        MIPFIXEDBASIS = false;
        MIPSYMCUTS    = 2;
        MIPSLV.reset();
        MIPSLV.SOLVER     = t_MIP::GUROBI;
        MIPSLV.FEASTOL    = 1e-7;
        MIPSLV.OPTIMTOL   = 1e-7;
        MIPSLV.MIPRELGAP  = 1e-3;
        MIPSLV.MIPABSGAP  = 1e-3;
        MIPSLV.TIMELIMIT  = 600;
        MIPSLV.DISPLEVEL  = 1;
#if defined(CANON__USE_GUROBI)
        MIPSLV.GUROBI.HEURISTICS = 0.2;
#endif
      }

    //! @brief Constructor
    Options()
      { reset(); }

    //! @brief Assignment of mc::SQuadOpt::Options
    Options& operator=
      ( Options const& opt )
      {
        t_Base::Options::operator=( opt );
        MIPFIXEDBASIS   = opt.MIPFIXEDBASIS;
        MIPSYMCUTS      = opt.MIPSYMCUTS;
        MIPSLV          = opt.MIPSLV;
        return *this;
      }

    //! @brief Whether to restrict candidate monomials to the basis provided by greedy heuristic
    bool MIPFIXEDBASIS;
    //! @brief Level of symmetry breaking cuts in MIP
    unsigned MIPSYMCUTS;
    //! @brief Options of the MIP solver, which must be GUROBI for the bilinear terms of the MIP model
    typename t_MIP::Options MIPSLV;
  };

  //! @brief Exceptions of mc::SQuadOpt (the members inherited from mc::SQuad throw mc::SQuad::Exceptions)
  class Exceptions
  {
   public:
    //! @brief Enumeration type for SQuadOpt exception handling
    enum TYPE{
      MIPERR = 1,     //!< MIP solver selected in options.MIPSLV.SOLVER not compiled in
      MIPQUAD,        //!< MIP solver selected in options.MIPSLV.SOLVER cannot handle the bilinear terms of the MIP model: only GUROBI can
      INTERNAL = -33  //!< Internal error
    };
    //! @brief Constructor for error <a>ierr</a>
    Exceptions( TYPE ierr ) : _ierr( ierr ){}
    //! @brief Error flag
    int ierr(){ return _ierr; }
    //! @brief Error description
    std::string what(){
      switch( _ierr ){
       case MIPERR:
        return "mc::SQuadOpt\t Mixed-integer programming solver not compiled in";
       case MIPQUAD:
        return "mc::SQuadOpt\t Mixed-integer programming solver cannot handle bilinear terms, select GUROBI";
       case INTERNAL:
       default:
        return "mc::SQuadOpt\t Internal error";
      }
    }
   private:
    TYPE _ierr;
  };

protected:

  //! @brief Storage of the options of the object, which mc::SQuad reads too
  Options _optopt;

public:

  //! @brief Options of the object: those of mc::SQuad and those of the optimization
  Options& options;

protected:

  using t_Base::_SetMon;
  using t_Base::_ActMon;
  using t_Base::_MatFct;
  using t_Base::_SetPar;
  using t_Base::_ParFct;
  using t_Base::_MatRed;
  using t_Base::_MatPSD;
  using t_Base::_reorder;
  using t_Base::_insert;

  //! @brief whether the MIP solver has sent an exception
  bool                    _MIPexcpt;

  //! @brief Set of monomials in MIP optimization model
  set_SMon                _MIP_SetMon;

  //! @brief Dummy monomial storing partipating variables and their higest degrees in MIP optimization model
  t_SMon                  _MIP_VarDeg;

  //! @brief MIP model, solved with the solver selected in options.MIPSLV.SOLVER
  t_MIP                   _MIP;

  //! @brief vector of binary variables indicating active auxiliary variables
  std::vector<MIPVar>     _MIP_auxbin;

  //! @brief vector of continuous variables describing the monomial structure of auxiliary variables
  std::vector<std::vector<MIPVar>> _MIP_auxexp;
  std::vector<MIPExpr>    _MIP_auxexpsum;

  //! @brief vectors of binary variables describing the quadratic decomposition of auxiliary variables
  std::vector<std::vector<MIPVar>> _MIP_auxdec1;
  std::vector<std::vector<MIPVar>> _MIP_auxdec2;
  std::vector<MIPVar>     _MIP_auxndx1;
  std::vector<MIPVar>     _MIP_auxndx2;

  //! @brief vectors of binary variables describing the quadratic decomposition of monomials
  std::vector<std::vector<MIPVar>> _MIP_mondec1;
  std::vector<std::vector<MIPVar>> _MIP_mondec2;
  std::vector<MIPVar>     _MIP_monndx1;
  std::vector<MIPVar>     _MIP_monndx2;

public:

  //! @brief Default Constructor
  SQuadOpt
    ()
    : t_Base( _optopt ), options( _optopt ), _MIPexcpt( false )
    {}

  //! @brief Copy constructor -- copies the options and the quadratic forms (the keys of their coefficient maps
  //!        point to the monomials of the copy), not the state of the MIP optimization
  SQuadOpt
    ( SQuadOpt<KEY,COMP> const& other )
    : t_Base( other, _optopt ), options( _optopt ), _MIPexcpt( false )
    { options = other.options; }

  //! @brief Copy assignment -- copies the options and the quadratic forms, not the state of the MIP optimization
  SQuadOpt<KEY,COMP>& operator=
    ( SQuadOpt<KEY,COMP> const& other )
    {
      if( this != &other ){ t_Base::operator=( other ); options = other.options; }
      return *this;
    }

  //! @brief Destructor
  virtual ~SQuadOpt
    ()
    {}

  //! @brief Release the MIP model and solver (e.g. its licence); safe to call before
  //!        destruction to control teardown order relative to other objects using the solver
  void release_mip
    ()
    { _MIP.release(); }

  //! @brief Whether the last call to optimize could not solve its MIP model, in which case the
  //!        quadratic forms are unchanged
  bool mip_failed
    ()
    const
    { return _MIPexcpt; }

  //! @brief Optimize the quadratic expressions for minimum number of auxiliaries, with the MIP
  //!        solver GUROBI (the MIP model has bilinear terms); the quadratic forms are unchanged
  //!        if no solution of the MIP model is found (mip_failed)
  void optimize
    ( bool const warmStart=true );

protected:

  //! @brief Encode MIP optimization model for minimal decomposition
  void _MIP_encode
    ( unsigned const maxAux, unsigned const minOrd );

  //! @brief Decode MIP optimal solution for minimal decomposition
  void _MIP_decode
    ( unsigned const minOrd );

  //! @brief Reset variable vectors in MIP optimization model
  void _MIP_reset
    ();

  //! @brief Initialize MIP optimization model with current decomposition
  void _MIP_initialize
    ( unsigned const minOrd );

  //! @brief Solve MIP optimization model
  void _MIP_solve
    ();

  //! @brief Display MIP current point
  void _MIP_display
    ( bool const opt, std::ostream& os=std::cout )
    const;
};

////////////////////////////////////////////////////////////////////////

template <typename KEY, typename COMP>
inline void
SQuadOpt<KEY,COMP>::optimize
( bool const warmStart )
{
  if( options.BASIS != Options::MONOM ) return;
  if( !t_MIP::available( options.MIPSLV.SOLVER ) )
    throw Exceptions( Exceptions::MIPERR );
  if( options.MIPSLV.SOLVER != t_MIP::GUROBI )
    throw Exceptions( Exceptions::MIPQUAD );

  // Current number of auxiliaries
  unsigned maxAux = 0;
  for( auto const& mon : _SetMon ){
    if( mon.tord < 2 ) continue;
    maxAux++;
  }

  // Only working with minOrd = 2 currently
  unsigned const minOrd = 2;
  _MIPexcpt = false;
  if( !maxAux ) return; // no auxiliary variable to remove

  try{
    // Run MIP optimization for a minimal representation
    _MIP_encode( maxAux, minOrd );
    if( warmStart ) _MIP_initialize( minOrd );
    _MIP_solve();
#ifndef CANON__SQUAD_CHECK_START
    if( _MIP.has_solution() )
      _MIP_decode( minOrd );
    else
      _MIPexcpt = true;
#endif
  }
  catch( typename t_MIP::Exceptions const& e ){
    if( options.MIPSLV.DISPLEVEL )
      std::cout << e.what() << std::endl;
    _MIPexcpt = true;
  }
}

template <typename KEY, typename COMP>
inline void
SQuadOpt<KEY,COMP>::_MIP_encode
( unsigned const maxAux, unsigned const minOrd )
{
  // Reset variable vectors
  _MIP_reset();

  // Construct a set of monomials of degree minOrd or greater, and corresponding set of participating variables
  _MIP_SetMon.clear();
  _MIP_VarDeg.expr.clear(); _MIP_VarDeg.tord = 0;
  for( auto const& mat : _MatFct ){
    for( auto const& [ijmon,coef] : mat ){
      if( ijmon.first->tord + ijmon.second->tord < minOrd ) continue;
      auto const& [itmon,ins] = _MIP_SetMon.insert( *ijmon.first + *ijmon.second );
      if( ins ) _MIP_VarDeg.hull( *itmon );
    }
  }
  unsigned const maxDeg = _MIP_SetMon.rbegin()->tord;

  unsigned const nVar = _MIP_VarDeg.expr.size(); // Number of participating variables
  _MIP_auxbin.reserve( maxAux );   // z[k]: whether auxiliary x[nVar+k], 0<=k<maxAux, used in decomposition
  _MIP_auxexp.reserve( maxAux );   // b[k,i]: power of variable x[i], 0<=i<nVar, in auxiliary x[nVar+k], 0<=k<maxAux
  _MIP_auxdec1.reserve( maxAux );  // v1|2[k,i]: whether variable/auxiliary x[i], 0<=i<nVar+k, in decomposition of
  _MIP_auxdec2.reserve( maxAux );  //            auxiliary x[k], nVar<=k<nVar+maxAux
  _MIP_auxndx1.reserve( maxAux );  // v1|2[k]: index i of variable/auxiliary x[i], 0<=i<nVar+k, in decomposition of
  _MIP_auxndx2.reserve( maxAux );  //          auxiliary x[k], nVar<=k<nVar+maxAux

  // Variable names: z_k, b_k_i, vL|vR_k_i, iL|iR_k, wL|wR_j_i, jL|jR_j
  auto name = []( std::string const& s, unsigned const a, int const b=-1 )
    { return s + "_" + std::to_string( a ) + ( b < 0? "": "_" + std::to_string( b ) ); };

  MIPExpr obj; // number of auxiliary variables used
  for( unsigned k=0; k<maxAux; ++k ){
    // z[k] in {0,1} with corresponding cost coefficient c[k] = 1
    _MIP_auxbin.push_back( _MIP.add_variable( 0., 1., t_MIP::CONTINUOUS, name( "z", k ) ) );
    obj.add( 1., _MIP_auxbin[k] );
    // z[k] <= z[k-1]
    if( !options.MIPFIXEDBASIS && k )
      _MIP.add_constraint( _MIP_auxbin[k-1], BASE_OPT::GE, _MIP_auxbin[k] );

    // b[k,i] in [0,maxDeg(Var[i])], 0<=i<nVar
    // b[k,i] <= z[k] * maxDeg(Var[i]), 0<=i<nVar
    // (with a fixed basis, b[k,i] is semi-continuous with lower bound 0, i.e. continuous)
    _MIP_auxexp.push_back( std::vector<MIPVar>() );
    _MIP_auxexp[k].reserve( nVar );
    unsigned i = 0;
    for( auto const& [Var,maxExp] : _MIP_VarDeg.expr ){
      _MIP_auxexp[k].push_back( _MIP.add_variable( 0., maxExp, t_MIP::CONTINUOUS, name( "b", k, i++ ) ) );
      if( !options.MIPFIXEDBASIS )
        _MIP.add_constraint( _MIP_auxexp[k].back(), BASE_OPT::LE, (double)maxExp * _MIP_auxbin[k] );
    }

    // v1[k,i], v2[k,i] in {0,1}, 0<=i<nVar+k
    _MIP_auxdec1.push_back( std::vector<MIPVar>() );
    _MIP_auxdec2.push_back( std::vector<MIPVar>() );
    _MIP_auxdec1[k].reserve( nVar+k );
    _MIP_auxdec2[k].reserve( nVar+k );
    // SUM( 0<=i<nVar+k, v1[k,i] ) = z[k]
    // SUM( 0<=i<nVar+k, v2[k,i] ) = z[k]
    MIPExpr sum_auxdec1, sum_auxdec2;
    for( unsigned i=0; i<nVar+k; ++i ){
      _MIP_auxdec1[k].push_back( _MIP.add_variable( 0., 1., t_MIP::BINARY, name( "vL", k, i ) ) );
      _MIP_auxdec2[k].push_back( _MIP.add_variable( 0., 1., t_MIP::BINARY, name( "vR", k, i ) ) );
      sum_auxdec1.add( 1., _MIP_auxdec1[k][i] );
      sum_auxdec2.add( 1., _MIP_auxdec2[k][i] );
    }
    _MIP.add_constraint( sum_auxdec1, BASE_OPT::EQ, _MIP_auxbin[k] );
    _MIP.add_constraint( sum_auxdec2, BASE_OPT::EQ, _MIP_auxbin[k] );

    // v1[k], v2[k] in [0,nVar+k-1]
    if( !options.MIPFIXEDBASIS && options.MIPSYMCUTS > 1 ){
      _MIP_auxndx1.push_back( _MIP.add_variable( 0., nVar+k-1., t_MIP::CONTINUOUS, name( "iL", k ) ) );
      _MIP_auxndx2.push_back( _MIP.add_variable( 0., nVar+k-1., t_MIP::CONTINUOUS, name( "iR", k ) ) );
      if( options.MIPSYMCUTS == 2 ){
        // v1[k,i] * v1[k] = i * v1[k,i], v2[k,i] * v2[k] = i * v2[k,i] (bilinear)
        for( unsigned i=0; i<nVar+k; ++i ){
          _MIP.add_constraint( _MIP_auxdec1[k][i] * _MIP_auxndx1[k], BASE_OPT::EQ, (double)i * _MIP_auxdec1[k][i] );
          _MIP.add_constraint( _MIP_auxdec2[k][i] * _MIP_auxndx2[k], BASE_OPT::EQ, (double)i * _MIP_auxdec2[k][i] );
        }
      }
      else{
        MIPExpr sum1, sum2;
        for( unsigned i=0; i<nVar+k; ++i ){
          sum1.add( i, _MIP_auxdec1[k][i] );
          sum2.add( i, _MIP_auxdec2[k][i] );
        }
        _MIP.add_constraint( sum1 + (nVar+k-1.)*( 1. - _MIP_auxbin[k] ), BASE_OPT::EQ, _MIP_auxndx1[k] );
        _MIP.add_constraint( sum2 + (nVar+k-1.)*( 1. - _MIP_auxbin[k] ), BASE_OPT::EQ, _MIP_auxndx2[k] );
      }
      _MIP.add_constraint( _MIP_auxndx1[k], BASE_OPT::LE, _MIP_auxndx2[k] ); // symmetry breaking
      if( k ){
        _MIP.add_constraint( _MIP_auxndx2[k-1], BASE_OPT::LE, _MIP_auxndx2[k] ); // symmetry breaking
        _MIP.add_constraint( _MIP_auxndx1[k-1], BASE_OPT::LE, _MIP_auxndx1[k] - 1. + (nVar+k-1.) * ( _MIP_auxndx2[k] - _MIP_auxndx2[k-1] ) ); // symmetry breaking
      }
    }

    // b[k,i] = v1[k,i]+v2[k,i] + SUM( 0<=l<k, (v1[k,nVar+l]+v2[k,nVar+l])*b[l,i] ), 0<=i<nVar (bilinear)
    for( unsigned i=0; i<nVar; ++i ){
      MIPExpr sum_auxexp = _MIP_auxdec1[k][i] + _MIP_auxdec2[k][i];
      for( unsigned l=0; l<k; ++l ){
        sum_auxexp.add( 1., _MIP_auxdec1[k][nVar+l], _MIP_auxexp[l][i] );
        sum_auxexp.add( 1., _MIP_auxdec2[k][nVar+l], _MIP_auxexp[l][i] );
      }
      _MIP.add_constraint( sum_auxexp, BASE_OPT::EQ, _MIP_auxexp[k][i] );
    }
  }
  _MIP.set_objective( obj, BASE_OPT::MIN );

  unsigned const nMon = _MIP_SetMon.size(); // Number of monomials to be decomposed
  if( options.MIPSLV.DISPLEVEL > 1 )
    std::cout << "No monomials to decompose: " << nMon << std::endl;
  _MIP_mondec1.reserve( nMon );  // w1|2[j,i]: whether variable/auxiliary x[i], 0<=i<nVar+k, in decomposition of
  _MIP_mondec2.reserve( nMon );  //            monomial m[j], 0<=j<nMon

  auto jmon = _MIP_SetMon.cbegin();
  for( unsigned j=0; j<nMon; ++j, ++jmon ){
    // w1[j,i], w2[j,i] in {0,1}, 0<=i<nVar+maxAux
    _MIP_mondec1.push_back( std::vector<MIPVar>() );
    _MIP_mondec2.push_back( std::vector<MIPVar>() );
    _MIP_mondec1[j].reserve( nVar+maxAux );
    _MIP_mondec2[j].reserve( nVar+maxAux );
    // SUM( 0<=i<nVar+maxAux, w1[j,i] ) <= 1  could be 0 if monomial present
    // SUM( 0<=i<nVar+maxAux, w2[j,i] )  = 1
    MIPExpr sum_mondec1, sum_mondec2;
    for( unsigned i=0; i<nVar+maxAux; ++i ){
      _MIP_mondec1[j].push_back( _MIP.add_variable( 0., 1., t_MIP::BINARY, name( "wL", j, i ) ) );
      _MIP_mondec2[j].push_back( _MIP.add_variable( 0., 1., t_MIP::BINARY, name( "wR", j, i ) ) );
      sum_mondec1.add( 1., _MIP_mondec1[j][i] );
      sum_mondec2.add( 1., _MIP_mondec2[j][i] );
    }
    _MIP.add_constraint( sum_mondec1, BASE_OPT::LE, 1. );
    _MIP.add_constraint( sum_mondec2, BASE_OPT::EQ, 1. );

    // w1[j,nVar+k], w2[j,nVar+k] <= z[k] 0<=k<maxAux
    for( unsigned k=0; k<maxAux; ++k ){
      _MIP.add_constraint( _MIP_mondec1[j][nVar+k], BASE_OPT::LE, _MIP_auxbin[k] );
      _MIP.add_constraint( _MIP_mondec2[j][nVar+k], BASE_OPT::LE, _MIP_auxbin[k] );
    }

    // w1[j], w2[j] in [0,nVar+maxAux-1]
    if( !options.MIPFIXEDBASIS && options.MIPSYMCUTS > 1 ){
      _MIP_monndx1.push_back( _MIP.add_variable( 0., nVar+maxAux-1., t_MIP::CONTINUOUS, name( "jL", j ) ) );
      _MIP_monndx2.push_back( _MIP.add_variable( 0., nVar+maxAux-1., t_MIP::CONTINUOUS, name( "jR", j ) ) );
      // w1[j,i] * w1[j] = i * w1[j,i], w2[j,i] * w2[j] = i * w2[j,i] (bilinear)
      for( unsigned i=0; i<nVar+maxAux; ++i ){
        _MIP.add_constraint( _MIP_mondec1[j][i] * _MIP_monndx1[j], BASE_OPT::EQ, (double)i * _MIP_mondec1[j][i] );
        _MIP.add_constraint( _MIP_mondec2[j][i] * _MIP_monndx2[j], BASE_OPT::EQ, (double)i * _MIP_mondec2[j][i] );
      }
      _MIP.add_constraint( _MIP_monndx1[j], BASE_OPT::LE, _MIP_monndx2[j] ); // symmetry breaking
    }

    // a[j,i] = w1[j,i]+w2[j,i] + SUM( 0<=k<maxAux, (w1[j,nVar+k]+w2[j,nVar+k])*b[k,i] ), 0<=i<nVar (bilinear)
    auto imonvar = _MIP_VarDeg.expr.cbegin();
    for( unsigned i=0; i<nVar; ++i, ++imonvar ){
      MIPExpr sum_monexp = _MIP_mondec1[j][i] + _MIP_mondec2[j][i];
      for( unsigned k=0; k<maxAux; ++k ){
        sum_monexp.add( 1., _MIP_mondec1[j][nVar+k], _MIP_auxexp[k][i] );
        sum_monexp.add( 1., _MIP_mondec2[j][nVar+k], _MIP_auxexp[k][i] );
      }
      auto ivar = jmon->expr.find( imonvar->first );
      _MIP.add_constraint( sum_monexp, BASE_OPT::EQ, ivar != jmon->expr.cend()? (double)ivar->second: 0. );
    }
  }

  // 1: SUM( 0<=i<nVar, b[l,i] ) <= maxDeg(Mon[j], 0<=j<nMon), 0<=l<nAux
  // 2: SUM( 0<=i<nVar, b[l,i] ) <= SUM( 0<=i<nVar, b[l,i] ) + (1-z[l]) * (maxDeg(Mon[j], 0<=j<nMon)-1), 1<=l<nAux-1
  if( !options.MIPFIXEDBASIS && options.MIPSYMCUTS > 0 ){
    _MIP_auxexpsum.reserve( maxAux );  // sum( 0<=l<nAux, b[l,i] )
    // Add cuts type 1 if MIPSYMCUTS > 0
    for( unsigned l=0; l<maxAux; ++l ){
      MIPExpr sum_auxexp;
      for( unsigned i=0; i<nVar; ++i ) sum_auxexp.add( 1., _MIP_auxexp[l][i] );
      _MIP_auxexpsum.push_back( sum_auxexp );
      _MIP.add_constraint( _MIP_auxexpsum[l], BASE_OPT::LE, maxDeg-1. );
    }
    // Add cuts type 2 if MIPSYMCUT = 1 (otherwise conflicts with cuts in MIPSYMCUTS = 2)
    if( !options.MIPFIXEDBASIS && options.MIPSYMCUTS == 1 ){
      for( unsigned l=1; l<maxAux; ++l )
        _MIP.add_constraint( _MIP_auxexpsum[l-1], BASE_OPT::LE, _MIP_auxexpsum[l] + ( 1. - _MIP_auxbin[l] )*( maxDeg-1. ) );
    }
  }
}

template <typename KEY, typename COMP>
inline void
SQuadOpt<KEY,COMP>::_MIP_initialize
( unsigned const minOrd )
{
  unsigned const nVar   = _MIP_VarDeg.expr.size();
  unsigned const maxAux = _MIP_auxbin.size();
  std::map< t_SMon const*, key_SQuad, lt_pSMon<COMP> > mapDec;
  std::map< t_SMon const*, unsigned, lt_pSMon<COMP> > mapMon;
  std::vector< t_SMon const* > vecMon( nVar + maxAux );
  std::map< KEY, unsigned, COMP > mapVar;
  auto const* pone = &*_SetMon.cbegin();
  mapMon[ pone ] = nVar + maxAux;

  // Map participating variables
  unsigned i = 0;
  for( auto const& [var,expmax] : _MIP_VarDeg.expr ){
    mapVar[ var ] = i;
    auto itmon = _SetMon.find( t_SMon( var ) );
    assert( itmon != _SetMon.end() );
    mapMon[ &*itmon ] = i;
    vecMon[ i ] = &*itmon;
    ++i;
  }

  // Map auxiliary variables
  unsigned k = 0;
  for( auto const& mon : _SetMon ){
    if( mon.tord < minOrd ) continue;
    mapMon[ &mon ] = nVar + k;
    vecMon[ nVar + k ] = &mon;
    k++;
  }
#ifdef CANON__SQUAD_DEBUG_MIP
  std::cout << "\nvecMon:" << std::endl;
  k = 0;
  for( auto const& pmon : vecMon )
    std::cout << k++ << ": " << pmon->display( Options::MONOM ) << std::endl;
  std::cout << "\nmapMon:" << std::endl;
  for( auto const& [pmon,k] : mapMon )
    std::cout << k << ": " << pmon->display( Options::MONOM ) << std::endl;
#endif

  // Map auxiliary variables decomposition
  for( auto const& mat : _MatRed ){
    if( mat.size() != 2 ) continue; // only auxiliary constraints defining new auxiliaries
    //assert( mat.size() == 2 );
    auto const& [pcst,pmon] = mat.cbegin()->first; // pointer to monomial
    auto const& pdec = mat.crbegin()->first; // pointer to left and right monomials in decomposition
    if( pcst != pone ) continue; // only auxiliary constraints defining new auxiliaries
    //assert( ijmon.first == pone );
    mapDec[pmon] = pdec;
  }
#ifdef CANON__SQUAD_DEBUG_MIP
  std::cout << "\nmapDec:" << std::endl;
  for( auto const& [pmon,pdec] : mapDec )
    std::cout << pmon->display( Options::MONOM ) << ": "
              << pdec.first->display( Options::MONOM ) << " * "
              << pdec.second->display( Options::MONOM ) << std::endl;
#endif

  // Reorder auxiliary variables - only if monomials not restricted to basis
  for( bool has_swapped = !options.MIPFIXEDBASIS; has_swapped; ){
    has_swapped = false;
    for( size_t k=nVar; k<vecMon.size()-1; ++k ){
      size_t m = k;

      for( size_t l=k+1; l<vecMon.size(); ++l ){
        auto const& [mmonL,mmonR] = mapDec[ vecMon[m] ]; // pointing to last element
        auto const& [lmonL,lmonR] = mapDec[ vecMon[l] ]; // pointing to last element
        assert( mmonL != pone && mmonR != pone );
        assert( lmonL != pone && lmonR != pone );
#ifdef CANON__SQUAD_DEBUG_MIP
        std::cout << "mmon: " << mmonL->display( Options::MONOM ) << " * "
                              << mmonR->display( Options::MONOM ) << std::endl;
        std::cout << "lmon: " << lmonL->display( Options::MONOM ) << " * "
                              << lmonR->display( Options::MONOM ) << std::endl;
#endif
        if( mapMon[lmonR] < mapMon[mmonR]
          || ( mapMon[lmonR] == mapMon[mmonR] && mapMon[lmonL] < mapMon[mmonL] ) )
          m = l;
      }
      if( m == k ) continue; // no need to swap
      has_swapped = true;

#ifdef CANON__SQUAD_DEBUG_MIP
      auto const& [kmonL,kmonR] = mapDec[ vecMon[k] ]; // pointing to last element
      auto const& [mmonL,mmonR] = mapDec[ vecMon[m] ]; // pointing to last element
      std::cout << "swapping rows: " << k << " [" << mapMon[kmonL] << ":" << mapMon[kmonR] << "]"
                          << " <=> " << m << " [" << mapMon[mmonL] << ":" << mapMon[mmonR] << "]"
                          << std::endl;
#endif
      std::swap( mapMon[vecMon[k]], mapMon[vecMon[m]] );
      std::swap( vecMon[k], vecMon[m] );
    }
  }

  // Activate auxiliary binaries and initialize auxiliary exponents
  k = 0;
  for( auto const& pmon : vecMon ){
    if( pmon->tord < minOrd ) continue;

    // Auxiliary binaries all set to one
    _MIP.set_start( _MIP_auxbin[k], 1. );
#ifdef CANON__SQUAD_CHECK_START
    _MIP.set_lower( _MIP_auxbin[k], 1. );
    _MIP.set_upper( _MIP_auxbin[k], 1. );
#endif

    // Default initialization of auxiliary exponents to 0
    for( auto const& grbvar : _MIP_auxexp[k] ){
      _MIP.set_start( grbvar, 0. );
#ifdef CANON__SQUAD_CHECK_START
      _MIP.set_lower( grbvar, 0. );
      _MIP.set_upper( grbvar, 0. );
#else
      if( options.MIPFIXEDBASIS ){
        _MIP.set_lower( grbvar, 0. );
        _MIP.set_upper( grbvar, 0. );
      }
#endif
    }
#ifdef CANON__SQUAD_DEBUG_MIP
    std::cout << "b[" << k << "] =";
#endif
    for( auto const& [var,ord] : pmon->expr ){
#ifdef CANON__SQUAD_DEBUG_MIP
      std::cout << " " << mapVar[var] << ":" << ord;
#endif
      _MIP.set_start( _MIP_auxexp[k][ mapVar[var] ], ord );
#ifdef CANON__SQUAD_CHECK_START
      _MIP.set_lower( _MIP_auxexp[k][ mapVar[var] ], ord );
      _MIP.set_upper( _MIP_auxexp[k][ mapVar[var] ], ord );
#else
      if( options.MIPFIXEDBASIS ){
        _MIP.set_lower( _MIP_auxexp[k][ mapVar[var] ], ord );
        _MIP.set_upper( _MIP_auxexp[k][ mapVar[var] ], ord );
      }
#endif
    }
#ifdef CANON__SQUAD_DEBUG_MIP
    std::cout << std::endl;
#endif
    ++k;
  }

  // Initialize monomial decomposition binaries
  for( auto const& mat : _MatFct ){
    for( auto const& [ijmon,coef] : mat ){
      if( ijmon.first->tord + ijmon.second->tord < minOrd ) continue;
      auto itmon = _MIP_SetMon.find( *ijmon.first + *ijmon.second );
      assert( itmon != _MIP_SetMon.cend() );

      unsigned j = 0;
      for( auto jtmon = _MIP_SetMon.cbegin(); jtmon != itmon; ++jtmon, ++j ) continue;

      for( auto const& grbvar : _MIP_mondec1[j] ){
        _MIP.set_start( grbvar, 0. );
#ifdef CANON__SQUAD_CHECK_START
        _MIP.set_lower( grbvar, 0. );
        _MIP.set_upper( grbvar, 0. );
#endif
      }
      for( auto const& grbvar : _MIP_mondec2[j] ){
        _MIP.set_start( grbvar, 0. );
#ifdef CANON__SQUAD_CHECK_START
        _MIP.set_lower( grbvar, 0. );
        _MIP.set_upper( grbvar, 0. );
#endif
      }
      if( !_MIP_monndx1.empty() ){
        _MIP.set_start( _MIP_monndx1[j], 0. );
#ifdef CANON__SQUAD_CHECK_START
        _MIP.set_lower( _MIP_monndx1[j], 0. );
        _MIP.set_upper( _MIP_monndx1[j], 0. );
#endif
      }
      if( !_MIP_monndx2.empty() ){
        _MIP.set_start( _MIP_monndx2[j], 0. );
#ifdef CANON__SQUAD_CHECK_START
        _MIP.set_lower( _MIP_monndx2[j], 0. );
        _MIP.set_upper( _MIP_monndx2[j], 0. );
#endif
      }
#ifdef CANON__SQUAD_DEBUG_MIP
      std::cout << "Auxiliary monomial " << itmon->display( Options::MONOM ) << ": "
                                         << ijmon.first->display( Options::MONOM ) << ", "
                                         << ijmon.second->display( Options::MONOM ) << std::endl;
      std::cout << "Auxiliary monomial #" << j << ": " << mapMon[ijmon.first]
                                               << ", " << mapMon[ijmon.second] << std::endl;
#endif
      if( ijmon.first != pone && ijmon.second != pone ){
        unsigned const& ndxL = (mapMon[ijmon.first] <= mapMon[ijmon.second]? mapMon[ijmon.first]: mapMon[ijmon.second]);
        unsigned const& ndxR = (mapMon[ijmon.first] <= mapMon[ijmon.second]? mapMon[ijmon.second]: mapMon[ijmon.first]);
#ifdef CANON__SQUAD_DEBUG_MIP
        std::cout << "[ndxL,ndxR] = " << ndxL << "," << ndxR << std::endl;
#endif
        _MIP.set_start( _MIP_mondec1[j][ ndxL ], 1. );
#ifdef CANON__SQUAD_CHECK_START
        _MIP.set_lower( _MIP_mondec1[j][ ndxL ], 1. );
        _MIP.set_upper( _MIP_mondec1[j][ ndxL ], 1. );
#endif
        _MIP.set_start( _MIP_mondec2[j][ ndxR ], 1. );
#ifdef CANON__SQUAD_CHECK_START
        _MIP.set_lower( _MIP_mondec2[j][ ndxR ], 1. );
        _MIP.set_upper( _MIP_mondec2[j][ ndxR ], 1. );
#endif
        if( !_MIP_monndx1.empty() && !_MIP_monndx2.empty() ){
          _MIP.set_start( _MIP_monndx1[j], ndxL );
#ifdef CANON__SQUAD_CHECK_START
          _MIP.set_lower( _MIP_monndx1[j], ndxL );
          _MIP.set_upper( _MIP_monndx1[j], ndxL );
#endif
          _MIP.set_start( _MIP_monndx2[j], ndxR );
#ifdef CANON__SQUAD_CHECK_START
          _MIP.set_lower( _MIP_monndx2[j], ndxR );
          _MIP.set_upper( _MIP_monndx2[j], ndxR );
#endif
        }
      }

      else if( ijmon.second != pone ){
        unsigned const& ndxR = mapMon[ijmon.second];
        _MIP.set_start( _MIP_mondec2[j][ ndxR ], 1. );
#ifdef CANON__SQUAD_CHECK_START
        _MIP.set_lower( _MIP_mondec2[j][ ndxR ], 1. );
        _MIP.set_upper( _MIP_mondec2[j][ ndxR ], 1. );
#endif
        if( !_MIP_monndx1.empty() ){
          _MIP.set_start( _MIP_monndx2[j], ndxR );
#ifdef CANON__SQUAD_CHECK_START
          _MIP.set_lower( _MIP_monndx2[j], ndxR );
          _MIP.set_upper( _MIP_monndx2[j], ndxR );
#endif
        }
      }
    }
  }

  // Initialize auxiliary decomposition binaries
  for( auto const& pmon : vecMon ){
    if( pmon->tord < minOrd ) continue;
    unsigned k = mapMon[pmon] - nVar;

    for( auto const& grbvar : _MIP_auxdec1[k] ){
      _MIP.set_start( grbvar, 0. );
#ifdef CANON__SQUAD_CHECK_START
      _MIP.set_lower( grbvar, 0. );
      _MIP.set_upper( grbvar, 0. );
#endif
    }
    for( auto const& grbvar : _MIP_auxdec2[k] ){
      _MIP.set_start( grbvar, 0. );
#ifdef CANON__SQUAD_CHECK_START
      _MIP.set_lower( grbvar, 0. );
      _MIP.set_upper( grbvar, 0. );
#endif
    }
    auto const& [pmonL,pmonR] = mapDec[ pmon ];
    assert( pmonL != pone && pmonR != pone );

    _MIP.set_start( _MIP_auxdec1[k][ mapMon[pmonL] ], 1. );
#ifdef CANON__SQUAD_CHECK_START
    _MIP.set_lower( _MIP_auxdec1[k][ mapMon[pmonL] ], 1. );
    _MIP.set_upper( _MIP_auxdec1[k][ mapMon[pmonL] ], 1. );
#endif
    _MIP.set_start( _MIP_auxdec2[k][ mapMon[pmonR] ], 1. );
#ifdef CANON__SQUAD_CHECK_START
    _MIP.set_lower( _MIP_auxdec2[k][ mapMon[pmonR] ], 1. );
    _MIP.set_upper( _MIP_auxdec2[k][ mapMon[pmonR] ], 1. );
#endif
    if( !_MIP_auxndx1.empty() ){
      _MIP.set_start( _MIP_auxndx1[k], mapMon[pmonL] );
#ifdef CANON__SQUAD_CHECK_START
      _MIP.set_lower( _MIP_auxndx1[k], mapMon[pmonL] );
      _MIP.set_upper( _MIP_auxndx1[k], mapMon[pmonL] );
#endif
    }
    if( !_MIP_auxndx2.empty() ){
      _MIP.set_start( _MIP_auxndx2[k], mapMon[pmonR] );
#ifdef CANON__SQUAD_CHECK_START
      _MIP.set_lower( _MIP_auxndx2[k], mapMon[pmonR] );
      _MIP.set_upper( _MIP_auxndx2[k], mapMon[pmonR] );
#endif
    }
  }
}

template <typename KEY, typename COMP>
inline void
SQuadOpt<KEY,COMP>::_MIP_decode
( unsigned const minOrd )
{
  set_SMon SetMonOpt;
  std::vector<map_SQuad> MatFctOpt, MatRedOpt;
  std::vector<t_SMon const*> vecMonOpt;
  unsigned const nVar   = _MIP_VarDeg.expr.size();
  unsigned const maxAux = _MIP_auxbin.size();
  vecMonOpt.resize( nVar+maxAux+1 ); // Unit monomial stored in last position

  // Add auxiliary monomials to SetMonOpt
  auto const& [itone,ins] = SetMonOpt.insert( t_SMon() );
  vecMonOpt[nVar+maxAux] = &*itone;
  //std::cout << "Unit monomial #" << nVar+maxAux << ": " << vecMonOpt[nVar+maxAux]->display( Options::MONOM ) << std::endl;
  for( unsigned k=0; k<maxAux; ++k ){
    if( _MIP.get_variable( _MIP_auxbin[k] ) < 0.9 ) continue;
  //for( unsigned k=0; k<optAux; ++k ){
    t_SMon mon;
    unsigned i = 0;
    for( auto const& [var,expmax] : _MIP_VarDeg.expr ){
      unsigned exp = std::round( _MIP.get_variable( _MIP_auxexp[k][i++] ) );
      if( !exp ) continue;
      mon += t_SMon( var, exp );
    }
    if( options.MIPSLV.DISPLEVEL > 1 )
      std::cout << "Auxiliary monomial #" << k << ": " << mon.display( Options::MONOM ) << std::endl;
    auto const& [itmon,ins] = SetMonOpt.insert( mon );
    //assert( ins ); // Suboptimal solutions may include the same monomial multiple times!
    vecMonOpt[nVar+k] = &*itmon;
  }

  // Duplicate entries in MatFctOpt and SetMonOpt for lower degree monomials
  for( auto const& mat : _MatFct ){
    MatFctOpt.push_back( map_SQuad() );
    auto& matopt = MatFctOpt.back();
    for( auto const& [ijmon,coef] : mat ){
      if( ijmon.first->tord + ijmon.second->tord >= minOrd ) continue;
      auto const& [itmon1,ins1] = SetMonOpt.insert( *ijmon.first );
      auto const& [itmon2,ins2] = SetMonOpt.insert( *ijmon.second );
      _insert( matopt, &*itmon1, &*itmon2, coef );
    }
  }

  // Complete vector entries in vecMonOpt
  unsigned i = 0;
  for( auto const& [var,maxExp] : _MIP_VarDeg.expr ){
    auto const& [itmon,ins] = SetMonOpt.insert( t_SMon( var ) );
    assert( itmon != SetMonOpt.end() );
    vecMonOpt[i++] = &*itmon;
  }

  // Add entries in MatFctOpt for higher degree monomials
  auto itmatopt = MatFctOpt.begin();
  for( auto const& mat : _MatFct ){
    auto& matopt = *itmatopt;
    for( auto const& [ijmon,coef] : mat ){
      if( ijmon.first->tord + ijmon.second->tord < minOrd ) continue;
      auto itmon = _MIP_SetMon.find( *ijmon.first + *ijmon.second );
      assert( itmon != _MIP_SetMon.cend() );
      unsigned j = 0;
      for( auto jtmon = _MIP_SetMon.cbegin(); jtmon != itmon; ++jtmon, ++j )
        continue;
      unsigned i1 = 0, i2 = 0;
      for( auto i1mon = _MIP_mondec1[j].cbegin(); i1 < nVar+maxAux; ++i1mon, ++i1 )
        if( _MIP.get_variable( *i1mon ) > 0.9 ) break;
      for( auto i2mon = _MIP_mondec2[j].cbegin(); i2 < nVar+maxAux; ++i2mon, ++i2 )
        if( _MIP.get_variable( *i2mon ) > 0.9 ) break;
      //std::cout << "j,i1,i2 = " << j << "," << i1 << "," << i2
      //          << " (max: " << nVar+maxAux << ")"
      //          << std::endl;
      //std::cout << vecMonOpt[i1]->display(options.BASIS) << std::endl;
      //std::cout << vecMonOpt[i2]->display(options.BASIS) << std::endl;
      _insert( matopt, vecMonOpt[i1], vecMonOpt[i2], coef );
    }
    ++itmatopt;
  }

  // Add entries in MatRedOpt for auxiliary monomials
  for( unsigned k=0; k<maxAux; ++k ){
    if( _MIP.get_variable( _MIP_auxbin[k] ) < 0.9 ) continue;
  //for( unsigned k=0; k<optAux; ++k ){
    MatRedOpt.push_back( map_SQuad() );
    auto& matopt = MatRedOpt.back();
    _insert( matopt, vecMonOpt[nVar+maxAux], vecMonOpt[nVar+k], 1. );
    unsigned i1 = 0, i2 = 0;
    for( auto i1mon = _MIP_auxdec1[k].cbegin(); i1mon != _MIP_auxdec1[k].cend(); ++i1mon, ++i1 )
      if( _MIP.get_variable( *i1mon ) > 0.9 ) break;
    for( auto i2mon = _MIP_auxdec2[k].cbegin(); i2mon != _MIP_auxdec2[k].cend(); ++i2mon, ++i2 )
      if( _MIP.get_variable( *i2mon ) > 0.9 ) break;
    _insert( matopt, vecMonOpt[i1], vecMonOpt[i2], -1. );
  }

  _SetMon.swap( SetMonOpt );
  _MatFct.swap( MatFctOpt );
  _MatRed.swap( MatRedOpt );
}

template <typename KEY, typename COMP>
inline void
SQuadOpt<KEY,COMP>::_MIP_solve
()
{
  if( options.MIPSLV.DISPLEVEL > 1 )
    _MIP_display( false );
#if defined(__GLIBC__)
  fedisableexcept( FE_ALL_EXCEPT );
#endif
#ifdef CANON__SQUAD_CHECK_START
  // Feasibility of the start point, whose values are fixed by _MIP_initialize
  _MIP.options = options.MIPSLV;
  _MIP.solve();
  std::cout << "  start point " << ( _MIP.has_solution()? "feasible": "infeasible" ) << std::endl;
  _MIP_display( false );
#else
  _MIP.options = options.MIPSLV;
  _MIP.solve();
  if( options.MIPSLV.DISPLEVEL > 1 && _MIP.has_solution() ){
    std::cout << "  #auxiliary variables: " << _MIP.get_objective() << std::endl;
    _MIP_display( true );
  }
#endif
}

template <typename KEY, typename COMP>
inline void
SQuadOpt<KEY,COMP>::_MIP_display
( bool const opt, std::ostream& os )
const
{
  // Value at the solution (opt) or start value (otherwise; "-" for none)
  auto val = [&]( MIPVar const& x ){
    if( opt ) os << std::round( _MIP.get_variable( x ) );
    else if( _MIP.has_start( x ) ) os << std::round( _MIP.get_start( x ) );
    else os << "-";
  };
  auto rows = [&]( std::string const& title, std::vector<std::vector<MIPVar>> const& vecs,
                   std::vector<MIPVar> const& ndx ){
    os << title;
    auto itvec = ndx.cbegin();
    bool first = true;
    for( auto const& vec : vecs ){
      if( !first ) os << "     ";
      if( itvec != ndx.cend() ){ val( *itvec ); os << ": "; ++itvec; }
      for( auto const& x : vec ){ val( x ); os << " "; }
      os << std::endl;
      first = false;
    }
  };
  auto const flags = os.flags();
  auto const prec  = os.precision();
  os << std::fixed << std::setprecision(0);

  os << "z  = ";
  for( auto const& x : _MIP_auxbin ){ val( x ); os << " "; }
  os << std::endl;
  rows( "wL = ", _MIP_mondec1, _MIP_monndx1 );
  rows( "wR = ", _MIP_mondec2, _MIP_monndx2 );
  rows( "vL = ", _MIP_auxdec1, _MIP_auxndx1 );
  rows( "vR = ", _MIP_auxdec2, _MIP_auxndx2 );
  rows( "b  = ", _MIP_auxexp, std::vector<MIPVar>() );
  os.flags( flags );
  os.precision( prec );
}

template <typename KEY, typename COMP>
inline void
SQuadOpt<KEY,COMP>::_MIP_reset
()
{
  _MIP_auxbin.clear();
  _MIP_auxexp.clear();
  _MIP_auxexpsum.clear();
  _MIP_auxdec1.clear();
  _MIP_auxdec2.clear();
  _MIP_auxndx1.clear();
  _MIP_auxndx2.clear();
  _MIP_mondec1.clear();
  _MIP_mondec2.clear();
  _MIP_monndx1.clear();
  _MIP_monndx2.clear();
  _MIP.options = options.MIPSLV;
  _MIP.reset();
}

} // namespace mc

#endif
