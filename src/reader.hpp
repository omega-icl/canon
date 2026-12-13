// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#ifndef CANON__READER_HPP
#define CANON__READER_HPP

#include "gamsio.hpp"
#include "amplio.hpp"   // AMPL interface through AMPL MP (https://github.com/ampl/mp)

namespace mc
{

//! @brief C++ class for importing an optimization model from file into CANON
////////////////////////////////////////////////////////////////////////
//! mc::ModelReader is a C++ class for importing an optimization model
//! from file into CANON. Current capability includes reading a GAMS
//! model (.gms extension) or an AMPL model (.mod and .nl extensions).
//! - Reading a .gms file requires the GAMS executable at run time
//!   (CANON__WITH_GAMS; environment variable GAMS_EXE, or the system
//!   path). GAMS compiles the model, which is read by one of two routes,
//!   <tt>mc::GAMSIO::options.ROUTE</tt>: through an AMPL .nl file that
//!   GAMS writes (mc::GAMSIO::NL, the default with the AMPL MP library),
//!   or through the GAMS libraries (mc::GAMSIO::API), see mc::GAMSIO
//! - Reading a .nl file requires the AMPL MP library
//!   (https://github.com/ampl/mp) and CANON__WITH_MP, but not the GAMS or
//!   AMPL executable
//! - Reading a .mod file requires the AMPL executable too, given with
//!   CANON__WITH_AMPL (which implies CANON__WITH_MP), e.g.
//!   -DCANON__WITH_AMPL=\"/opt/ampl/ampl\", or found in the PATH with
//!   -DCANON__WITH_AMPL alone; the environment variable AMPL_EXE overrides it.
//!   AMPL writes the .nl file without its presolve, so that the model
//!   read is the one of the file (variable bounds and constraints as
//!   declared); <tt>mc::AMPLIO::options.PRESOLVE = true</tt>, set before
//!   the call to read, turns the presolve of AMPL back on
//! .
//! The class can be used on its own: after a successful call to read,
//! the model is held by the base class mc::BASE_NLP -- the DAG
//! (<a>dag()</a>), the variables with their bounds and types
//! (<a>var()</a>, <a>varlb()</a>, <a>varub()</a>, <a>vartyp()</a>), the
//! objective (<a>obj()</a>) and the constraints (<a>ctr()</a>), each
//! constraint an expression of the DAG that is equal to, at most or at
//! least zero -- and <a>varini()</a> gives the initial point of the file.
//! The DAG belongs to the reader: it is deleted with the reader, and
//! replaced by the next call to read.
////////////////////////////////////////////////////////////////////////
class ModelReader:
  protected virtual GAMSIO,
  protected virtual AMPLIO,
  public virtual BASE_NLP
{

public:

  // The model read, through the base class mc::BASE_NLP. Declared here because mc::GAMSIO and
  // mc::AMPLIO both declare these members too, which leaves them ambiguous otherwise
  using BASE_NLP::dag;
  using BASE_NLP::var;
  using BASE_NLP::vartyp;
  using BASE_NLP::varlb;
  using BASE_NLP::varub;
  using BASE_NLP::obj;
  using BASE_NLP::ctr;

  //! @brief Constructor
   ModelReader
    ()
    {}

  //! @brief Destructor
  virtual ~ModelReader
    ()
    {}

  //! @brief Read optimization model from file
  bool read
    ( std::string const& modelfile, bool const init=true, int const verb=0 );

  //! @brief Initial point of the variables read with the model; empty if the file gives none, or
  //!        if the model was read with <a>init</a> false
  std::vector<double> const& varini
    ()
    const
    { return _varini; }

  //! @brief ModelReader exceptions
  class Exceptions
  {
  public:
    //! @brief Enumeration type for MINLPSLV exception handling
    enum TYPE{
      GAMS,		//!< Compiled without GAMS
      AMPL,	        //!< Compiled without the AMPL executable (CANON__WITH_AMPL): no .mod file
      MP	        //!< Compiled without AMPL MP (CANON__WITH_MP): no .nl file
    };
    //! @brief Constructor for error <a>ierr</a>
    Exceptions( TYPE ierr ) : _ierr( ierr ){}
    //! @brief Inline function returning the error flag
    int ierr(){ return _ierr; }
    //! @brief Inline function returning the error description
    std::string what(){
      switch( _ierr ){
      case GAMS:
        return "ModelReader::Exceptions  Code was compiled without GAMS";
      case AMPL:
        return "ModelReader::Exceptions  Code was compiled without the AMPL executable (CANON__WITH_AMPL): cannot read a .mod file";
      case MP:
        return "ModelReader::Exceptions  Code was compiled without AMPL MP (CANON__WITH_MP or CANON__WITH_AMPL): cannot read a .nl file";
      default:
        return "ModelReader::Exceptions  Internal error";
      }
    }
  private:
    TYPE _ierr;
  };

protected:

  //! @brief Initial guess from file
  std::vector<double> _varini;

};

inline bool
ModelReader::read
( std::string const& modelfile, bool const init, int const verb )
{
  auto&& [stub, ext] = this->extract_filename( modelfile );

  bool flag = false;
  _varini.clear();
  
  if( ext == ".mod" ){
#if defined (CANON__WITH_AMPL)
    flag = this->AMPLIO::read( modelfile, init, verb );
    _varini = AMPLIO::_varini;
#else
    throw Exceptions( Exceptions::AMPL );
#endif
  }

  else if( ext == ".nl" ){
#if defined (CANON__WITH_MP)
    flag = this->AMPLIO::read( modelfile, init, verb );
    _varini = AMPLIO::_varini;
#else
    throw Exceptions( Exceptions::MP );
#endif
  }

  else if( ext == ".gms" ){
#if defined (CANON__WITH_GAMS)
    flag = this->GAMSIO::read( modelfile, init, verb );
    _varini = GAMSIO::_varini;
#else
    throw Exceptions( Exceptions::GAMS );
#endif
  }

  return flag;  
}

} // end namescape mc

#endif
