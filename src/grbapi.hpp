// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#ifndef CANON__GRBAPI_HPP
#define CANON__GRBAPI_HPP

// The C API of Gurobi, loaded at run time.
//
// mc::MIPSLV_GUROBI calls the Gurobi library through the table of functions below, filled when the library is first
// needed: nothing of Gurobi is needed to compile CANON, and a build of CANON uses whichever Gurobi (12 or later) it
// finds when it runs -- a full installation, or the library inside the Python package gurobipy. The declarations are
// those of gurobi_c.h for the functions used (checked against Gurobi 12, 13 and 14); constants are in namespace
// mc::grb rather than macros, so that this header can be included next to gurobi_c.h.
//
// The library is looked for, in this order:
//   1. CANON_GUROBI_LIBRARY: the library file itself, or a directory holding it;
//   2. GUROBI_HOME: the Gurobi installation (lib/ on Linux and macOS, bin/ on Windows);
//   3. the directories given with mc::grb::add_search_path, e.g. that of gurobipy (the Python module canon does
//      so when it is imported);
//   4. the library search path of the system, under the names of the releases 12.0 to 20.9 (newest first).
// In a directory, the library of the newest release is taken: libgurobiXY0.so, libgurobiXY0.dylib or gurobiXY0.dll.

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  // no min and max macros: they break std::min, std::numeric_limits<T>::max and the headers of HiGHS included after
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#else
  #include <dlfcn.h>
#endif

// The opaque types of gurobi_c.h (declared the same way there)
struct _GRBenv;
struct _GRBmodel;

namespace mc
{

//! @brief Error of the Gurobi library, or of its loading: message and error code (0 if none)
class GRBException
: public std::runtime_error
{
  int _code;
public:
  GRBException
    ( std::string const& msg, int const code=0 )
    : std::runtime_error( msg ), _code( code )
    {}
  //! @brief Message
  std::string getMessage
    ()
    const
    { return what(); }
  //! @brief Error code of the Gurobi library, or -1 if the library could not be loaded
  int getErrorCode
    ()
    const
    { return _code; }
};

namespace grb
{

typedef ::_GRBenv   env_t;
typedef ::_GRBmodel model_t;

//! @brief Oldest major release of Gurobi supported
inline constexpr int MIN_MAJOR = 12;

// Constants of gurobi_c.h
inline constexpr double INF       = 1e100;
inline constexpr double UNDEFINED = 1e101;
inline constexpr char LESS_EQUAL    = '<';
inline constexpr char GREATER_EQUAL = '>';
inline constexpr char EQUAL         = '=';
inline constexpr char CONTINUOUS = 'C';
inline constexpr char BINARY     = 'B';
inline constexpr char INTEGER    = 'I';
inline constexpr int SOS_TYPE1 = 1;
inline constexpr int SOS_TYPE2 = 2;
// Optimization status codes
inline constexpr int OPTIMAL     = 2;
inline constexpr int INFEASIBLE  = 3;
inline constexpr int INF_OR_UNBD = 4;
inline constexpr int UNBOUNDED   = 5;
inline constexpr int TIME_LIMIT  = 9;
inline constexpr int SUBOPTIMAL  = 13;
// Operation codes of the nonlinear expression trees (Gurobi 12; TANH from Gurobi 13)
inline constexpr int OPCODE_CONSTANT = 0;
inline constexpr int OPCODE_VARIABLE = 1;
inline constexpr int OPCODE_PLUS     = 2;
inline constexpr int OPCODE_MINUS    = 3;
inline constexpr int OPCODE_MULTIPLY = 4;
inline constexpr int OPCODE_DIVIDE   = 5;
inline constexpr int OPCODE_UMINUS   = 6;
inline constexpr int OPCODE_SQUARE   = 7;
inline constexpr int OPCODE_SQRT     = 8;
inline constexpr int OPCODE_SIN      = 9;
inline constexpr int OPCODE_COS      = 10;
inline constexpr int OPCODE_TAN      = 11;
inline constexpr int OPCODE_POW      = 12;
inline constexpr int OPCODE_EXP      = 13;
inline constexpr int OPCODE_LOG      = 14;
inline constexpr int OPCODE_LOGISTIC = 17;
inline constexpr int OPCODE_TANH     = 18;

//! @brief The functions of the Gurobi library used by CANON, and the library they come from
struct Library
{
  //! @brief Path of the library loaded
  std::string path;
  //! @brief Release of the library loaded
  int major = 0, minor = 0, technical = 0;

  // Environments
  int  (*emptyenvinternal)( env_t**, int, int, int ) = nullptr;   // optional: GRBemptyenv is a macro on it
  int  (*emptyenv)( env_t** ) = nullptr;
  int  (*startenv)( env_t* ) = nullptr;
  void (*freeenv)( env_t* ) = nullptr;
  const char* (*geterrormsg)( env_t* ) = nullptr;
  env_t* (*getenv)( model_t* ) = nullptr;
  int  (*setintparam)( env_t*, const char*, int ) = nullptr;
  int  (*setdblparam)( env_t*, const char*, double ) = nullptr;
  int  (*setstrparam)( env_t*, const char*, const char* ) = nullptr;
  int  (*setparam)( env_t*, const char*, const char* ) = nullptr;
  void (*version)( int*, int*, int* ) = nullptr;
  // Models
  int  (*newmodel)( env_t*, model_t**, const char*, int, double*, double*, double*, char*, char** ) = nullptr;
  int  (*freemodel)( model_t* ) = nullptr;
  int  (*updatemodel)( model_t* ) = nullptr;
  int  (*optimize)( model_t* ) = nullptr;
  void (*terminate)( model_t* ) = nullptr;
  int  (*write)( model_t*, const char* ) = nullptr;
  int  (*addvar)( model_t*, int, int*, double*, double, double, double, char, const char* ) = nullptr;
  int  (*addconstr)( model_t*, int, int*, double*, char, double, const char* ) = nullptr;
  int  (*addqconstr)( model_t*, int, int*, double*, int, int*, int*, double*, char, double, const char* ) = nullptr;
  int  (*addsos)( model_t*, int, int, int*, int*, int*, double* ) = nullptr;
  int  (*delconstrs)( model_t*, int, int* ) = nullptr;
  int  (*addgenconstrMax)( model_t*, const char*, int, int, int*, double ) = nullptr;
  int  (*addgenconstrMin)( model_t*, const char*, int, int, int*, double ) = nullptr;
  int  (*addgenconstrAbs)( model_t*, const char*, int, int ) = nullptr;
  int  (*addgenconstrNL)( model_t*, const char*, int, int, int*, double*, int* ) = nullptr;
  // Function constraints (piecewise-linear approximations): optional, deprecated since Gurobi 13
  int  (*addgenconstrPoly)( model_t*, const char*, int, int, int, double*, const char* ) = nullptr;
  int  (*addgenconstrPow)( model_t*, const char*, int, int, double, const char* ) = nullptr;
  int  (*addgenconstrExp)( model_t*, const char*, int, int, const char* ) = nullptr;
  int  (*addgenconstrLog)( model_t*, const char*, int, int, const char* ) = nullptr;
  int  (*addgenconstrSin)( model_t*, const char*, int, int, const char* ) = nullptr;
  int  (*addgenconstrCos)( model_t*, const char*, int, int, const char* ) = nullptr;
  int  (*addgenconstrTan)( model_t*, const char*, int, int, const char* ) = nullptr;
  int  (*addgenconstrLogistic)( model_t*, const char*, int, int, const char* ) = nullptr;
  // Nonlinear constraints f(x) sense rhs: optional, Gurobi 14 or later
  int  (*addnlconstr)( model_t*, int, int*, double*, int*, char, double, const char* ) = nullptr;
  // Attributes
  int  (*getintattr)( model_t*, const char*, int* ) = nullptr;
  int  (*setintattr)( model_t*, const char*, int ) = nullptr;
  int  (*getdblattr)( model_t*, const char*, double* ) = nullptr;
  int  (*setdblattr)( model_t*, const char*, double ) = nullptr;
  int  (*setintattrelement)( model_t*, const char*, int, int ) = nullptr;
  int  (*getdblattrelement)( model_t*, const char*, int, double* ) = nullptr;
  int  (*setdblattrelement)( model_t*, const char*, int, double ) = nullptr;
  int  (*getdblattrarray)( model_t*, const char*, int, int, double* ) = nullptr;
  int  (*setdblattrarray)( model_t*, const char*, int, int, double* ) = nullptr;
  int  (*getcharattrarray)( model_t*, const char*, int, int, char* ) = nullptr;
  int  (*getconstrs)( model_t*, int*, int*, int*, double*, int, int ) = nullptr;

  //! @brief Create an empty environment, as the macro GRBemptyenv of gurobi_c.h does
  int new_env
    ( env_t** env )
    const
    { return emptyenvinternal? emptyenvinternal( env, major, minor, technical ): emptyenv( env ); }

  //! @brief Release as a string
  std::string release
    ()
    const
    { return std::to_string( major ) + "." + std::to_string( minor ) + "." + std::to_string( technical ); }
};

namespace detail
{

struct State
{
  std::mutex mtx;
  std::vector<std::string> hints;
  bool tried = false, loaded = false;
  std::string msg;
  Library lib;
  void* handle = nullptr;
  bool envtried = false, envok = false;
  std::string envmsg;
};

inline State& state
()
{
  static State s;   // never destroyed before the users of the library
  return s;
}

inline void* open
( std::string const& path, std::string& err )
{
#if defined(_WIN32)
  HMODULE h = LoadLibraryA( path.c_str() );
  if( !h ) err = "cannot be loaded (error " + std::to_string( GetLastError() ) + ")";
  return (void*)h;
#else
  void* h = dlopen( path.c_str(), RTLD_NOW | RTLD_LOCAL );
  if( !h ){ char const* e = dlerror(); err = e? e: "cannot be loaded"; }
  return h;
#endif
}

inline void close
( void* h )
{
#if defined(_WIN32)
  FreeLibrary( (HMODULE)h );
#else
  dlclose( h );
#endif
}

inline void* symbol
( void* h, char const* name )
{
#if defined(_WIN32)
  return (void*)GetProcAddress( (HMODULE)h, name );
#else
  return dlsym( h, name );
#endif
}

//! @brief The library files of Gurobi in a directory, newest release first
inline std::vector<std::string> scan
( std::filesystem::path const& dir )
{
  std::vector<std::pair<int,std::string>> found;
  std::error_code ec;
  if( !std::filesystem::is_directory( dir, ec ) ) return {};
#if defined(_WIN32)
  static std::regex const pat( "^gurobi([0-9]+)\\.dll$", std::regex::icase );
#elif defined(__APPLE__)
  static std::regex const pat( "^libgurobi([0-9]+)\\.dylib$" );
#else
  static std::regex const pat( "^libgurobi([0-9]+)\\.so$" );
#endif
  for( auto const& e : std::filesystem::directory_iterator( dir, ec ) ){
    std::smatch m;
    std::string const name = e.path().filename().string();
    if( std::regex_match( name, m, pat ) ) found.push_back( { std::stoi( m[1] ), e.path().string() } );
  }
  std::sort( found.begin(), found.end(), []( auto const& a, auto const& b ){ return a.first > b.first; } );
  std::vector<std::string> paths;
  for( auto const& f : found ) paths.push_back( f.second );
  return paths;
}

//! @brief File name of the library of release major.minor on the library search path
inline std::string libname
( int const major, int const minor )
{
  std::string const v = std::to_string( 10*major + minor );
#if defined(_WIN32)
  return "gurobi" + v + ".dll";
#elif defined(__APPLE__)
  return "libgurobi" + v + ".dylib";
#else
  return "libgurobi" + v + ".so";
#endif
}

//! @brief The candidates, in the order they are tried, with where each comes from
inline std::vector<std::pair<std::string,std::string>> candidates
( State const& s )
{
  std::vector<std::pair<std::string,std::string>> c;
  auto add_dir = [&]( std::filesystem::path const& dir, std::string const& from ){
    for( auto const& p : scan( dir ) ) c.push_back( { p, from } );
  };
  if( char const* v = std::getenv( "CANON_GUROBI_LIBRARY" ); v && *v ){
    std::error_code ec;
    if( std::filesystem::is_directory( v, ec ) ){
      add_dir( v, "CANON_GUROBI_LIBRARY" );
      add_dir( std::filesystem::path( v ) / "lib", "CANON_GUROBI_LIBRARY" );
      add_dir( std::filesystem::path( v ) / "bin", "CANON_GUROBI_LIBRARY" );
    }
    else
      c.push_back( { v, "CANON_GUROBI_LIBRARY" } );
  }
  if( char const* v = std::getenv( "GUROBI_HOME" ); v && *v ){
#if defined(_WIN32)
    add_dir( std::filesystem::path( v ) / "bin", "GUROBI_HOME" );
#else
    add_dir( std::filesystem::path( v ) / "lib", "GUROBI_HOME" );
#endif
  }
  for( auto const& h : s.hints ){
    add_dir( h, h );
    add_dir( std::filesystem::path( h ) / ".libs", h );
  }
  for( int major = 20; major >= MIN_MAJOR; --major )
    for( int minor = 9; minor >= 0; --minor )
      c.push_back( { libname( major, minor ), "the library search path" } );
  return c;
}

//! @brief Resolve the functions of the library <a>h</a> into <a>L</a>; the name of the first missing one otherwise
inline std::string resolve
( void* h, Library& L )
{
#define CANON__GRB_REQ( field, name ) \
  if( !( L.field = reinterpret_cast<decltype(L.field)>( symbol( h, #name ) ) ) ) return #name;
#define CANON__GRB_OPT( field, name ) \
  L.field = reinterpret_cast<decltype(L.field)>( symbol( h, #name ) );
  CANON__GRB_REQ( version,           GRBversion )
  CANON__GRB_OPT( emptyenvinternal,  GRBemptyenvinternal )
  CANON__GRB_REQ( emptyenv,          GRBemptyenv )
  CANON__GRB_REQ( startenv,          GRBstartenv )
  CANON__GRB_REQ( freeenv,           GRBfreeenv )
  CANON__GRB_REQ( geterrormsg,       GRBgeterrormsg )
  CANON__GRB_REQ( getenv,            GRBgetenv )
  CANON__GRB_REQ( setintparam,       GRBsetintparam )
  CANON__GRB_REQ( setdblparam,       GRBsetdblparam )
  CANON__GRB_REQ( setstrparam,       GRBsetstrparam )
  CANON__GRB_REQ( setparam,          GRBsetparam )
  CANON__GRB_REQ( newmodel,          GRBnewmodel )
  CANON__GRB_REQ( freemodel,         GRBfreemodel )
  CANON__GRB_REQ( updatemodel,       GRBupdatemodel )
  CANON__GRB_REQ( optimize,          GRBoptimize )
  CANON__GRB_REQ( terminate,         GRBterminate )
  CANON__GRB_REQ( write,             GRBwrite )
  CANON__GRB_REQ( addvar,            GRBaddvar )
  CANON__GRB_REQ( addconstr,         GRBaddconstr )
  CANON__GRB_REQ( addqconstr,        GRBaddqconstr )
  CANON__GRB_REQ( addsos,            GRBaddsos )
  CANON__GRB_REQ( delconstrs,        GRBdelconstrs )
  CANON__GRB_REQ( addgenconstrMax,   GRBaddgenconstrMax )
  CANON__GRB_REQ( addgenconstrMin,   GRBaddgenconstrMin )
  CANON__GRB_REQ( addgenconstrAbs,   GRBaddgenconstrAbs )
  CANON__GRB_REQ( addgenconstrNL,    GRBaddgenconstrNL )
  CANON__GRB_OPT( addgenconstrPoly,  GRBaddgenconstrPoly )
  CANON__GRB_OPT( addgenconstrPow,   GRBaddgenconstrPow )
  CANON__GRB_OPT( addgenconstrExp,   GRBaddgenconstrExp )
  CANON__GRB_OPT( addgenconstrLog,   GRBaddgenconstrLog )
  CANON__GRB_OPT( addgenconstrSin,   GRBaddgenconstrSin )
  CANON__GRB_OPT( addgenconstrCos,   GRBaddgenconstrCos )
  CANON__GRB_OPT( addgenconstrTan,   GRBaddgenconstrTan )
  CANON__GRB_OPT( addgenconstrLogistic, GRBaddgenconstrLogistic )
  CANON__GRB_OPT( addnlconstr,       GRBaddnlconstr )
  CANON__GRB_REQ( getintattr,        GRBgetintattr )
  CANON__GRB_REQ( setintattr,        GRBsetintattr )
  CANON__GRB_REQ( getdblattr,        GRBgetdblattr )
  CANON__GRB_REQ( setdblattr,        GRBsetdblattr )
  CANON__GRB_REQ( setintattrelement, GRBsetintattrelement )
  CANON__GRB_REQ( getdblattrelement, GRBgetdblattrelement )
  CANON__GRB_REQ( setdblattrelement, GRBsetdblattrelement )
  CANON__GRB_REQ( getdblattrarray,   GRBgetdblattrarray )
  CANON__GRB_REQ( setdblattrarray,   GRBsetdblattrarray )
  CANON__GRB_REQ( getcharattrarray,  GRBgetcharattrarray )
  CANON__GRB_REQ( getconstrs,        GRBgetconstrs )
#undef CANON__GRB_REQ
#undef CANON__GRB_OPT
  return "";
}

//! @brief Load the first library that can be used, into <a>s</a>; false with the reasons in s.msg otherwise
inline bool load
( State& s )
{
  std::string tried;
  int nmissing = 0;   // candidates under a system name that were not found
  for( auto const& [path, from] : candidates( s ) ){
    std::string err;
    void* h = open( path, err );
    if( !h ){
      if( from == "the library search path" ){ ++nmissing; continue; }
      tried += "\n  " + path + " (" + from + "): " + err;
      continue;
    }
    Library L;
    std::string const missing = resolve( h, L );
    if( !missing.empty() ){
      tried += "\n  " + path + " (" + from + "): no function " + missing + " -- not a Gurobi library?";
      close( h );
      continue;
    }
    L.version( &L.major, &L.minor, &L.technical );
    if( L.major < MIN_MAJOR ){
      tried += "\n  " + path + " (" + from + "): Gurobi " + L.release() + ", CANON needs "
             + std::to_string( MIN_MAJOR ) + ".0 or later";
      close( h );
      continue;
    }
    L.path = path;
    s.lib = L;
    s.handle = h;   // never closed: the functions stay in use until the process ends
    return true;
  }
  s.msg = "no Gurobi library (" + std::to_string( MIN_MAJOR ) + ".0 or later) could be loaded";
  if( !tried.empty() ) s.msg += ":" + tried;
  s.msg += "\n  none of the names " + libname( 20, 9 ) + " ... " + libname( MIN_MAJOR, 0 )
         + " on the library search path"
         + "\nSet CANON_GUROBI_LIBRARY to the Gurobi library, or GUROBI_HOME to the Gurobi installation,"
           " or install gurobipy";
  (void)nmissing;
  return false;
}

} // namespace detail

//! @brief Add a directory to look for the Gurobi library in (and in its subdirectory .libs), after
//!        CANON_GUROBI_LIBRARY and GUROBI_HOME; no effect once the library is loaded
inline void add_search_path
( std::string const& dir )
{
  auto& s = detail::state();
  std::lock_guard<std::mutex> lock( s.mtx );
  if( !s.tried ) s.hints.push_back( dir );
}

//! @brief The Gurobi library, loaded on the first call; throws mc::GRBException (error code -1) if none can be
inline Library const& library
()
{
  auto& s = detail::state();
  std::lock_guard<std::mutex> lock( s.mtx );
  if( !s.tried ){ s.tried = true; s.loaded = detail::load( s ); }
  if( !s.loaded ) throw GRBException( s.msg, -1 );
  return s.lib;
}

//! @brief Whether a Gurobi library can be loaded, with the reason in <a>why</a> if not
inline bool loadable
( std::string* why=nullptr )
{
  try{ library(); return true; }
  catch( GRBException const& e ){ if( why ) *why = e.getMessage(); return false; }
}

//! @brief Whether Gurobi can be used: the library loads and an environment starts, i.e. a licence is found (tried
//!        once, the result is kept); the reason in <a>why</a> if not
inline bool usable
( std::string* why=nullptr )
{
  if( !loadable( why ) ) return false;
  auto& s = detail::state();
  std::lock_guard<std::mutex> lock( s.mtx );
  if( !s.envtried ){
    s.envtried = true;
    Library const& L = s.lib;
    env_t* env = nullptr;
    int err = L.new_env( &env );
    if( !err ) err = L.setintparam( env, "OutputFlag", 0 );
    if( !err ) err = L.startenv( env );
    s.envok = !err;
    if( err ){
      s.envmsg = "Gurobi " + L.release() + " (" + L.path + ") cannot start an environment: "
               + ( env? std::string( L.geterrormsg( env ) ): "error " + std::to_string( err ) );
    }
    if( env ) L.freeenv( env );
  }
  if( !s.envok && why ) *why = s.envmsg;
  return s.envok;
}

} // namespace grb

} // namespace mc

#endif
