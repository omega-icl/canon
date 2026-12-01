// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#ifndef CANON__EXTCALL_HPP
#define CANON__EXTCALL_HPP

#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>
#if !defined(_WIN32)
  #include <sys/wait.h>
#endif

namespace mc
{

//! @brief Calls to external executables (GAMS, AMPL) through the command interpreter of
//!        std::system: /bin/sh on POSIX systems, cmd.exe on MS-Windows. Only this file depends on
//!        the platform
namespace extcall
{

//! @brief Value of a build flag naming an executable or its directory, e.g.
//!        -DCANON__WITH_GAMS=\"/opt/gams\": a string; empty for a flag without a value
//!        (-DCANON__WITH_GAMS, which is 1) or with an empty one (-DCANON__WITH_GAMS=)
inline std::string flag_value( char const* s ) { return s? s: ""; }
inline std::string flag_value( int )           { return ""; }
inline std::string flag_value()                { return ""; }

//! @brief Executable from the value of a build flag or environment variable: the value itself,
//!        the executable name in the directory that it names, or name alone (looked up in the PATH
//!        by the command interpreter) for an empty value
inline std::string executable
( std::string const& value, std::string const& name )
{
  if( value.empty() ) return name;
  std::error_code ec;
  if( std::filesystem::is_directory( value, ec ) )
    return ( std::filesystem::path( value ) / name ).string();
  return value;
}

//! @brief Whether an executable given with a directory does not exist (one without a directory
//!        is looked up in the PATH when it is run). On MS-Windows, exe stands for exe.exe too
inline bool missing
( std::string const& exe )
{
  std::filesystem::path const p( exe );
  if( !p.has_parent_path() ) return false;
  std::error_code ec;
  if( std::filesystem::exists( p, ec ) ) return false;
#if defined(_WIN32)
  if( std::filesystem::exists( p.string() + ".exe", ec ) ) return false;
#endif
  return true;
}

//! @brief One argument, quoted for the command interpreter: single quotes for /bin/sh; double
//!        quotes for cmd.exe and the C runtime of the program called (a double quote cannot appear
//!        in a Windows path; trailing backslashes are doubled, so that the closing quote is not
//!        escaped). On MS-Windows, a '%' in an argument may still be expanded by cmd.exe
inline std::string quote
( std::string const& s )
{
#if defined(_WIN32)
  std::string r = "\"" + s;
  for( auto it = s.rbegin(); it != s.rend() && *it == '\\'; ++it ) r += '\\';
  return r + "\"";
#else
  std::string r = "'";
  for( char c : s ){
    if( c == '\'' ) r += "'\\''";
    else            r += c;
  }
  return r + "'";
#endif
}

//! @brief Exit code of a command not found by the command interpreter
#if defined(_WIN32)
inline constexpr int NOTFOUND = 9009;
#else
inline constexpr int NOTFOUND = 127;
#endif

//! @brief Run a command line made of quoted arguments, and return the exit code of the command:
//!        NOTFOUND if the command interpreter cannot find it, 128+n if it is killed by signal n
//!        (POSIX), -1 if no command interpreter can be started
inline int run
( std::string const& cmd )
{
#if defined(_WIN32)
  // cmd.exe /c removes the first and the last quote of a command line that starts with a quote:
  // the line is put in one more pair of them
  return std::system( ( "\"" + cmd + "\"" ).c_str() );
#else
  int const rc = std::system( cmd.c_str() );
  if( rc == -1 ) return -1;
  if( WIFEXITED( rc ) )   return WEXITSTATUS( rc );
  if( WIFSIGNALED( rc ) ) return 128 + WTERMSIG( rc );
  return rc;
#endif
}

} // end namespace extcall
} // end namespace mc

#endif
