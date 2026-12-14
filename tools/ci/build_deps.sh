#!/bin/bash
# Copyright (C) Benoit Chachuat, Imperial College London.
# All Rights Reserved.
# This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
#
# Native dependencies of the CANON wheels (run by cibuildwheel's before-all step; usable locally too), after CRONOS's.
#   tools/ci/build_deps.sh linux|macos|windows|none PREFIX
# Installs OpenBLAS, Armadillo, Eigen and Boost (Boost.Interval headers, Boost.Program_options) from the platform's
# packages (skipped with "none"), then builds from source into PREFIX the libraries the wheels bundle or compile in:
#   SuiteSparse BTF (block decompositions of ffblock.hpp; LGPL-2.1-or-later, linked dynamically),
#   HiGHS (MIT), MUMPS through ThirdParty-Mumps (CeCILL-C) and Ipopt (EPL-2.0) -- on Windows, where the build has no
#   Fortran compiler for MSVC, Ipopt, MUMPS and OpenBLAS as built by conda-forge --, and the AMPL MP library (static).
#   SLSQP is built by CANON's CMake from extern/slsqp; on Windows, where that build has no Fortran compiler, it is
#   built here into a library of its own, slsqp.dll, with a MinGW gfortran.  Versions are those CANON is validated
#   with.  Nothing GPL, nothing commercial.
set -euo pipefail
OS=${1:?linux|macos|windows|none} PREFIX=${2:?install prefix}
SUITESPARSE_VERSION=7.6.1  HIGHS_VERSION=1.16.0  IPOPT_VERSION=3.14.20  MUMPS_TP_VERSION=3.0.9  BOOST_VERSION=1.86.0
AMPLMP_COMMIT=06bb7d54685ab2210f6b6e6bf15f99b11404daba          # ampl/mp, 2026-11-19 (no release tag carries it)
ARMADILLO_WIN_VERSION=14.2.2                                   # Windows: as in pymcpp's and cronos-mcpp's wheels
# Windows: Ipopt, MUMPS and OpenBLAS from conda-forge's channel win-64 (file=SHA-256, unpacked by unpack_conda.py):
# Ipopt (EPL-2.0, built with Microsoft Visual C++, whose C++ objects ClangCL links); MUMPS, sequential, the build with
# LLVM Flang, whose run-time library is linked into it (CeCILL-C; the other build of conda-forge, ifx_*, needs Intel
# MKL); the BLAS and LAPACK that both call, libblas.dll and liblapack.dll, which pass every call on to openblas.dll;
# OpenBLAS (BSD-3-Clause, with LAPACK) and its import library, which the module links too.  To be reviewed together,
# with THIRD_PARTY_NOTICES.txt and the table of check_notices.py, when IPOPT_VERSION changes: the Ipopt package names
# the MUMPS release it needs, and all of them the same libblas.
CONDA_WIN_URL=https://conda.anaconda.org/conda-forge/win-64
CONDA_WIN_PACKAGES="
  ipopt-3.14.20-he5a0f77_0.conda=b467d28a0ec960c3fb27b7803c9d6f5c7b50cd85f9ef02a424d2e1c8561061aa
  mumps-seq-5.8.2-flang_h3fd9f6e_3.conda=1d800093f8a0415f3c9677d24ede8ba6ba0c9c037cfbf4d783592d4c1ae09883
  libblas-3.11.0-12_h0adab6e_openblas.conda=e019adbf481a7b84de39b535a9dd4beafcb2afad772a5f34d7bf6b360d90e9ee
  liblapack-3.11.0-12_hd232482_openblas.conda=2cd61d177472f91a50087c07a44609086fc3aa5f18b7b4c49f3bb487117fa2b9
  libopenblas-0.3.34-pthreads_h952cde7_2.conda=138056f68cf8f92cb1830fe1ed950d70856cc840f5f4b2569f9e849cb109bf7e
  openblas-0.3.34-pthreads_h1c64c9f_2.conda=a7d6da30d8687b0bb7c0f9cade0a6abe816ef4ea912fbaae25fe7a8c75af2ab6"
HERE=$( cd "$( dirname "$0" )" && pwd )
JOBS=$( nproc 2>/dev/null || sysctl -n hw.ncpu )
LAPACK_LFLAGS="-lopenblas"
case "$OS" in
  linux)
    dnf install -y epel-release
    dnf config-manager --set-enabled powertools
    dnf install -y armadillo-devel openblas-devel eigen3-devel
    curl -sL "https://archives.boost.io/release/${BOOST_VERSION}/source/boost_${BOOST_VERSION//./_}.tar.gz" | tar xz -C /tmp
    ( cd "/tmp/boost_${BOOST_VERSION//./_}" && ./bootstrap.sh --prefix=/usr/local > /dev/null \
      && ./b2 install --with-system --with-program_options -j"$JOBS" > /dev/null ) ;;
  macos)
    brew install boost armadillo eigen openblas gcc            # gcc: gfortran, for MUMPS and SLSQP
    OB=$( brew --prefix openblas ); LAPACK_LFLAGS="-L$OB/lib -lopenblas"
    export PKG_CONFIG_PATH="$OB/lib/pkgconfig:${PKG_CONFIG_PATH:-}" ;;
  windows)
    # As pymcpp's and cronos-mcpp's Windows wheels: vcpkg (x64-windows) and Armadillo's headers; ClangCL builds the
    # module.  vcpkg for Boost (Interval and Random headers -- the Sobol' sequences of NLPSLV's multistart --,
    # Program_options) and Eigen: vcpkg installs Boost library by library, so each one used must be named.
    VCPKG=${VCPKG_INSTALLATION_ROOT:-C:/vcpkg}; VCPKG=${VCPKG//\\//}
    "$VCPKG/vcpkg" install --triplet x64-windows boost-interval boost-random boost-program-options eigen3
    WTAR=/c/Windows/System32/tar.exe                                   # bsdtar: reads .zip and .tar.xz
    curl -sSfL -o "$PREFIX.arma.tar.xz" "https://sourceforge.net/projects/arma/files/armadillo-${ARMADILLO_WIN_VERSION}.tar.xz/download"
    mkdir -p C:/armadillo && "$WTAR" -xf "$PREFIX.arma.tar.xz" -C C:/armadillo --strip-components=1
    # Ipopt, MUMPS and OpenBLAS: the packages of conda-forge named above, into PREFIX (bin, lib, include).  The module
    # and SuiteSparse link PREFIX/lib/openblas.lib, so that the wheel holds one OpenBLAS, the one Ipopt and MUMPS use.
    # The other libraries of these packages are not needed (MUMPS in other precisions, sIpopt, the AMPL interface)
    PY=$( command -v python3 || command -v python )
    mkdir -p "$PREFIX" "$PREFIX.conda"
    CONDA_ARGS=()
    for pkg in $CONDA_WIN_PACKAGES; do
      echo "== build_deps.sh: fetching ${pkg%%=*}"
      curl -sSfL -o "$PREFIX.conda/${pkg%%=*}" "$CONDA_WIN_URL/${pkg%%=*}"
      CONDA_ARGS+=( "$PREFIX.conda/$pkg" )
    done
    "$PY" "$HERE/unpack_conda.py" "$PREFIX" "${CONDA_ARGS[@]}"
    rm -f "$PREFIX"/bin/{c,s,z}mumps.dll "$PREFIX"/bin/sipopt-3.dll "$PREFIX"/bin/ipoptamplinterface-3.dll \
          "$PREFIX"/bin/ipopt.exe "$PREFIX"/bin/ipopt_sens.exe
    for f in bin/ipopt-3.dll bin/dmumps.dll bin/libblas.dll bin/liblapack.dll bin/openblas.dll lib/ipopt.lib \
             lib/openblas.lib include/coin-or/IpIpoptApplication.hpp; do
      [ -f "$PREFIX/$f" ] || { echo "build_deps.sh: $PREFIX/$f is missing after unpacking the conda-forge packages" >&2; exit 1; }
    done ;;
  none)  ;;
  *) echo "os must be linux, macos, windows or none" >&2; exit 2 ;;
esac
mkdir -p "$PREFIX"
W=$( mktemp -d ); cd "$W"
fetch(){ echo "== build_deps.sh: fetching ${1##*/}"; curl -sfL "$1" | tar xz; }
# Each step's output goes to a log, printed in full on failure (so CI shows the cause, not only "exit 1").
step(){ local name=$1; shift; echo "== build_deps.sh: $name"
  if ! "$@" > "$W/$name.log" 2>&1; then echo "build_deps.sh: $name FAILED -- its log:"; tail -n 80 "$W/$name.log"; exit 1; fi; }
# --config Release on every build and install (multi-configuration generators); CMake 4 refuses projects declaring
# compatibility with CMake < 3.5 unless told otherwise.
POLICY=-DCMAKE_POLICY_VERSION_MINIMUM=3.5

# SuiteSparse: BTF and SuiteSparse_config only (BSD-3-Clause and LGPL-2.1-or-later), no BLAS needed by either
SS_WIN=""
[ "$OS" = windows ] && SS_WIN="-DBLAS_LIBRARIES=$PREFIX/lib/openblas.lib -DLAPACK_LIBRARIES=$PREFIX/lib/openblas.lib -DSUITESPARSE_USE_OPENMP=OFF"
fetch "https://github.com/DrTimothyAldenDavis/SuiteSparse/archive/refs/tags/v${SUITESPARSE_VERSION}.tar.gz"
step suitesparse-configure cmake -S "SuiteSparse-${SUITESPARSE_VERSION}" -B ss $POLICY -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
      -DSUITESPARSE_ENABLE_PROJECTS="suitesparse_config;btf" -DSUITESPARSE_USE_FORTRAN=OFF -DSUITESPARSE_USE_CUDA=OFF \
      -DSUITESPARSE_DEMOS=OFF -DBUILD_TESTING=OFF -DBUILD_STATIC_LIBS=OFF $SS_WIN
step suitesparse-build cmake --build ss --config Release -j"$JOBS"
step suitesparse-install cmake --install ss --config Release

# HiGHS: shared library and its CMake package (highs::highs)
fetch "https://github.com/ERGO-Code/HiGHS/archive/refs/tags/v${HIGHS_VERSION}.tar.gz"
step highs-configure cmake -S "HiGHS-${HIGHS_VERSION}" -B highs $POLICY -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
      -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF -DFAST_BUILD=ON -DZLIB=OFF
step highs-build cmake --build highs --config Release -j"$JOBS"
step highs-install cmake --install highs --config Release

# MUMPS (sequential, through ThirdParty-Mumps: get.Mumps downloads the MUMPS release it is made for) and Ipopt, with
# LAPACK from OpenBLAS; no HSL (Ipopt loads it at run time if the user has it), no ASL, no Java, no sIpopt
if [ "$OS" != windows ]; then
  fetch "https://github.com/coin-or-tools/ThirdParty-Mumps/archive/refs/tags/releases/${MUMPS_TP_VERSION}.tar.gz"
  ( cd "ThirdParty-Mumps-releases-${MUMPS_TP_VERSION}" && step mumps-get ./get.Mumps \
    && step mumps-configure ./configure --prefix="$PREFIX" --with-lapack-lflags="$LAPACK_LFLAGS" --disable-static \
    && step mumps-build make -j"$JOBS" && step mumps-install make install )
  fetch "https://github.com/coin-or/Ipopt/archive/refs/tags/releases/${IPOPT_VERSION}.tar.gz"
  mkdir ipopt-build
  ( cd ipopt-build && step ipopt-configure "../Ipopt-releases-${IPOPT_VERSION}/configure" --prefix="$PREFIX" \
      --with-lapack-lflags="$LAPACK_LFLAGS" --without-hsl --without-asl --without-spral --disable-java --disable-sipopt \
      --disable-static PKG_CONFIG_PATH="$PREFIX/lib/pkgconfig:${PKG_CONFIG_PATH:-}" \
    && step ipopt-build make -j"$JOBS" && step ipopt-install make install )
fi

# AMPL MP: the library libmp (static, position independent), nothing else.  On Windows, MP compiles with the static
# C runtime (/MT, set in support/cmake/*_flag_overrides.cmake as the defaults of the Release flags), which the module,
# built with the DLL runtime (/MD) as Python's extensions are, cannot link with: the Release flags are given here, which
# take precedence over those defaults.  The flags are written with a dash (-MD, which the compiler takes as /MD): Git
# Bash, which runs this script on Windows, rewrites an argument value that starts with a slash as a Windows path, and
# /MD became "C:/Program Files/Git/MD".  (Bash 3.2 of macOS: an empty array is expanded with the +"..." idiom.)
MP_FLAGS=()
if [ "$OS" = windows ]; then
  MP_FLAGS=( "-DCMAKE_C_FLAGS_RELEASE=-MD -O2 -Ob2 -DNDEBUG" "-DCMAKE_CXX_FLAGS_RELEASE=-MD -O2 -Ob2 -DNDEBUG" )
fi
curl -sfL "https://github.com/ampl/mp/archive/${AMPLMP_COMMIT}.tar.gz" | tar xz
step mp-configure cmake -S "mp-${AMPLMP_COMMIT}" -B mp $POLICY -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
      -DBUILD= -DBUILD_DOC=OFF -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
      ${MP_FLAGS[@]+"${MP_FLAGS[@]}"}
step mp-build cmake --build mp --config Release --target mp -j"$JOBS"
step mp-install cmake --install mp --config Release
# The installed headers include ../../thirdparty/gharveymn/small_vector (header-only, MIT), which the install leaves out
mkdir -p "$PREFIX/thirdparty" && cp -R "mp-${AMPLMP_COMMIT}/thirdparty/gharveymn" "$PREFIX/thirdparty/"
# SLSQP on Windows: the module is built by ClangCL under Visual Studio, which compiles no Fortran, so the five files of
# extern/slsqp are compiled here by a MinGW gfortran into slsqp.dll, which CANON's CMake then takes from SLSQP_HOME as
# any SLSQP library that holds the C binding.  The library exports the five functions of that binding and nothing else
# -- plain C, so that the compiler that built it does not matter to the module --, and has the run-time libraries of
# gfortran linked in (-static), so that it loads nothing but system libraries: the same construction as the OpenBLAS
# binaries for Windows.  -frecursive as everywhere: SLSQP states are driven from separate threads.  The import
# library that the GNU linker writes (--out-implib) is one that lld-link, the linker of ClangCL, reads.  The library is
# run once before it is installed (tools/ci/check_slsqp_dll.c).  gfortran: the one on the PATH (the MinGW of the
# GitHub runner image), else that of an MSYS2 installation, installed with its pacman if need be.
if [ "$OS" = windows ]; then
  find_gfortran(){
    local c
    for c in "$( command -v gfortran 2>/dev/null || true )" /c/mingw64/bin/gfortran.exe \
             /c/msys64/ucrt64/bin/gfortran.exe /c/msys64/mingw64/bin/gfortran.exe; do
      if [ -n "$c" ] && [ -x "$c" ]; then echo "$c"; return 0; fi
    done
    return 0
  }
  FC=$( find_gfortran )
  if [ -z "$FC" ] && [ -x /c/msys64/usr/bin/bash.exe ]; then
    echo "== build_deps.sh: no gfortran found, installing that of MSYS2 (C:/msys64)"
    # through cmd.exe: MSYS2's programs do not run as children of Git Bash, which has another MSYS runtime
    cmd //c 'C:\msys64\usr\bin\bash.exe -lc "pacman --noconfirm -S --needed mingw-w64-ucrt-x86_64-gcc-fortran"'
    FC=$( find_gfortran )
  fi
  [ -n "$FC" ] || { echo "build_deps.sh: no gfortran to build SLSQP with (looked on the PATH, in C:/mingw64 and C:/msys64)" >&2; exit 1; }
  MINGW_BIN=$( dirname "$FC" )
  SLSQP_SRC="$HERE/../../extern/slsqp/src"
  slsqp_dll(){
    local f d
    export PATH="$MINGW_BIN:$PATH"                         # the compiler's own libraries
    echo "gfortran: $FC"; "$FC" --version | head -n 1
    for f in slsqp_kinds.F90 slsqp_support.F90 bvls_module.f90 slsqp_core.f90 slsqp_c.F90; do
      "$FC" -O2 -frecursive -c "$SLSQP_SRC/$f" || return 1
    done
    printf '%s\n' "LIBRARY slsqp.dll" "EXPORTS" "  slsqp_c_create" "  slsqp_c_reset" "  slsqp_c_destroy" \
           "  slsqp_c_iterate" "  slsqp_c_multipliers" > slsqp.def
    "$FC" -shared -static -o slsqp.dll slsqp_kinds.o slsqp_support.o bvls_module.o slsqp_core.o slsqp_c.o slsqp.def \
          -Wl,--out-implib,slsqp.lib || return 1
    # nothing of MinGW to load at run time: its libraries (libgfortran-5.dll, libquadmath-0.dll, ...) are named lib*
    for d in $( "$MINGW_BIN/objdump" -p slsqp.dll | sed -n 's/.*DLL Name: //p' | tr -d '\r' ); do
      echo "slsqp.dll loads $d"
      case "$d" in lib*|LIB*) echo "slsqp.dll is not self-contained: it loads $d"; return 1 ;; esac
    done
    "$MINGW_BIN/gcc" -O2 -o check_slsqp_dll.exe "$HERE/check_slsqp_dll.c" slsqp.lib || return 1
    ./check_slsqp_dll.exe || return 1
    mkdir -p "$PREFIX/bin" "$PREFIX/lib" && cp slsqp.dll "$PREFIX/bin/" && cp slsqp.lib "$PREFIX/lib/"
  }
  mkdir slsqp
  ( cd slsqp && step slsqp-dll slsqp_dll )
  cat "$W/slsqp-dll.log"
fi
# Linux: the libraries installed in PREFIX are found by the dynamic loader -- Ipopt's libcoinmumps through libipopt,
# which the run path of the module does not reach (a run path applies to the module's own dependencies only) -- when
# the module is imported to generate its stub during the build, and by auditwheel when it repairs the wheel
if [ "$OS" = linux ]; then
  printf '%s\n' "$PREFIX/lib" "$PREFIX/lib64" > /etc/ld.so.conf.d/canon-build-deps.conf && ldconfig
fi
MUMPS_FROM="MUMPS of ThirdParty-Mumps ${MUMPS_TP_VERSION}"
[ "$OS" = windows ] && MUMPS_FROM="with MUMPS and OpenBLAS, from conda-forge"
SLSQP_BUILT=""
[ "$OS" = windows ] && SLSQP_BUILT=", SLSQP of extern/slsqp (slsqp.dll)"
echo "build_deps.sh ($OS): SuiteSparse ${SUITESPARSE_VERSION} (BTF), HiGHS ${HIGHS_VERSION}, Ipopt ${IPOPT_VERSION}" \
     "(${MUMPS_FROM}), AMPL MP ${AMPLMP_COMMIT:0:7}${SLSQP_BUILT} -> ${PREFIX}"
