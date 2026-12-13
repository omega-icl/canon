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
#   HiGHS (MIT), MUMPS through ThirdParty-Mumps (CeCILL-C) and Ipopt (EPL-2.0) -- on Windows, the Ipopt release
#   binaries, which carry MUMPS --, and the AMPL MP library (static).  SLSQP is built by CANON's CMake from
#   extern/slsqp.  Versions are those CANON is validated with.  Nothing GPL, nothing commercial.
set -euo pipefail
OS=${1:?linux|macos|windows|none} PREFIX=${2:?install prefix}
SUITESPARSE_VERSION=7.6.1  HIGHS_VERSION=1.16.0  IPOPT_VERSION=3.14.20  MUMPS_TP_VERSION=3.0.9  BOOST_VERSION=1.86.0
AMPLMP_COMMIT=06bb7d54685ab2210f6b6e6bf15f99b11404daba          # ampl/mp, 2026-11-19 (no release tag carries it)
OPENBLAS_WIN_VERSION=0.3.28  ARMADILLO_WIN_VERSION=14.2.2      # Windows: as in pymcpp's and cronos-mcpp's wheels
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
    # As pymcpp's and cronos-mcpp's Windows wheels: vcpkg (x64-windows), prebuilt OpenBLAS, Armadillo's headers; ClangCL
    # builds the module.  vcpkg for Boost (Interval and Random headers -- the Sobol' sequences of NLPSLV's multistart
    # --, Program_options) and Eigen: vcpkg installs Boost library by library, so each one used must be named.
    VCPKG=${VCPKG_INSTALLATION_ROOT:-C:/vcpkg}; VCPKG=${VCPKG//\\//}
    "$VCPKG/vcpkg" install --triplet x64-windows boost-interval boost-random boost-program-options eigen3
    WTAR=/c/Windows/System32/tar.exe                                   # bsdtar: reads .zip and .tar.xz
    curl -sSfL -o "$PREFIX.openblas.zip" "https://github.com/OpenMathLib/OpenBLAS/releases/download/v${OPENBLAS_WIN_VERSION}/OpenBLAS-${OPENBLAS_WIN_VERSION}-x64.zip"
    mkdir -p C:/openblas && "$WTAR" -xf "$PREFIX.openblas.zip" -C C:/openblas
    lib=$( find /c/openblas -iname 'libopenblas*.lib' | head -1 ); dll=$( find /c/openblas -iname 'libopenblas*.dll' | head -1 )
    [ -f C:/openblas/libopenblas.lib ] || cp "$lib" C:/openblas/libopenblas.lib
    mkdir -p C:/openblas/bin; [ -f C:/openblas/bin/libopenblas.dll ] || cp "$dll" C:/openblas/bin/libopenblas.dll
    curl -sSfL -o "$PREFIX.arma.tar.xz" "https://sourceforge.net/projects/arma/files/armadillo-${ARMADILLO_WIN_VERSION}.tar.xz/download"
    mkdir -p C:/armadillo && "$WTAR" -xf "$PREFIX.arma.tar.xz" -C C:/armadillo --strip-components=1
    # Ipopt: the release binaries (MSVC, with MUMPS and its Fortran runtime), which ClangCL links.  They are built with
    # the Intel compilers and hold Intel MKL and METIS: THIRD_PARTY_NOTICES.txt names what those of IPOPT_VERSION hold
    # (the README.txt of the archive: MUMPS 5.9.1, METIS 5.2.1, Intel MKL 2024.1 with 3.14.20) -- to be reviewed, with
    # the --no-mangle list of wheels.yml, whenever IPOPT_VERSION changes
    curl -sSfL -o "$PREFIX.ipopt.zip" "https://github.com/coin-or/Ipopt/releases/download/releases%2F${IPOPT_VERSION}/Ipopt-${IPOPT_VERSION}-win64-msvs2022-md.zip"
    mkdir -p "$PREFIX" && "$WTAR" -xf "$PREFIX.ipopt.zip" -C "$PREFIX" --strip-components=1 ;;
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
[ "$OS" = windows ] && SS_WIN="-DBLAS_LIBRARIES=C:/openblas/libopenblas.lib -DLAPACK_LIBRARIES=C:/openblas/libopenblas.lib -DSUITESPARSE_USE_OPENMP=OFF"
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
# Linux: the libraries installed in PREFIX are found by the dynamic loader -- Ipopt's libcoinmumps through libipopt,
# which the run path of the module does not reach (a run path applies to the module's own dependencies only) -- when
# the module is imported to generate its stub during the build, and by auditwheel when it repairs the wheel
if [ "$OS" = linux ]; then
  printf '%s\n' "$PREFIX/lib" "$PREFIX/lib64" > /etc/ld.so.conf.d/canon-build-deps.conf && ldconfig
fi
echo "build_deps.sh ($OS): SuiteSparse ${SUITESPARSE_VERSION} (BTF), HiGHS ${HIGHS_VERSION}, Ipopt ${IPOPT_VERSION}" \
     "(MUMPS of ThirdParty-Mumps ${MUMPS_TP_VERSION}), AMPL MP ${AMPLMP_COMMIT:0:7} -> ${PREFIX}"
