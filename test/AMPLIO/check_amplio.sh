#!/bin/bash
# Compare the model that mc::AMPLIO (amplio.hpp, AMPL MP) reads from .nl files with ASL's own view
# and evaluation of the same files: variables (bounds, types, initial point, names), rows (bounds,
# names, split into the EQ/GE constraints of BASE_NLP), objective sense, values at 3 points and first
# derivatives at the first point.
#
# usage: check_amplio.sh file1.nl [file2.nl ...]
# environment (defaults in brackets):
#   CANON_SRC  CANON source directory, with amplio.hpp and base_nlp.hpp       [../../src]
#   MCPP_SRC   MC++ headers (src/mc of MC++ 5.2.0 or later)                      [$MCPP_HOME/src/mc]
#   MP_HOME    AMPL MP source tree, built (include/mp, build/lib/libmp.a)        [$AMPLMP_HOME]
#   ASL_INC    directory of asl.h (and of arith.h, generated when ASL is built)  [$ASL_HOME/include]
#   ASL_LIB    ASL library                                                       [$ASL_HOME/lib/amplsolver.a]
# Models with logical constraints, complementarity, imported functions or numberof are refused by
# AMPLIO; ASL refuses the first and third too.
here=$(cd $(dirname $0); pwd)
CANON_SRC=${CANON_SRC:-$here/../../src}; MCPP_SRC=${MCPP_SRC:-$MCPP_HOME/src/mc}; MP_HOME=${MP_HOME:-$AMPLMP_HOME}
ASL_INC=${ASL_INC:-$ASL_HOME/include}; ASL_LIB=${ASL_LIB:-$ASL_HOME/lib/amplsolver.a}
cd $here
[ -x asl_dump ] || g++ -std=c++17 -O1 -I$ASL_INC asl_dump.cpp -o asl_dump $ASL_LIB -ldl || exit 1
[ -x mp_dump ]  || g++ -std=c++20 -O1 -DCANON__WITH_MP -DMC__USE_THREAD -DMC__USE_BOOST -I$CANON_SRC -I$MCPP_SRC \
                       -isystem $MP_HOME/include mp_dump.cpp -o mp_dump -L$MP_HOME/build/lib -lmp -pthread || exit 1
mkdir -p out; status=0
for f in "$@"; do
  b=$(basename "$f" .nl)
  ./asl_dump "$f" > "out/$b.asl" 2>&1; ./mp_dump "$f" > "out/$b.mp" 2>&1
  printf "%-28s " "$b"; python3 compare.py "out/$b.asl" "out/$b.mp" || status=1
done
exit $status
