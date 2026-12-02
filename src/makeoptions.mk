# THIRD-PARTY LIBRARIES <<-- CHANGE AS APPROPRIATE -->>

PATH_CANON_MK := $(dir $(lastword $(MAKEFILE_LIST)))

PATH_CRONOS = /home/bchachua/Programs/github/cronos
include $(abspath $(PATH_CRONOS)/src/makeoptions.mk)

PATH_CANON = $(abspath $(PATH_CANON_MK)../)

PATH_CLI =
LIB_CLI  = -lboost_program_options
INC_CLI  =
FLAG_CLI =

PATH_SOBOL  =
LIB_SOBOL   = -lboost_random
INC_SOBOL   =
FLAG_SOBOL  = -DCANON__USE_SOBOL

PATH_IPOPT   = $(IPOPT_HOME)
LIB_NLP      = -L$(PATH_IPOPT)/lib -lipopt -lm -ldl -lcoinhsl -lcoinmumps -lcoinasl -lmetis -llapack -lblas -lgfortran -lm -lquadmath -fopenmp
INC_NLP      = -I$(PATH_IPOPT)/include
FLAG_NLP   = -DCANON__USE_IPOPT

PATH_SNOPT = $(SNOPT_HOME)
LIB_NLP    += -L$(PATH_SNOPT)/lib -lsnopt7_cpp
INC_NLP    += -I$(PATH_SNOPT)/include
FLAG_NLP   += -DCANON__USE_SNOPT

PATH_SLSQP = $(SLSQP_HOME)
LIB_NLP    += -L$(PATH_SLSQP)/lib -lslsqp -lgfortran
INC_NLP    +=
FLAG_NLP   += -DCANON__USE_SLSQP

PATH_CPLEX   = $(CPLEX_HOME)
LIB_MIP      = -L$(PATH_CPLEX)/cplex/lib/x86-64_linux/static_pic -lilocplex \
               -L$(PATH_CPLEX)/concert/lib/x86-64_linux/static_pic -lconcert -lcplex \
               -lm -lpthread
INC_MIP      = -I$(PATH_CPLEX)/cplex/include -I$(PATH_CPLEX)/concert/include
FLAG_MIP     = -DCANON__USE_CPLEX -m64 -fPIC -fexceptions -DIL_STD -Wno-ignored-attributes

# Gurobi: nothing to compile or link against, its library is loaded at run time (grbapi.hpp) -- from
# CANON_GUROBI_LIBRARY, GUROBI_HOME, gurobipy or the library search path
LIB_MIP     += -ldl -pthread
FLAG_MIP    += -DCANON__USE_GUROBI

PATH_HIGHS = $(HIGHS_HOME)
LIB_MIP    += -L$(PATH_HIGHS)/lib -lhighs -Wl,-rpath,$(PATH_HIGHS)/lib
INC_MIP    += -I$(PATH_HIGHS)/include/highs
FLAG_MIP   += -DCANON__USE_HIGHS

PATH_GAMS = $(GAMS_HOME)
LIB_GAMS  =
INC_GAMS  = -I$(PATH_GAMS)/apifiles/C/api
FLAG_GAMS = -DCANON__WITH_GAMS=\"$(PATH_GAMS)\"

PATH_MP   = $(AMPLMP_HOME)
LIB_MP    = -L$(PATH_MP)/lib -lmp $(if $(filter Linux,$(shell uname -s)),-lrt)
INC_MP    = -isystem $(PATH_MP)/include
FLAG_MP   = -DCANON__WITH_MP
PATH_AMPL = $(AMPL_HOME)
FLAG_AMPL = '-DCANON__WITH_AMPL="$(PATH_AMPL)/ampl"'

# COMPILATION <<-- CHANGE AS APPROPRIATE -->>

PROF = #-pg
OPTIM = -O2
DEBUG = #-g #-fsanitize=address,undefined #-fno-omit-frame-pointer
WARN  = -Wall -Wno-misleading-indentation -Wno-unknown-pragmas -Wno-parentheses -Wno-unused-result  -Wno-return-type
CPP17 = -std=c++20
CC    = gcc
CPP   = g++
#CC    = gcc-13
#CPP   = g++-13
# CPP   = icpc

# <<-- NO CHANGE BEYOND THIS POINT -->>

FLAG_CPP  = $(DEBUG) $(OPTIM) $(CPP17) $(WARN) $(PROF)
LINK      = $(CPP)
FLAG_LINK = $(PROF)

FLAG_CANON = $(FLAG_CRONOS) $(FLAG_CLI) $(FLAG_SOBOL) $(FLAG_NLP) $(FLAG_MIP) $(FLAG_GAMS) $(FLAG_MP) $(FLAG_AMPL) 
LIB_CANON  = $(LIB_CLI) $(LIB_SOBOL) $(LIB_NLP) $(LIB_MIP) $(LIB_GAMS) $(LIB_MP) $(LIB_CRONOS) 
INC_CANON  = -I$(PATH_CANON)/src $(INC_CRONOS) $(INC_CLI) $(INC_SOBOL) $(INC_NLP) $(INC_MIP) $(INC_GAMS) $(INC_MP) 

