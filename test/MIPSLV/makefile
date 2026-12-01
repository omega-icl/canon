# THIRD-PARTY LIBRARIES <<-- CHANGE AS APPROPRIATE -->>

PATH_CANON = $(shell cd ../.. ; pwd)
include $(PATH_CANON)/src/makeoptions.mk

#####

all : check_MIPSLV check_SAFEBND test_MIPSLV test_MIPSLV_gurobi_nltrees

check_MIPSLV : check_MIPSLV.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

check_SAFEBND : check_SAFEBND.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

test_MIPSLV : test_MIPSLV.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

test_MIPSLV_gurobi_nltrees : test_MIPSLV_gurobi_nltrees.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

%.o : %.cpp
	$(CPP) -c $(FLAG_CPP) $(FLAG_CANON) $(INC_CANON) $< -o $@

#####

clean:
	rm -f check_MIPSLV check_SAFEBND test_MIPSLV test_MIPSLV_gurobi_nltrees
	rm -f *.o *.lp *.lst *.out *.dat *.eps *.dot *.svg *.ilp *.log *~

