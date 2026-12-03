# THIRD-PARTY LIBRARIES <<-- CHANGE AS APPROPRIATE -->>

PATH_CANON = $(shell cd ../.. ; pwd)
include $(PATH_CANON)/src/makeoptions.mk

LDFLAGS = -ldl -Wl,-rpath,\$$ORIGIN -Wl,-rpath,$(PATH_GAMS)

#####

all : check_NLPSLV check_FFNLPSLV check_TORCH_OPTIM \
      test_NLPSLV_TORCH test_NLPSLV_SLSQP test_NLPSLV_SNOPT test_NLPSLV_IPOPT test_NLPSLV_IPOPT_hessian \
      doxydoc test0 test1 test2 test3 test4 test5 test6

check_NLPSLV : check_NLPSLV.o gmomcc.o gevmcc.o optcc.o palmcc.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

check_FFNLPSLV : check_FFNLPSLV.o gmomcc.o gevmcc.o optcc.o palmcc.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

check_TORCH_OPTIM : check_TORCH_OPTIM.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

test_NLPSLV_TORCH : test_NLPSLV_TORCH.o gmomcc.o gevmcc.o optcc.o palmcc.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

test_NLPSLV_SLSQP : test_NLPSLV_SLSQP.o gmomcc.o gevmcc.o optcc.o palmcc.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

test_NLPSLV_SNOPT : test_NLPSLV_SNOPT.o gmomcc.o gevmcc.o optcc.o palmcc.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

test_NLPSLV_IPOPT : test_NLPSLV_IPOPT.o gmomcc.o gevmcc.o optcc.o palmcc.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

test_NLPSLV_IPOPT_hessian : test_NLPSLV_IPOPT_hessian.o gmomcc.o gevmcc.o optcc.o palmcc.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

doxydoc : doxydoc.o gmomcc.o gevmcc.o optcc.o palmcc.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

test% : test%.o gmomcc.o gevmcc.o optcc.o palmcc.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@

%.o : %.cpp
	$(CPP) -c $(FLAG_CPP) $(FLAG_CANON) $(INC_CANON) $< -o $@

%.o : %.c
	$(CPP) -c $(FLAG_CPP) $(FLAG_CANON) $(INC_CANON) $< -o $@

%.c : $(PATH_GAMS)/apifiles/C/api/%.c
	cp $< $@

#####

clean:
	rm -f check_NLPSLV check_FFNLPSLV check_TORCH_OPTIM \
              test_NLPSLV_TORCH test_NLPSLV_SLSQP test_NLPSLV_SNOPT test_NLPSLV_IPOPT test_NLPSLV_IPOPT_hessian \
              doxydoc test0 test1 test2 test3 test4 test5 test6
	rm -f *.o *.out *.dat *.eps *.dot *.svg *.col *.row dict.txt *~

