# Diagnostic for the DC-cut checks on EX6_1_4: make -f dc_diag.mk dc_diag
include makefile

dc_diag : dc_diag.o gmomcc.o gevmcc.o optcc.o palmcc.o
	$(CPP) $(PROF) $^ $(LIB_CANON) -o $@
