VARIABLE objvar;

VARIABLES  V0, V1, V2, V3, V4;

EQUATIONS  E1, E2, E3, E4, E5;

E1 .. objvar =E= V2 + V4 * V0 * V3;
E2 .. V3 * V2 * V0 * V1 - 25 =L= 600;
E3 .. V3 * V2 * V0 * V1 - 25 =G= -0;
E4 .. POWER( V3, 2 ) + POWER( V2, 2 ) + POWER( V1, 2 ) + POWER( V0, 2 ) - 40 =E= 0;
E5 .. V4 - ( V2 + V0 + V1 ) =E= 0;

V0.LO = 1;
V0.UP = 5;
V1.LO = 1;
V1.UP = 5;
V2.LO = 1;
V2.UP = 5;
V3.LO = 1;
V3.UP = 5;
V4.LO = 3;
V4.UP = 15;

MODEL canon / ALL /;
canon.OPTFILE = 1;
SOLVE canon USING NLP MINIMIZING objvar;
