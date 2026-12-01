# Example of canon.MINLCP: the region where a neural-network surrogate of MATLAB's peaks function
# is within 60% of its maximum -- three disconnected parts, around the three peaks.
#  1. An ANN with 2 inputs, 3 hidden layers of 40 tanh neurons and a linear output is trained on
#     samples of peaks: its weights are the variables of a least-squares problem with a small
#     weight penalty, built with an ANNFit operation in a DAG and solved by NLPSLV with the L-BFGS
#     optimizer of Torch.
#  2. The trained network is imported into an FFANN operation in another DAG, and its maximum fmax
#     over [-3,3]^2 is found by MINLGO (spatial branch-and-bound).
#  3. MINLCP encloses { (x,y) in [-3,3]^2 : f(x,y) >= fmax - 0.6 |fmax| }.
#  4. The inner, outer and undetermined boxes are drawn with Matplotlib (ann_peaks.png).
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pymcpp as mc
import canon

def peaks( x, y ):
  return ( 3*(1-x)**2*np.exp(-x**2-(y+1)**2) - 10*(x/5-x**3-y**5)*np.exp(-x**2-y**2)
           - np.exp(-(x+1)**2-y**2)/3 )

# Training data: peaks on a 12x12 grid of [-3,3]^2; inputs scaled to [-1,1], outputs to zero mean
# and unit variance
g = np.linspace( -3, 3, 12 )
X0, X1 = [ a.ravel() for a in np.meshgrid( g, g ) ]
F = peaks( X0, X1 )
fmean, fstd = F.mean(), F.std()

# Network with the weights as variables: mean squared error over the data, plus a small penalty on
# the weights against overfitting
REG = mc.ANNFit( 2, [ (40, mc.ANNFit.TANH), (40, mc.ANNFit.TANH), (40, mc.ANNFit.TANH), (1, mc.ANNFit.LINEAR) ] )
REG.options.ADJOINT = True   # gradient of the loss in the weights by backpropagation
DAG = mc.FFGraph()
W = DAG.add_vars( REG.nwei, "W" )
OpREG = mc.FFANNFit()
Loss = mc.FFVar( 0. )
for x0, x1, f in zip( X0, X1, F ):
  Y = OpREG( [ mc.FFVar( x0/3 ), mc.FFVar( x1/3 ) ], W, REG )[0]
  Loss += mc.sqr( Y - (f-fmean)/fstd ) / len( F )
for w in W:
  Loss += 1e-4 * mc.sqr( w )

# Random initial weights, uniform in +/-1/sqrt(inputs of the neuron) as in Torch
rng = np.random.default_rng( 0 )
W0, nprv = [], 2
for nneu, activ in REG.layers:
  W0 += list( rng.uniform( -1/np.sqrt(nprv), 1/np.sqrt(nprv), nneu*(nprv+1) ) )
  nprv = nneu

# Training with the L-BFGS optimizer of Torch
NLP = canon.NLPSLV()
NLP.set_dag( DAG )
NLP.add_decision( W )
NLP.set_objective( NLP.MIN, Loss )
NLP.options.SOLVER       = canon.NLPSLV.TORCH
NLP.options.TORCH.SOLVER = NLP.options.TORCH.LBFGS
NLP.options.GRADMETH     = NLP.options.BAD #BSYM
NLP.options.MAXITER      = 500
NLP.options.OPTIMTOL     = 1e-7
NLP.setup()
NLP.solve( W0 )
print( "Training: loss", NLP.solution.f[0] )

# Trained network as an FFANN operation, with the scalings as DAG expressions
NN = mc.ANN()
NN.set_data( REG.data( NLP.solution.x ) )
DAG2 = mc.FFGraph()
X = DAG2.add_vars( 2, "X" )
Fhat = fmean + fstd * mc.FFANN()( [ X[0]/3, X[1]/3 ], NN )[0]

# Maximum of the network by spatial branch-and-bound
GO = canon.MINLGO()
GO.set_dag( DAG2 )
GO.add_decision( X, -3., 3. )
GO.set_objective( GO.MAX, Fhat )
GO.options.reset( GO.options.FSBB )
GO.options.CVATOL = 1e-6
GO.options.CVRTOL = 1e-5
GO.setup()
GO.presolve()
GO.optimize()
fmax = GO.incumbent_value
fthr = fmax - 0.6*abs( fmax )
print( "Network maximum: %.4f at (%.3f,%.3f), upper bound %.4f; threshold %.4f"
       % ( fmax, *GO.incumbent.x, GO.best_bound, fthr ) )

# Network on a 121x121 grid, for the contour of the set
G = np.linspace( -3, 3, 121 )
FG = np.asarray( DAG2.veval( [Fhat], X, [ [a, b] for a in G for b in G ] ) )[:,0]

# Set enclosure by branch-and-prune
CP = canon.MINLCP()
CP.set_dag( DAG2 )
CP.add_decision( X, -3., 3. )
CP.add_constraint( CP.GE, Fhat - fthr )
CP.options.CVTOL      = 2e-3
CP.options.OUTERBOXES = True
CP.options.SBPTHREADS = 8;
CP.setup()
CP.presolve()
CP.solve()
print( CP.stats )
print( "%d clusters of undetermined boxes, one around each part of the set" % len( CP.clusters() ) )

# Inner, outer and undetermined boxes, with the contour of the network at the threshold: whole
# domain, and around the set
H = CP.hull
fig, axs = plt.subplots( 1, 2, figsize=(12,6) )
for ax, lim in zip( axs, ( (-3, 3, -3, 3), (H[0].l-0.1, H[0].u+0.1, H[1].l-0.1, H[1].u+0.1) ) ):
  for boxes, color, label in ( ( CP.outer_boxes, "#d9d9d9", "outer" ),
                               ( CP.inner_boxes, "#2ca02c", "inner" ),
                               ( CP.open_boxes + CP.unresolved_boxes, "#ff7f0e", "undetermined" ) ):
    for k, B in enumerate( boxes ):
      ax.add_patch( Rectangle( (B[0].l, B[1].l), B[0].u-B[0].l, B[1].u-B[1].l, facecolor=color,
                               edgecolor="w", linewidth=0.2, label=label if k == 0 else None ) )
  ax.contour( G, G, FG.reshape( 121, 121 ).T, levels=[fthr], colors="k", linewidths=0.8 )
  ax.set_xlim( lim[0], lim[1] ); ax.set_ylim( lim[2], lim[3] ); ax.set_aspect( "equal" )
  ax.set_xlabel( "x" ); ax.set_ylabel( "y" )
axs[0].legend( loc="lower left" )
axs[0].set_title( "f(x,y) >= %.3f (network maximum %.3f)" % ( fthr, fmax ) )
axs[1].set_title( "%d inner, %d outer, %d undetermined boxes" % ( len( CP.inner_boxes ), len( CP.outer_boxes ),
                  len( CP.open_boxes + CP.unresolved_boxes ) ) )
fig.savefig( "ann_peaks.png", dpi=150 )
plt.show()
