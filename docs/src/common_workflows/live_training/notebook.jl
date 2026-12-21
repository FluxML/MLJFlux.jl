# # Live Training with MLJFlux

# This demonstration is available as a Jupyter notebook or julia script
# [here](https://github.com/FluxML/MLJFlux.jl/tree/dev/docs/src/common_workflows/live_training).

using Pkg     #!md
PKG_ENV = joinpath(@__DIR__, "..", "..", "..") #!md
Pkg.activate(PKG_ENV);     #!md
Pkg.instantiate();     #!md

# **This script tested using Julia 1.10**

# ### Basic Imports

using MLJBase, StatisticalMeasures, MLJIteration
using Flux
import Optimisers
using StableRNGs        # for reproducibility across Julia versions

stable_rng() = StableRNGs.StableRNG(123)

#-

using Plots

# ### Loading and Splitting the Data

iris = load_iris() # a named-tuple of vectors
y, X = unpack(iris, ==(:target), rng=stable_rng())
X = fmap(column-> Float32.(column), X) # Flux prefers Float32 data

# ### Instantiating the model

# Now let's construct our model. This follows a similar setup to the one followed in the
# [Quick Start](../../index.md#Quick-Start).

clf = NeuralNetworkClassifier(
    builder=MLJFlux.MLP(; hidden=(5,4), σ=Flux.relu),
    optimiser=Optimisers.Adam(0.01),
    batch_size=8,
    epochs=50,
    rng=stable_rng(),
)


# Now let's wrap this in an iterated model. We will use a callback that makes a plot for
# validation losses each iteration.

# initialize the out-of-sample losses:
validation_losses =  []

gr(reuse=true)                  # re-use the same window for plots
function plot_loss(loss)
    push!(validation_losses, loss)
    display(plot(validation_losses, label="validation loss", xlim=(1, 100)))
    sleep(.01)  # to catch up with the plots while they are being generated
end

controls = [
    Step(1),               # One iteration between each control cycle
    NumberLimit(100),      # Don't train for more than 100 iterations
    WithLossDo(plot_loss), # callback
]
iterated_model = IteratedModel(;
    model=clf,
    resampling=Holdout(),
    measures=log_loss,
    iteration_parameter=:(epochs),
    controls,
    retrain=true,
)


# ### Live Training

# Fitting the model will now generate live plots as training proceeds.

mach = machine(iterated_model, X, y)
fit!(mach)
validation_losses

# Comparison with internal control trace:

traces = report(mach).traces

#-

traces[3]

#-

traces[3].loss ≈ validation_losses

# Note that the wrapped model sets aside some data on which to make out-of-sample
# estimates of the loss, which is how `validation_losses` are calculated. But if we use
# `mach` to make predictions on new input features, these are based on retraining the model
# on *all* provided data.

Xnew = (
    sepal_length = Float32[5.8, 5.8, 5.8],
    sepal_width = Float32[4.0, 2.6, 2.7],
    petal_length = Float32[1.2, 4.0, 4.1],
    petal_width = Float32[0.2, 1.2, 1.0],
)

predict_mode(mach, Xnew)
