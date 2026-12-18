```@meta
EditURL = "notebook.jl"
```

# Model Comparison with MLJFlux

This demonstration is available as a Jupyter notebook or julia script
[here](https://github.com/FluxML/MLJFlux.jl/tree/dev/docs/src/common_workflows/comparison).

In this workflow example, we see how we can compare different machine learning models
with a neural network from MLJFlux.

**This script tested using Julia 1.10**

### Basic Imports

````@example comparison
using MLJ               # Has MLJFlux models
using Flux              # For more flexibility
using DataFrames        # To visualize hyperparameter search results
import Optimisers       # native Flux.jl optimisers no longer supported
using Measurements       # to get ± functionality
import CategoricalArrays.unwrap
using StableRNGs        # for reproducibility across Julia versions

stable_rng() = StableRNG(123)
````

### Loading and Splitting the Data

````@example comparison
iris = load_iris() # a named-tuple of vectors
y, X = unpack(iris, ==(:target), rng=stable_rng())
````

### Instantiating the models Now let's construct our model. This follows a similar setup
to the one followed in the [Quick Start](../../index.md#Quick-Start).

````@example comparison
NeuralNetworkClassifier = @load NeuralNetworkClassifier pkg=MLJFlux

clf1 = NeuralNetworkClassifier(
    builder=MLJFlux.MLP(; hidden=(5,4), σ=Flux.relu),
    optimiser=Optimisers.Adam(0.01),
    batch_size=8,
    epochs=50,
    rng=stable_rng(),
    )
````

Let's as well load and construct three other classical machine learning models:

````@example comparison
BayesianLDA = @load BayesianLDA pkg=MultivariateStats
clf2 = BayesianLDA()
RandomForestClassifier = @load RandomForestClassifier pkg=DecisionTree
clf3 = RandomForestClassifier()
XGBoostClassifier = @load XGBoostClassifier pkg=XGBoost
clf4 = XGBoostClassifier();
nothing #hide
````

### Wrapping One of the Models in a TunedModel

Instead of just comparing with four models with the default/given hyperparameters, we
will give `XGBoostClassifier` an unfair advantage By wrapping it in a `TunedModel` that
considers the best learning rate `eta` for the model.

````@example comparison
r1 = range(clf4, :eta, lower=0.01, upper=0.5, scale=:log10)
tuned_model_xg = TunedModel(
    model=clf4,
    ranges=[r1],
    tuning=Grid(resolution=10),
    resampling=CV(nfolds=5, rng=stable_rng()),
    measure=cross_entropy,
);
nothing #hide
````

Of course, one can wrap each of the four in a TunedModel if they are interested in
comparing the models over a large set of their hyperparameters.

### Comparing the models

Recall that we can evaluate a single model using the `evaluate` command. However, one
can also provide `evaluate` with a vector of models to compare, optionally tagging the
models with descriptive names for better display of the results, as shown below:

````@example comparison
models = [
    "Multilayer Perceptron" => clf1,
    "Bayesian LDA" => clf2,
    "Random Forest" => clf3,
    "Tuned Gradient Booster" => tuned_model_xg,
]

performance_evaluations = evaluate(
    models, X, y;
    resampling=CV(nfolds=2, rng=stable_rng()),
    repeats=5,
    measures=[log_loss, brier_loss, accuracy],
    verbosity=0,
);
nothing #hide
````

Notice here we are using 5 x 2 Monte Carlo cross-validation.

A vector of `PerformanceEvaluation` objects is returned. To get an executive summary, we
can do this:

````@example comparison
describe.(performance_evaluations) |> DataFrame |> println
````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

