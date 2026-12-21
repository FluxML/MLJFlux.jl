<div align="left">
    <img width="490" alt="image" src="https://github.com/FluxML/MLJFlux.jl/assets/49572294/f28300e9-44cb-4d1a-8acf-8a682230be31">
    
An interface to the Flux deep learning models for the [MLJ](https://github.com/alan-turing-institute/MLJ.jl) machine learning framework

</div>

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://fluxml.github.io/MLJFlux.jl/dev/)


| Branch   | Julia | CPU CI | GPU CI | Coverage |
| -------- | ----- | ------ | -----  | -------- |
| `master` | v1    | [![Continuous Integration (CPU)][gha-img-master]][gha-url] | [![Continuous Integration (GPU)][buildkite-julia1-img-master]][buildkite-url] | [![Code Coverage][coveralls-img-master]][coveralls-url] |
| `dev`    | v1    | [![Continuous Integration (CPU)][gha-img-dev]][gha-url] | [![Continuous Integration (GPU)][buildkite-julia1-img-dev]][buildkite-url] | [![Code Coverage][coveralls-img-dev]][coveralls-url] |

[gha-img-master]: https://github.com/FluxML/MLJFlux.jl/workflows/CI/badge.svg?branch=master "Continuous Integration (CPU)"
[gha-img-dev]: https://github.com/FluxML/MLJFlux.jl/workflows/CI/badge.svg?branch=dev "Continuous Integration (CPU)"
[gha-url]: https://github.com/FluxML/MLJFlux.jl/actions/workflows/ci.yml

[buildkite-julia1-img-master]: https://badge.buildkite.com/ae439e1f6ed6f178342a0ed166d0983de6ec1b72325e4e3e7e.svg?branch=master&step=Julia%20v1 "Continuous Integration (GPU)"
[buildkite-julia1-img-dev]: https://badge.buildkite.com/ae439e1f6ed6f178342a0ed166d0983de6ec1b72325e4e3e7e.svg?branch=dev&step=Julia%20v1 "Continuous Integration (GPU)"
[buildkite-url]: https://buildkite.com/julialang/mljflux-dot-jl

[coveralls-img-master]: https://coveralls.io/repos/github/alan-turing-institute/MLJFlux.jl/badge.svg?branch=master "Code Coverage"
[coveralls-img-dev]: https://coveralls.io/repos/github/alan-turing-institute/MLJFlux.jl/badge.svg?branch=dev "Code Coverage"
[coveralls-url]: https://github.com/FluxML/MLJFlux.jl/actions/workflows/ci.yml



## Code Snippet

```julia
using MLJ, MLJFlux, Optimisers, RDatasets, Plots
```

Grab some data and split into features and target:

```julia
iris = RDatasets.dataset("datasets", "iris");
y, X = unpack(iris, ==(:Species), rng=123);
```

Load model code and instantiate an MLJFlux model:

```julia
NeuralNetworkClassifier = @load NeuralNetworkClassifier pkg=MLJFlux

model = NeuralNetworkClassifier(
    builder=MLJFlux.MLP(; hidden=(5,4)),
    batch_size=8,
    optimiser=Nesterov(),
    eta=0.0001,              # learning rate overriding optimiser value
    epochs=50,               # ignored when model is wrapped as below
    acceleration=CUDALibs()  # for GPU training - omit for CPU
)
```

Next we wrap in "iteration controls". Here "loss" is a validation (out-of-sample loss).

```julia
controls = [
    Step(1),               # Apply controls every epoch
    NumberLimit(1000),     # Don't train for more than 1000 control cycles (= epochs)
    Patience(4),           # Stop after 4 increases of the loss
    NumberSinceBest(5),    # Or if the best loss occurred 5 iterations ago
    TimeLimit(30/60),      # Or if 30 minutes has passed
    WithModelDo(model -> (model.eta *= 0.95)), # Exponential learning rate decay
    WithLossDo(),          # To get a trace of the loss
    WithTrainingLossesDo() # To get a trace of the training loss
]

iterated_model = IteratedModel(
    model;
    resampling=Holdout(fraction_train=0.5), # loss and stopping are based on out-of-sample
    measure=log_loss,
    controls,
);
```

Train the wrapped model:

```julia-repl
julia> mach = machine(iterated_model, X, y)
julia> fit!(mach)
[ Info: final loss: 1.1776549935251757
[ Info: final training loss: 1.1684082
[ Info: Stop triggered by NumberSinceBest(5) stopping criterion. 
[ Info: Total of 234 iterations.
```

Extract control traces:

```julia-repl
julia> traces = report(mach).traces
8-element Vector{Any}:
 ControlTrace{<:Step}, ending (new_iterations = 234, new_steps = 234)
 ControlTrace{<:NumberLimit}, ending (number = 234,)
 ControlTrace{<:Patience}, ending (loss = 1.1776549935251757, n_increases = 0)
 ControlTrace{<:NumberSinceBest}, ending (best = 1.1776549909107124, number_since_best = 5)
 ControlTrace{<:TimeLimit}, ending (time = Dates.DateTime("2026-12-22T08:29:51.551"),)
 ControlTrace{<:WithModelDo}, ending (model = NeuralNetworkClassifier(builder = MLP(hidden = (5, 4), …), …), called_back = 6.128068871993317e-10)
 ControlTrace{<:WithLossDo}, ending (loss = 1.1776549935251757, called_back = 1.1776549935251757)
 ControlTrace{<:WithTrainingLossesDo}, ending (training_loss = 1.1684082f0, called_back = Float32[1.1684082])
```

Extract validation/training losses and plot them:

```julia
losses = traces[7].loss;
training_losses = traces[8].training_loss;
```

```julia
plot(training_losses, label="Training Loss")
plot!(losses, label="Validation Loss", linewidth=2, size=(800,400))
```

![](readme_figure.png)
