# The model specification of https://github.com/FluxML/MLJFlux.jl/issues/358

using MLJ
using MLJFlux
using Flux
using Optimisers

const BUDGET = 5/60   # hours

formula_batch_size(n) = clamp(2^round(Int, log2(sqrt(n))), 1, 256)

network(hidden, batch_size) = NeuralNetworkRegressor(
    builder = MLJFlux.MLP(hidden=hidden),
    batch_size = batch_size,
    shuffle = true,
)

pipeline(hidden, batch_size) =
    FillImputer() |>
    Standardizer() |>
    TransformedTargetModel(network(hidden, batch_size), transformer=Standardizer())

# `WithLossDo` does nothing, but its trace keeps the validation loss of every epoch:
iterated(hidden, batch_size; budget=BUDGET, extra_controls=[]) = IteratedModel(
    pipeline(hidden, batch_size);
    controls = [
        Step(1),
        NumberSinceBest(6),
        InvalidValue(),
        NumberLimit(200),
        TimeLimit(budget),
        WithLossDo(loss -> nothing),
        extra_controls...,
    ],
    resampling = Holdout(fraction_train=0.7),
    measure = rms,
)

# the network inside an `iterated` model:
get_network(iterated_model) =
    iterated_model.model.transformed_target_model_deterministic.model

# the validation loss of each epoch, from a machine bound to an `iterated` model:
validation_curve(mach) =
    only(t.loss for t in report(mach).traces if t.control isa WithLossDo)
    