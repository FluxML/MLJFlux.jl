# The model specification of https://github.com/FluxML/MLJFlux.jl/issues/358

using MLJ
using MLJFlux
using Flux
using Optimisers

const BUDGET = 5/60   # hours

formula_batch_size(n) = clamp(2^round(Int, log2(sqrt(n))), 1, 256)

# `acceleration=CUDALibs()` trains on a GPU (load CUDA and cuDNN first):
network(hidden, batch_size; acceleration=CPU1()) = NeuralNetworkRegressor(
    builder = MLJFlux.MLP(hidden=hidden),
    batch_size = batch_size,
    shuffle = true,
    acceleration = acceleration,
)

pipeline(hidden, batch_size; acceleration=CPU1()) =
    FillImputer() |>
    Standardizer() |>
    TransformedTargetModel(network(hidden, batch_size; acceleration), transformer=Standardizer())

# `WithLossDo()` and `WithTrainingLossesDo()` do nothing, but their traces keep the
# validation loss and the training loss of every epoch:
iterated(hidden, batch_size; budget=BUDGET, acceleration=CPU1()) = IteratedModel(
    pipeline(hidden, batch_size; acceleration);
    controls = [
        Step(1),
        NumberSinceBest(6),
        InvalidValue(),
        NumberLimit(200),
        TimeLimit(budget),
        WithLossDo(),
        WithTrainingLossesDo(),
    ],
    resampling = Holdout(fraction_train=0.7),
    measure = rms,
)

# the network inside an `iterated` model:
get_network(iterated_model) =
    iterated_model.model.transformed_target_model_deterministic.model

# from a machine bound to an `iterated` model:
control_trace(mach, C) = only(t for t in report(mach).traces if t.control isa C)
validation_curve(mach) = control_trace(mach, WithLossDo).loss
training_curve(mach) = control_trace(mach, WithTrainingLossesDo).training_loss
# the controls that stopped training:
stopped_by(mach) = [t.control for t in report(mach).traces if t.triggered_stop]
