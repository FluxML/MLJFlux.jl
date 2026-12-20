### EntityEmbedder with MLJ Interface

# `EntityEmbedder` is a `MLJWrappers.Transformer` restricted to MLJFlux models. It keeps
# its own type, so that it keeps its name, docstring and load path, but all the work is
# done by `Transformer`, so fixes there also apply here.

mutable struct EntityEmbedder{M <: MLJFluxModel} <: Unsupervised
    model::M
end;

const ERR_MODEL_UNSPECIFIED = ErrorException("You must specify a suitable MLJFlux supervised model, as in `EntityEmbedder(model=...)`. ")

function EntityEmbedder(;model=nothing)
    model === nothing && throw(ERR_MODEL_UNSPECIFIED)
    return EntityEmbedder(model)
end;

# the `Transformer` doing the work:
transformer(embedder::EntityEmbedder) = MLJWrappers.Transformer(embedder.model)


# ## Metadata

MMI.metadata_pkg(
    EntityEmbedder,
    package_name = "MLJFlux",
    package_uuid = "094fc8d1-fd35-5302-93ea-dabda2abf845",
    package_url = "https://github.com/FluxML/MLJFlux.jl",
    is_pure_julia = true,
    is_wrapper = true
)

MMI.metadata_model(
    EntityEmbedder,
    load_path = "MLJFlux.EntityEmbedder",
)

MMI.constructor(::Type{<:EntityEmbedder}) = EntityEmbedder
MMI.target_in_fit(::Type{<:EntityEmbedder}) = true


# ## Method forwarding

for method in [
    :reformat,
    :fit,
    :update,
    :fitted_params,
    :report,
    :transform,
    :training_losses,
    :feature_importances,
    ]

    quote
        MMI.$method(embedder::EntityEmbedder, args...) =
            MMI.$method(transformer(embedder), args...)
    end |> eval
end


# ## Trait forwarding

for trait in [
    :input_scitype,
    :output_scitype,
    :target_scitype,
    :supports_training_losses,
    :reports_feature_importances,
    :supports_weights,
    :supports_class_weights,
    :iteration_parameter,
    ]

    quote
        MMI.$trait(::Type{<:EntityEmbedder{M}}) where M =
            MMI.$trait(MLJWrappers.Transformer{M})
    end |> eval
end


"""
    EntityEmbedder(; model=supervised_mljflux_model)

Wrapper for a MLJFlux supervised model, to convert it to a transformer. Such transformers
are still presented a target variable in training, but they behave as transformers in MLJ
pipelines. They are entity embedding transformers, in the sense of the article, "Entity
Embeddings of Categorical Variables" by Cheng Guo, Felix Berkhahn.

# Training data

In MLJ (or MLJBase) bind an instance unsupervised `model` to data with

    mach = machine(embed_model, X, y)

Here:

- `embed_model` is an instance of `EntityEmbedder`, which wraps a supervised MLJFlux
  model, `model`, which must be an instance of one of these:
  `MLJFlux.NeuralNetworkClassifier`, `NeuralNetworkBinaryClassifier`,
  `MLJFlux.NeuralNetworkRegressor`,`MLJFlux.MultitargetNeuralNetworkRegressor`.

- `X` is any table of input features supported by the model being wrapped. Features to be
  transformed must have element scitype `Multiclass` or `OrderedFactor`. Use `schema(X)`
  to check scitypes.

- `y` is the target, which can be any `AbstractVector` supported by the model being
  wrapped.

Train the machine using `fit!(mach)`.

# Examples

In the following example we wrap a `NeuralNetworkClassifier` as an `EntityEmbedder`, so
that it can be used to supply continuously encoded features to a nearest neighbor model,
which does not support categorical features.

## Simple Example
```julia
using MLJ

# Setup some data
N = 400
X = (
  a = rand(Float32, N),
  b = categorical(rand("abcde", N)),
  c = categorical(rand("ABCDEFGHIJ", N), ordered = true),
)

y = categorical(rand("YN", N));

# Initiate model
EntityEmbedder = @load EntityEmbedder pkg=MLJFlux

# Flux model to do learn the entity embeddings:
NeuralNetworkClassifier = @load NeuralNetworkClassifier pkg=MLJFlux

# Instantiate the models:
clf = NeuralNetworkClassifier(embedding_dims=Dict(:b => 2, :c => 3))
emb = EntityEmbedder(clf)

# Train and transform the data using the embedder:
mach = machine(emb, X, y)
fit!(mach)
Xnew = transform(mach, X)

# Compare schemas before and after transformation
schema(X)
schema(Xnew)
```

## Using with Downstream Models (Pipeline)
```julia
using MLJ

# Setup some data
N = 400
X = (
  a = rand(Float32, N),
  b = categorical(rand("abcde", N)),
  c = categorical(rand("ABCDEFGHIJ", N), ordered = true),
)

y = categorical(rand("YN", N));

# Initiate model
EntityEmbedder = @load EntityEmbedder pkg=MLJFlux

# Flux model to do learn the entity embeddings:
NeuralNetworkClassifier = @load NeuralNetworkClassifier pkg=MLJFlux

# Other supervised model type, requiring `Continuous` features:
KNNClassifier = @load KNNClassifier pkg=NearestNeighborModels

# Instantiate the models:
clf = NeuralNetworkClassifier(embedding_dims=Dict(:b => 2, :c => 3))
emb = EntityEmbedder(clf)

# Now construct the pipeline:
pipe = emb |> KNNClassifier()

# And train it to make predictions:
mach = machine(pipe, X, y)
fit!(mach)
predict(mach, X)[1:3]
```

It is to be emphasized that the `NeuralNertworkClassifier` is only being used to
learn entity embeddings, not to make predictions, which here are made by
`KNNClassifier()`.

See also
[`NeuralNetworkClassifier`](@ref), [`NeuralNetworkRegressor`](@ref)
"""
EntityEmbedder
