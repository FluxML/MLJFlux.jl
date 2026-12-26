# Smoke test for the model specification in model.jl, on a small synthetic dataset.
# Run from this folder with `julia --project=. smoke_test.jl`.

using Test
using Random
using StableRNGs

include("model.jl")

# numeric and categorical features, with some missing values:
function synthetic_data(n; rng=StableRNG(123))
    x1 = randn(rng, n)
    x2 = randn(rng, n)
    c = rand(rng, ["a", "b", "c", "d"], n)
    effect = Dict("a" => 0.0, "b" => 1.0, "c" => -1.0, "d" => 2.0)
    y = 3 .* x1 .- x2 .+ getindex.(Ref(effect), c) .+ 0.1 .* randn(rng, n)
    x1 = Vector{Union{Missing,Float64}}(x1)
    x1[1:10] .= missing
    X = (; x1, x2, c=coerce(c, Multiclass))
    return X, y
end

X, y = synthetic_data(300)
n = length(first(partition(eachindex(y), 0.7)))   # rows used for fitting
configs = [(hidden, b) for hidden in ((128, 64), (64, 32))
    for b in (8, formula_batch_size(n))]

t0 = time()

@testset "fixed settings" begin
    for (hidden, b) in configs
        net = get_network(iterated(hidden, b))
        @test net.builder.hidden == hidden
        @test net.builder.σ == Flux.relu
        @test net.builder.dropout == 0
        @test net.batch_size == b
        @test net.shuffle
        @test net.optimiser == Optimisers.Adam()
        @test net.loss == Flux.mse
        @test net.lambda == 0
        @test isempty(net.embedding_dims)
        # nothing else differs from the defaults:
        default = NeuralNetworkRegressor()
        for name in propertynames(net)
            name in (:builder, :batch_size, :shuffle) && continue
            @test getproperty(net, name) == getproperty(default, name)
        end
    end
end

@testset "fit and predict: hidden=$hidden, batch_size=$b" for (hidden, b) in configs
    # the training losses of the network after each step:
    history = []
    record = WithMachineDo(m -> push!(history, copy(training_losses(m))))
    mach = machine(iterated(hidden, b; extra_controls=[record]), X, y)
    Random.seed!(1001)
    fit!(mach, verbosity=0)

    @test all(isfinite, predict(mach, X))

    # each `Step(1)` adds one epoch to the same network, rather than restarting:
    k = report(mach).n_iterations
    @test length(history) == k
    @test all(length(history[i]) == i for i in 1:k)
    @test all(history[i] == history[i + 1][1:i] for i in 1:(k - 1))

    # the validation loss curve has one value per epoch:
    curve = validation_curve(mach)
    @test length(curve) == k
    @test all(isfinite, curve)

    # embedding dimension `min(c - 1, 10)` for the feature with 4 levels:
    fp = fitted_params(fitted_params(mach).machine)
    chain = fp.transformed_target_model_deterministic.model.chain
    @test any(l -> l isa Flux.Embedding && size(l.weight) == (3, 4), chain[1].embedders)

    println("hidden=$hidden, batch_size=$b: $k epochs, ",
        "final validation rmse $(round(last(curve), digits=3))")
end

println("smoke test took $(round(time() - t0, digits=1)) seconds")
