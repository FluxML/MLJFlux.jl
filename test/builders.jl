# to control chain initialization:
myinit(n, m) = reshape(convert(Vector{Float32}, (1:n*m)), n , m)

mutable struct TESTBuilder <: MLJFlux.Builder end
MLJFlux.build(builder::TESTBuilder, rng, n_in, n_out) =
    Flux.Chain(Flux.Dense(n_in, n_out, init=myinit))

@testset_accelerated "issue #152" accel begin

    # data:
    n = 100
    d = 5
    Xmat = rand(Float32, n, d)
#    Xmat = fill(one(Float32), n, d)
    X = MLJBase.table(Xmat);
    y = X.x1 .^2 + X.x2 .* X.x3 - 4 * X.x4

    # train a model on all the data using batch size > 1:
    model = MLJFlux.NeuralNetworkRegressor(builder=TESTBuilder(),
                                           batch_size=25,
                                           epochs=1,
                                           loss=Flux.mse,
                                           acceleration=accel)
    mach = machine(model, X, y)
    fit!(mach, verbosity=0)

    # extract the pre-training loss computed in the `MLJFlux.train(...)` method:
    pretraining_loss = report(mach).training_losses[1]

    # compute by hand:
    chain0 = myinit(1, d)
    pretraining_yhat = Xmat*chain0' |> vec
    @test y isa Vector && pretraining_yhat isa Vector
    pretraining_loss_by_hand =  StatisticalMeasures.l2(pretraining_yhat, y) |> mean
    mean(((pretraining_yhat - y).^2)[1:2])

    # compare:
    @test pretraining_loss ≈ pretraining_loss_by_hand

end

@testset_accelerated "Short" accel begin
    builder = MLJFlux.Short(n_hidden=4, σ=Flux.relu, dropout=0.5)
    chain = MLJFlux.build(builder, StableRNGs.StableRNG(123), 5, 3)
    ps = Flux.trainables(chain)
    @test size.(ps) == [(4, 5), (4,), (3, 4), (3,)]

    # reproducibility:
    chain2 = MLJFlux.build(builder, StableRNGs.StableRNG(123), 5, 3)
    x = rand(Float32, 5)
    @test chain(x) ≈ chain2(x)
end

@testset_accelerated "@builder" accel begin
    builder = MLJFlux.@builder(Flux.Chain(Flux.Dense(
        n_in,
        4,
        init = (out, in) -> randn(rng, out, in)
    ), Flux.Dense(4, n_out)))
    rng = StableRNGs.StableRNG(123)
    chain = MLJFlux.build(builder, rng, 5, 3)
    ps = Flux.trainables(chain)
    @test size.(ps) == [(4, 5), (4,), (3, 4), (3,)]

    chain2 = MLJFlux.build(builder, StableRNGs.StableRNG(1), 5, 3)
    @test chain.layers[1].weight != chain2.layers[1].weight

    chain3 = MLJFlux.build(builder, rng, 5, 3)
    @test chain.layers[1].weight != chain3.layers[1].weight

    conv_builder = MLJFlux.@builder begin
        front = Flux.Chain(Flux.Conv((3, 3), n_channels => 16), Flux.flatten)
        d = Flux.outputsize(front, (n_in..., n_channels, 1)) |> first
        Flux.Chain(front, Flux.Dense(d, n_out));
    end

    chain4 = MLJFlux.build(conv_builder, nothing, (5, 5), 3, 2)
    ps4 = Flux.trainables(chain4)
    @test size.(ps4) == [(3, 3, 2, 16), (16,), (3, 144), (3,)]
end

@testset_accelerated "MLP" accel begin
    builder = MLJFlux.MLP(hidden = (2, 2))
    rng = StableRNGs.StableRNG(123)
    nn = MLJFlux.build(builder, rng, 3, 3)
    @test length(nn.layers) == 3
    @test size(nn.layers[1].weight) == (2, 3)
end

@testset_accelerated "MLP with dropout (#255)" accel begin
    rng = StableRNGs.StableRNG(123)

    # default: no Dropout layers, same chain as before
    nn = MLJFlux.build(MLJFlux.MLP(hidden = (2, 2)), rng, 3, 3)
    @test !any(l -> l isa Flux.Dropout, nn.layers)
    @test length(nn.layers) == 3
    @test MLJFlux.MLP((2, 2), Flux.relu).dropout == 0.0

    # one number: Dropout after every hidden layer
    nn = MLJFlux.build(MLJFlux.MLP(hidden = (4, 4), dropout = 0.3), rng, 3, 2)
    @test length(nn.layers) == 5
    @test nn.layers[2] isa Flux.Dropout && nn.layers[2].p == 0.3
    @test nn.layers[4] isa Flux.Dropout && nn.layers[4].p == 0.3

    # one value per hidden layer, 0 means no Dropout there
    nn = MLJFlux.build(MLJFlux.MLP(hidden = (4, 4), dropout = (0.0, 0.2)), rng, 3, 2)
    @test length(nn.layers) == 4
    @test nn.layers[3] isa Flux.Dropout && nn.layers[3].p == 0.2
    @test size.(Flux.trainables(nn)) == [(4, 3), (4,), (4, 4), (4,), (2, 4), (2,)]

    # wrong number of values
    @test_throws MLJFlux.ERR_DROPOUT_ARGS((0.1,), 2) MLJFlux.build(
        MLJFlux.MLP(hidden = (4, 4), dropout = (0.1,)), rng, 3, 2)

    # same rng gives the same weights and the same dropout masks
    builder = MLJFlux.MLP(hidden = (4, 4), dropout = 0.5)
    nn1 = MLJFlux.build(builder, StableRNGs.StableRNG(1), 3, 2)
    nn2 = MLJFlux.build(builder, StableRNGs.StableRNG(1), 3, 2)
    x = rand(Float32, 3)
    @test nn1(x) ≈ nn2(x)
    Flux.trainmode!(nn1)
    Flux.trainmode!(nn2)
    @test nn1(x) ≈ nn2(x)
end

@testset "Linear is deprecated" begin
    @test_logs (:warn, r"deprecated") MLJFlux.Linear()
    # the regressors still use `Linear` by default, but without a warning:
    @test_logs MLJFlux.NeuralNetworkRegressor()
    @test_logs MLJFlux.MultitargetNeuralNetworkRegressor()
end
