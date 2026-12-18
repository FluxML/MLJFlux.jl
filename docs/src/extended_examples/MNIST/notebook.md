```@meta
EditURL = "notebook.jl"
```

# Using MLJ to classifiy the MNIST image dataset

This tutorial is available as a Jupyter notebook or julia script
[here](https://github.com/FluxML/MLJFlux.jl/tree/dev/docs/src/extended_examples/MNIST).

**This script tested using Julia 1.12**

````@example MNIST
using MLJ, StatisticalMeasures
using Flux
import MLJFlux
import MLUtils
import IterationControl # for `skip`
using StableRNGs
using MLJFlux

stable_rng() = StableRNG(123)
````

If running on a GPU, you will also need to `import CUDA` and `import cuDNN`.

````@example MNIST
using Plots
gr(size=(600, 300*(sqrt(5)-1)));
nothing #hide
````

## Basic training

Downloading the MNIST image dataset:

````@example MNIST
import MLDatasets: MNIST

ENV["DATADEPS_ALWAYS_ACCEPT"] = true
images, labels = MNIST(split=:train)[:];
nothing #hide
````

In MLJ, integers cannot be used for encoding categorical data, so we
must force the labels to have the `Multiclass` [scientific
type](https://juliaai.github.io/ScientificTypes.jl/dev/). For
more on this, see [Working with Categorical
Data](https://juliaai.github.io/MLJ.jl/dev/working_with_categorical_data/).

````@example MNIST
labels = coerce(labels, Multiclass);
images = coerce(images, GrayImage);
nothing #hide
````

Checking scientific types:

````@example MNIST
@assert scitype(images) <: AbstractVector{<:Image}
@assert scitype(labels) <: AbstractVector{<:Finite}
````

Looks good.

For general instructions on coercing image data, see [Type coercion
for image
data](https://juliaai.github.io/ScientificTypes.jl/dev/#Type-coercion-for-image-data)

````@example MNIST
images[1]
````

We start by defining a suitable `Builder` object. This is a recipe
for building the neural network. Our builder will work for images of
any (constant) size, whether they be color or black and white (ie,
single or multi-channel).  The architecture always consists of six
alternating convolution and max-pool layers, and a final dense
layer; the filter size and the number of channels after each
convolution layer is customisable.

````@example MNIST
import MLJFlux
struct MyConvBuilder
    filter_size::Int
    channels1::Int
    channels2::Int
    channels3::Int
end

function MLJFlux.build(b::MyConvBuilder, rng, n_in, n_out, n_channels)
    k, c1, c2, c3 = b.filter_size, b.channels1, b.channels2, b.channels3
    mod(k, 2) == 1 || error("`filter_size` must be odd. ")
    p = div(k - 1, 2) # padding to preserve image size
    init = Flux.glorot_uniform(rng)
    front = Chain(
        Conv((k, k), n_channels => c1, pad=(p, p), relu, init=init),
        MaxPool((2, 2)),
        Conv((k, k), c1 => c2, pad=(p, p), relu, init=init),
        MaxPool((2, 2)),
        Conv((k, k), c2 => c3, pad=(p, p), relu, init=init),
        MaxPool((2 ,2)),
        MLUtils.flatten)
    d = Flux.outputsize(front, (n_in..., n_channels, 1)) |> first
    return Chain(front, Dense(d, n_out, init=init))
end
````

**Notes.**

- There is no final `softmax` here, as this is applied by default in all MLJFLux
  classifiers. Customisation of this behaviour is controlled using using the `finaliser`
  hyperparameter of the classifier.

- Instead of calculating the padding `p`, Flux can infer the required padding in each
  dimension, which you enable by replacing `pad = (p, p)` with `pad = SamePad()`.

We now define the MLJ model.

````@example MNIST
clf = ImageClassifier(
    builder=MyConvBuilder(3, 16, 32, 32),
    batch_size=50,
    epochs=10,
    rng=stable_rng(),
)
````

You can add Flux options `optimiser=...` and `loss=...` in the above constructor
call. At present, `loss` must be a Flux-compatible loss, not an MLJ measure. To run on a
GPU, add to the constructor `acceleration=CUDALib()` and omit `rng`.

For illustration purposes, we won't use all the data here:

````@example MNIST
train = 1:500
test = 501:1000
````

Binding the model with data in an MLJ machine:

````@example MNIST
mach = machine(clf, images, labels);
nothing #hide
````

Training for 10 epochs on the first 500 images:

````@example MNIST
fit!(mach, rows=train, verbosity=2);
nothing #hide
````

Inspecting:

````@example MNIST
report(mach)
````

````@example MNIST
chain = fitted_params(mach).chain
````

Get raw learned parameters (weights and biases):

````@example MNIST
vec.(Flux.trainables(chain))
````

Adding 20 more epochs:

````@example MNIST
clf.epochs = clf.epochs + 20
fit!(mach, rows=train, verbosity=0);
nothing #hide
````

Computing an out-of-sample estimate of the loss:

````@example MNIST
predicted_labels = predict(mach, rows=test);
cross_entropy(predicted_labels, labels[test])
````

Or to fit and predict, in one line:

````@example MNIST
evaluate!(
    mach,
    resampling=Holdout(fraction_train=0.5),
    measure=cross_entropy,
    rows=1:1000,
    verbosity=0,
)
````

(We could also have specified `resampling=[(train, test),]` and dropped the `rows`
specification.)

## Wrapping the MLJFlux model with iteration controls

Any iterative MLJFlux model can be wrapped in *iteration controls*,
as we demonstrate next. For more on MLJ's `IteratedModel` wrapper,
see the [MLJ
documentation](https://alan-turing-institute.github.io/MLJ.jl/dev/controlling_iterative_models/).

The "self-iterating" classifier, called `iterated_clf` below, is for
iterating the image classifier defined above until one of the
following stopping criterion apply:

- `Patience(3)`: 3 consecutive increases in the loss
- `InvalidValue()`: an out-of-sample loss, or a training loss, is `NaN`, `Inf`, or `-Inf`
- `TimeLimit(t=5/60)`: training time has exceeded 5 minutes

These checks (and other controls) will be applied every two epochs
(because of the `Step(2)` control). Additionally, training a
machine bound to `iterated_clf` will:

- save a snapshot of the machine every three control cycles (every six epochs)
- record traces of the out-of-sample loss and training losses for plotting
- record mean value traces of each Flux parameter for plotting

For a complete list of controls, see [this
table](https://alan-turing-institute.github.io/MLJ.jl/dev/controlling_iterative_models/#Controls-provided).

### Wrapping the classifier

Some helpers

To extract the mean of each learned parameter array from an MLJFlux machine:

````@example MNIST
parameter_means(fitted_params) = mean.(vec.(Flux.trainables(fitted_params.chain)))'
````

The controls to apply:

````@example MNIST
save_control =
    IterationControl.skip(Save(joinpath(tempdir(), "mnist.jls")), predicate=3)

controls=[
    Step(2),
    Patience(3),
    InvalidValue(),
    TimeLimit(5/60),
    save_control,
    WithLossDo(loss-> (@info("out-of-sample loss: $loss"); loss)),
    WithTrainingLossesDo(),
    WithFittedParamsDo(parameter_means),
    WithIterationsDo(),
];
nothing #hide
````

Here `WithLossDo`, `WithTrainingLossDo`, `WithFittedParamsDo` and `WithIterationsDo` are
callbacks whose return values are written to a trace recorded for each control, accessed
as shown later. When no callback function is specified, the identity is used.

The "self-iterating" classifier:

````@example MNIST
iterated_clf = IteratedModel(
    clf,
    controls=controls,
    resampling=Holdout(fraction_train=0.7),
    measure=log_loss,
)
````

### Binding the wrapped model to data:

````@example MNIST
mach = machine(iterated_clf, images, labels);
nothing #hide
````

### Training

````@example MNIST
fit!(mach, rows=train);
nothing #hide
````

### Extraction of control traces:

````@example MNIST
traces = report(mach).traces
traces[6]
````

````@example MNIST
losses = traces[6].loss
training_losses = traces[7].training_loss
param_means = traces[8].called_back
epochs = traces[9].iterations
````

### Comparison of the training and out-of-sample losses:

````@example MNIST
plot(
    epochs,
    losses,
    xlab = "epoch",
    ylab = "cross entropy",
    label="out-of-sample",
)
plot!(epochs, training_losses, label="training")
savefig("loss.png");
nothing #hide
````

![](loss.png)

### Evolution of weights

````@example MNIST
n_epochs =  length(losses)
param_means2 = vcat(param_means...)
plot(
    epochs,
    param_means2,
    title="Flux parameter mean weights",
    xlab = "epoch",
)
savefig("weights.png");
nothing #hide
````

![](weights.png)

**Note.** The higher the number in the plot legend, the deeper the layer we are
**weight-averaging.

### Retrieving a snapshot for a prediction:

````@example MNIST
mach2 = machine(joinpath(tempdir(), "mnist3.jls"))
predict_mode(mach2, images[501:503])
````

### Restarting training

Mutating `iterated_clf.controls` or `clf.epochs` (which is otherwise
ignored) will allow you to restart training from where it left off.

````@example MNIST
iterated_clf.controls[2] = Patience(4)
fit!(mach, rows=train)

plot(
    epochs,
    losses,
    xlab = "epoch",
    ylab = "cross entropy",
    label="out-of-sample",
)
plot!(epochs, training_losses, label="training")
savefig("extended_losses.svg");
println(pwd())
````

![](extended_losses.svg)

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

