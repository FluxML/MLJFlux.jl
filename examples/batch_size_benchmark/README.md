# Batch size benchmark

Code for the benchmark planned in
[#358](https://github.com/FluxML/MLJFlux.jl/issues/358): a fixed `batch_size=8` against
a batch size that grows with the data, for two MLP sizes, on tabular regression.

- `model.jl`: the model specification from the issue
- `smoke_test.jl`: fits all four network configurations on a small synthetic dataset

To run the smoke test (about a minute on a CPU, most of it compilation):

```
cd examples/batch_size_benchmark
julia --project=. smoke_test.jl
```
