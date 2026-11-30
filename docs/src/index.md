# Xisto.jl

Xisto (eXtended-ensemble Iterative Sampling and Trust-region Optimisation) fits force-field
parameters to experimental data from extended-ensemble simulations run with
[Molly.jl](https://github.com/JuliaMolSim/Molly.jl).

Each epoch of a fit

1. simulates every leg with Times Square Sampling (TSS), one simulation per temperature,
   pressure or alchemical ladder, and stores its configurations;
2. reweights the stored configurations to estimate the observables, free energies and their
   parameter gradients at every state, and at trial parameters;
3. takes trust-region steps whose Kullback–Leibler divergence is bounded within every state,
   each validated on held-out frames;
4. extrapolates beyond that bound with a linear model of the targets; the next epoch's
   simulation decides whether the extrapolation is kept.

A fit is a [`RefinementProblem`](@ref) run by [`refine!`](@ref) with an algorithm such as
[`ReplayTrustRegion`](@ref). The examples in `examples/` of the repository reproduce the fits of
the paper: water fitted to the targets of TIP3P-FB, starting from TIP3P or from Garnet, and the
joint fit of β-cyclodextrin, cyclopentanol and water to a binding free energy.
