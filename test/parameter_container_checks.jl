using Random
using Test

using Enzyme
using Molly
using Xisto
using Xisto: atom_parameter_indices

const DATA_DIR = joinpath(dirname(pathof(Molly)), "..", "data")
const FF_DIR = joinpath(DATA_DIR, "force_fields")

# Ethanol in vacuum with DEXP + reaction field, and three TIP3P waters: two small unitless
# Float64 systems with different force fields.
function ethanol_system()
    ff = MolecularForceField(
        joinpath(FF_DIR, "testing", "ethanol_garnet.xml");
        custom_residue_templates=joinpath(FF_DIR, "testing", "ethanol_garnet_residues.xml"),
        units=false, float_type=Float64)
    return System(joinpath(DATA_DIR, "ethanol_vac.pdb"), ff;
                  units=false, grad_safe=true, center_coords=false)
end

function water_system()
    ff = MolecularForceField(joinpath(FF_DIR, "tip3p.xml");
                             units=false, float_type=Float64)
    return System(joinpath(DATA_DIR, "water_3mol_cubic.pdb"), ff;
                  units=false, grad_safe=true, dist_cutoff=0.8, dist_buffer=0.1)
end

const ETHANOL = ethanol_system()
const WATER = water_system()

expected_names(sys) =
    filter(name -> !endswith(name, "_mass"), collect(keys(Molly.extract_parameters(sys))))

# Molly's charge key of atom `i`: `atom_<charge type>_charge`, the atom type by default
charge_name(sys, i) = Molly.atom_parameter_keys(sys.atoms_data[i])[2]

energy(sys, params, plan, coords, neighbors) =
    potential_energy(inject_gradients(sys, params, plan, coords), neighbors; n_threads=1)

vector_loss(θ, p, sys, plan, coords, neighbors) =
    energy(sys, FFParameterSet(p, θ), plan, coords, neighbors)

function vector_gradient(p, sys, plan, coords, neighbors)
    θ = values(p)
    dθ = zero(θ)
    Enzyme.autodiff(
        Enzyme.set_runtime_activity(Enzyme.Reverse), vector_loss, Enzyme.Active,
        Enzyme.Duplicated(θ, dθ), Enzyme.Const(p), Enzyme.Const(sys), Enzyme.Const(plan),
        Enzyme.Const(coords), Enzyme.Const(neighbors))
    return dθ
end

function duplicated_gradient(params, sys, plan, coords, neighbors)
    shadow = zero(params)
    Enzyme.autodiff(
        Enzyme.set_runtime_activity(Enzyme.Reverse), energy, Enzyme.Active,
        Enzyme.Const(sys), Enzyme.Duplicated(params, shadow), Enzyme.Const(plan),
        Enzyme.Const(coords), Enzyme.Const(neighbors))
    return shadow
end

@testset "construction" begin
    p = FFParameterSet([ETHANOL, WATER])
    names = collect(keys(p))
    @test issorted(names)
    @test names == sort(unique(vcat(expected_names(ETHANOL), expected_names(WATER))))
    @test !any(name -> endswith(name, "_mass"), names)
    @test valtype(p) == Float64
    @test length(p) == length(names)

    # The order depends only on the names, and a shared name keeps the first system's value.
    reversed = FFParameterSet([WATER, ETHANOL])
    @test collect(keys(reversed)) == names
    @test p["inter_CO_dist_cutoff"] == 1.0
    @test reversed["inter_CO_dist_cutoff"] == 0.8
    @test FFParameterSet(ETHANOL)["inter_DEXP_alpha"] == p["inter_DEXP_alpha"]

    @test p["atom_O1_charge"] == ETHANOL.atoms[3].charge

    # Atoms sharing a charge key must share a charge: Molly leaves such a key out and
    #   reports it through its strictness setting.
    atoms = copy(WATER.atoms)
    a = atoms[2]
    atoms[2] = Atom(a.index, a.atom_type, a.mass, 0.5, a.σ, a.ϵ, a.λ, a.alch_role)
    mixed = System(WATER; atoms)
    withenv("MOLLY_STRICTNESS" => "error") do
        @test_throws ErrorException FFParameterSet(mixed)
    end
    withenv("MOLLY_STRICTNESS" => "nowarn") do
        @test !haskey(FFParameterSet(mixed), charge_name(WATER, 2))
    end
    @test_throws ArgumentError FFParameterSet(System[])
end

@testset "dictionary interface" begin
    p = FFParameterSet(ETHANOL)
    names = collect(keys(p))
    name = "inter_DEXP_alpha"
    i = findfirst(==(name), names)

    @test p[i] == p[name] == values(p)[i]
    @test first(p) == (names[1] => values(p)[1])
    @test collect(p) == [n => v for (n, v) in zip(names, values(p))]
    @test haskey(p, name) && !haskey(p, "missing") && !haskey(p, :inter_DEXP_alpha)
    @test get(p, name, nothing) == p[name]
    @test get(p, "missing", nothing) === nothing
    @test_throws KeyError p["missing"]
    @test_throws KeyError (p["missing"] = 1.0)

    q = copy(p)
    @test q.schema === p.schema
    @test values(q) == values(p) && values(q) !== values(p)
    q[name] = 2.0
    @test q[name] == 2.0 && p[name] != 2.0
    q[i] = 3.0
    @test q[name] == 3.0
    values(q)[i] = 4.0
    @test q[name] == 4.0

    z = zero(p)
    @test z.schema === p.schema
    @test all(iszero, values(z))

    θ = collect(1.0:length(p))
    rewrapped = FFParameterSet(p, θ)
    @test rewrapped.schema === p.schema
    @test values(rewrapped) === θ
    @test rewrapped[name] == i
    @test_throws DimensionMismatch FFParameterSet(p, θ[1:(end - 1)])
end

@testset "atom parameter indices" begin
    p = FFParameterSet([ETHANOL, WATER])
    names = collect(keys(p))
    for sys in (ETHANOL, WATER)
        idx = atom_parameter_indices(p, sys)
        @test length(idx.charge) == length(idx.σ) == length(idx.ϵ) == length(sys.atoms)
        for (i, (atom, data)) in enumerate(zip(sys.atoms, sys.atoms_data))
            @test names[idx.charge[i]] == charge_name(sys, i) == "atom_$(data.atom_type)_charge"
            @test names[idx.σ[i]] == "atom_$(data.atom_type)_σ"
            @test names[idx.ϵ[i]] == "atom_$(data.atom_type)_ϵ"
            @test p[idx.charge[i]] == atom.charge
            @test p[idx.σ[i]] == atom.σ
            @test p[idx.ϵ[i]] == atom.ϵ
        end
    end
    absent = atom_parameter_indices(FFParameterSet(ETHANOL), WATER)
    @test all(iszero, absent.charge) && all(iszero, absent.σ) && all(iszero, absent.ϵ)
end

@testset "Enzyme gradients" begin
    p = FFParameterSet([ETHANOL, WATER])
    sys = ETHANOL
    plan = ParameterPlan(sys, p)
    neighbors = find_neighbors(sys; n_threads=1)
    dict = Dict{String, Float64}(p)
    dict_shadow = Dict(name => 0.0 for name in keys(dict))
    Enzyme.autodiff(
        Enzyme.set_runtime_activity(Enzyme.Reverse), energy, Enzyme.Active,
        Enzyme.Const(sys), Enzyme.Duplicated(dict, dict_shadow),
        Enzyme.Const(ParameterPlan(sys, dict)), Enzyme.Const(sys.coords),
        Enzyme.Const(neighbors))
    reference = [dict_shadow[name] for name in keys(p)]

    dθ = vector_gradient(p, sys, plan, sys.coords, neighbors)
    shadow = duplicated_gradient(p, sys, plan, sys.coords, neighbors)
    @test any(!iszero, reference)
    @test isapprox(dθ, reference; rtol=1e-12, atol=1e-12)
    @test isapprox(values(shadow), reference; rtol=1e-12, atol=1e-12)
    @test shadow.schema === p.schema
    # Keys this system does not use get a zero gradient.
    @test all(name -> iszero(dθ[findfirst(==(name), collect(keys(p)))]),
              filter(name -> occursin("tip3p", name), collect(keys(p))))

    @test isconcretetype(only(Base.return_types(FFParameterSet, (typeof(p), Vector{Float64}))))
    @test isconcretetype(only(Base.return_types(
        inject_gradients, (typeof(sys), typeof(p), typeof(plan), typeof(sys.coords)))))
end

@testset "concurrent gradients on one shared container" begin
    p = FFParameterSet([ETHANOL, WATER])
    sys = ETHANOL
    plan = ParameterPlan(sys, p)
    rng = Xoshiro(13)
    coord_sets = [sys.coords .+ [0.01 .* randn(rng, eltype(sys.coords)) for _ in sys.coords]
                  for _ in 1:(2 * Threads.nthreads())]
    neighbor_sets = [find_neighbors(System(sys; coords); n_threads=1) for coords in coord_sets]
    shared_values = copy(values(p))

    serial = [(vector_gradient(p, sys, plan, c, nb), values(duplicated_gradient(p, sys, plan, c, nb)))
              for (c, nb) in zip(coord_sets, neighbor_sets)]
    tasks = [Threads.@spawn (vector_gradient(p, sys, plan, c, nb),
                             values(duplicated_gradient(p, sys, plan, c, nb)))
             for (c, nb) in zip(coord_sets, neighbor_sets)]
    concurrent = fetch.(tasks)

    @test Threads.nthreads() > 1
    @test all(zip(concurrent, serial)) do ((c_dθ, c_dp), (s_dθ, s_dp))
        isapprox(c_dθ, s_dθ; rtol=1e-12) && isapprox(c_dp, s_dp; rtol=1e-12)
    end
    @test all(((dθ, dp),) -> isapprox(dθ, dp; rtol=1e-12), serial)
    @test length(unique(first.(serial))) == length(serial)
    @test values(p) == shared_values
end
