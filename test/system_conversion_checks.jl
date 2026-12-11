using Test

using Molly
using Xisto
using Xisto: constraint_geometry_parameters, cpu_unitless_boundary, cpu_unitless_coords,
    cpu_unitless_system

const DATA_DIR = joinpath(dirname(pathof(Molly)), "..", "data")
const FF_DIR = joinpath(DATA_DIR, "force_fields")

ethanol_ff(T) = MolecularForceField(
    joinpath(FF_DIR, "testing", "ethanol_garnet.xml");
    custom_residue_templates=joinpath(FF_DIR, "testing", "ethanol_garnet_residues.xml"),
    units=true, float_type=T)

# Unitful systems built as the examples and the ethanol fixture build them: solvated ethanol (DEXP) with reaction
# field or PME and LINCS-constrained hydrogen bonds, and the vacuum leg.
function ethanol_systems(T)
    ff = ethanol_ff(T)
    solvated(nonbonded_method) = System(
        joinpath(DATA_DIR, "ethanol_solv.pdb"), ff;
        array_type=Array,
        nonbonded_method,
        constraints=:hbonds,
        constraint_algorithm=SetupLINCS(),
        rigid_water=true,
        hydrogen_mass=3,
        float_type=T,
    )
    return (
        rf=solvated(SetupCoulombReactionField()),
        pme=solvated(SetupPME()),
        # The vacuum leg: no cutoff, no periodicity.
        vacuum=System(
            joinpath(DATA_DIR, "ethanol_vac.pdb"), ff;
            array_type=Array,
            boundary=CubicBoundary(T(Inf) * u"nm"),
            dist_cutoff=T(Inf) * u"nm",
            dist_buffer=T(0) * u"nm",
            neighbor_finder_type=DistanceNeighborFinder,
            nonbonded_method=NoCutoff(),
            constraints=:hbonds,
            constraint_algorithm=SetupLINCS(),
            rigid_water=true,
            hydrogen_mass=3,
            float_type=T,
            strictness=:nowarn,
        ),
    )
end

energy(sys) = potential_energy(sys, find_neighbors(sys; n_threads=1); n_threads=1)

widened(x) = Float64(ustrip(x))

@testset "cpu_unitless_system: Float64 source" begin
    for (name, sys) in pairs(ethanol_systems(Float64))
        conv = cpu_unitless_system(sys, Float64)
        @testset "$name" begin
            @test Molly.float_type(conv) === Float64
            @test Molly.float_type_high(conv) === Float64
            @test conv.energy_units == NoUnits
            @test conv.coords isa Array
            @test conv.grad_safe
            @test isempty(conv.constraints)
            @test isempty(conv.loggers)
            @test conv.neighbor_finder isa DistanceNeighborFinder
            @test conv.neighbor_finder.n_steps == 1
            @test Molly.neighbor_finder_masks(conv.neighbor_finder) ==
                  Molly.neighbor_finder_masks(sys.neighbor_finder)
            @test isapprox(energy(conv), ustrip(energy(sys)); rtol=1e-12)
        end
    end
end

@testset "cpu_unitless_system: Float32 source keeps widened values" begin
    for (name, sys) in pairs(ethanol_systems(Float32))
        conv = cpu_unitless_system(sys, Float64)
        @testset "$name" begin
            @test Molly.float_type(sys) === Float32
            @test Molly.float_type(conv) === Float64
            source_params = FFParameterSet(sys)
            conv_params = FFParameterSet(conv)
            # The copy has no constraints, so it lacks the constraint-geometry parameters
            geometry = keys(constraint_geometry_parameters(sys))
            @test !isempty(geometry)
            @test keys(conv_params) == filter(!in(geometry), keys(source_params))
            @test values(conv_params) == [Float64(source_params[name]) for name in keys(conv_params)]
            for field in (:mass, :charge, :σ, :ϵ, :λ)
                @test getfield.(conv.atoms, field) == widened.(getfield.(sys.atoms, field))
            end
            @test conv.coords == [widened.(c) for c in sys.coords]
            @test conv.boundary.side_lengths == widened.(sys.boundary.side_lengths)
            @test conv.k == widened(sys.k)
            @test conv.neighbor_finder.dist_cutoff == widened(sys.neighbor_finder.dist_cutoff)
        end
    end
end

@testset "frame geometry" begin
    sys = ethanol_systems(Float32).rf
    coords = cpu_unitless_coords(sys.coords, Float64)
    boundary = cpu_unitless_boundary(sys.boundary, Float64)
    @test coords == [widened.(c) for c in sys.coords]
    @test eltype(eltype(coords)) === Float64
    @test boundary isa CubicBoundary && eltype(boundary.side_lengths) === Float64
    @test boundary.side_lengths == widened.(sys.boundary.side_lengths)
end
