# The water example's own experimental reference tables (`artifacts/`: the density table,
#   the RDFs and TIP3P-FB's table) and the atom pairs of its RDFs. Included by
#   water_temperature.jl; the shared loaders are in examples/common/reference_data.jl.

"""Load the requested temperatures from the experimental density table."""
function load_density_targets(path; temperatures)
    rows = Dict{Int,Float64}()
    for (line_i, raw_line) in enumerate(eachline(path))
        line_i == 1 && continue
        fields = strip.(split(raw_line, ','))
        length(fields) == 2 || throw(ArgumentError("invalid density row $line_i"))
        temperature = tryparse(Int, fields[1])
        density = tryparse(Float64, fields[2])
        isnothing(temperature) && throw(ArgumentError("invalid temperature on row $line_i"))
        isnothing(density) && throw(ArgumentError("invalid density on row $line_i"))
        isfinite(density) || throw(ArgumentError("non-finite density on row $line_i"))
        haskey(rows, temperature) && throw(ArgumentError("duplicate temperature $temperature"))
        rows[temperature] = density
    end
    missing = setdiff(temperatures, keys(rows))
    isempty(missing) || throw(ArgumentError("density table is missing temperatures $missing"))
    return [(temperature_c=temperature, density_kgl=rows[temperature])
            for temperature in temperatures]
end

"""Load one fixed-grid experimental RDF table with distances in angstrom."""
function load_rdf_targets(path)
    lines = readlines(path)
    !isempty(lines) && strip(lines[1]) == "Distance,RDF" ||
        throw(ArgumentError("invalid RDF header in $path"))
    rows = map(enumerate(lines[2:end])) do (row_i, line)
        fields = strip.(split(line, ','))
        length(fields) == 2 || throw(ArgumentError("invalid RDF row $(row_i + 1)"))
        distance = tryparse(Float64, fields[1])
        value = tryparse(Float64, fields[2])
        isnothing(distance) && throw(ArgumentError("invalid RDF distance on row $(row_i + 1)"))
        isnothing(value) && throw(ArgumentError("invalid RDF value on row $(row_i + 1)"))
        isfinite(distance) && isfinite(value) && value >= 0 ||
            throw(ArgumentError("invalid RDF data on row $(row_i + 1)"))
        (; distance_angstrom=distance, rdf=value)
    end
    length(rows) >= 2 || throw(ArgumentError("RDF table needs at least two rows"))
    distances = getfield.(rows, :distance_angstrom)
    spacing = distances[2] - distances[1]
    spacing > 0 && all(isapprox.(diff(distances), spacing; atol=1e-10, rtol=0)) ||
        throw(ArgumentError("RDF distances must form a uniform increasing grid"))
    isapprox(first(distances), spacing / 2; atol=1e-10, rtol=0) ||
        throw(ArgumentError("RDF first center must be half a bin width"))
    return rows
end

"""The RDF bin edges (Å, float type `T`) of a table whose rows are the bin centres."""
rdf_bin_edges(rows, ::Type{T}) where {T} =
    T.(range(0, step=rows[2].distance_angstrom - rows[1].distance_angstrom,
             length=length(rows) + 1)) .* u"Å"

const RDF_REGION_WEIGHTS = (first_shell=0.6, second_shell=0.3, tail=0.1)
const RDF_SHELL_BOUNDARIES = (
    hh=(2.975, 5.275),
    ho=(2.475, 4.475),
    oo=(3.425, 5.475),
)

function rdf_region(name, distance)
    first_minimum, second_minimum = getproperty(RDF_SHELL_BOUNDARIES, name)
    distance <= first_minimum && return :first_shell
    distance <= second_minimum && return :second_shell
    return :tail
end

"""Per-bin RDF weights: each shell's region weight, shared equally by its bins."""
function rdf_target_weights(name, rows)
    regions = rdf_region.(Ref(name), getfield.(rows, :distance_angstrom))
    all(region -> region in regions, keys(RDF_REGION_WEIGHTS)) ||
        throw(ArgumentError("RDF $(name) must contain bins in every weighted region"))
    return [getproperty(RDF_REGION_WEIGHTS, region) / count(==(region), regions)
            for region in regions]
end

"""Return unique intermolecular atom pairs for two chemical elements."""
function intermolecular_pairs(system, element_a, element_b)
    group_a = findall(data -> data.element == element_a, system.atoms_data)
    group_b = findall(data -> data.element == element_b, system.atoms_data)
    same_group = element_a == element_b
    return [
        (i, j) for i in group_a for j in group_b
        if (!same_group || i < j) &&
           system.atoms_data[i].res_number != system.atoms_data[j].res_number
    ]
end

"""
The number of waters of a box of HOH residues, after checking its degrees of freedom: three
atoms per water, or four with one virtual site each (a 4-site model; Molly leaves virtual
sites out of the degrees of freedom).
"""
function water_molecule_count(system; rigid_water)
    atoms_data = system.atoms_data
    all(==("HOH"), getfield.(atoms_data, :res_name)) ||
        throw(ArgumentError("the water-temperature experiment requires HOH residues"))
    n_waters = length(unique(getfield.(atoms_data, :res_number)))
    n_sites = length(system.virtual_sites)
    n_sites in (0, n_waters) && length(system) == 3n_waters + n_sites ||
        throw(ArgumentError("the water-temperature experiment requires three atoms per " *
                            "water, or four with one virtual site each"))
    expected_df = (rigid_water ? 6 : 9) * n_waters - 3
    system.df == expected_df || throw(ArgumentError(
        "water has $(system.df) degrees of freedom; expected $expected_df"))
    return n_waters
end

"""
    load_tip3pfb_reference(path)

The experimental table TIP3P-FB was fitted to (`artifacts/water_tip3pfb_reference.csv`):
Supporting Table 2 of Wang, Martinez & Pande, J. Phys. Chem. Lett. 5, 1885 (2014),
transcribed verbatim (the PDF's text layer, every row then checked against the page image),
the authors' IAPWS-95 values (Wagner & Pruß, J. Phys. Chem. Ref. Data 31, 387, 2002) with
the quantum and nonideality corrections of Horn et al., J. Chem. Phys. 120, 9665 (2004).
Rows: liquid at 1 atm from 249.15 to 373.15 K (every 4 K, and 298.15 K), along the
saturation line from 380 to 450 K (every 10 K, 1.3–9.2 atm) and at 298.15 K from 1 to 9 kbar
(no ΔH_vap). One named tuple per row, in the table's order: `temperature_k`, `pressure_bar`
(1 atm = 1.01325 bar), `label` (the table's temperature and pressure, e.g.
`"298.15K_1.0atm"`), `density_kg_per_m3`, `hvap_kj_per_mol` (`nothing` where the table has
none), `hvap_quantum_kj_per_mol`, `hvap_nonideality_kj_per_mol`,
`thermal_expansion_1e4_per_k` (10⁻⁴ K⁻¹), `compressibility_1e6_per_bar` (10⁻⁶ bar⁻¹),
`heat_capacity_cal_per_mol_k`, `heat_capacity_quantum_cal_per_mol_k` and `dielectric`.
The corrections are the table's: a classical model's value plus its correction is compared
with experiment (the convention of Horn et al.).
"""
function load_tip3pfb_reference(path)
    header, rows = read_csv_table(path)
    column(name) = table_column(header, name, path)
    value(row, name) = table_value(row, column(name), path)
    optional(row, name) = isempty(row[column(name)]) ? nothing : value(row, name)
    bar_per_unit = Dict("atm" => 1.01325, "kbar" => 1000.0)
    return map(rows) do row
        unit = row[column("pressure_unit")]
        haskey(bar_per_unit, unit) ||
            throw(ArgumentError("unknown pressure unit $(repr(unit)) in $path"))
        hvap = optional(row, "hvap_kj_per_mol")
        corrections = (optional(row, "hvap_quantum_correction_kj_per_mol"),
                       optional(row, "hvap_nonideality_correction_kj_per_mol"))
        (isnothing(hvap) ? all(isnothing, corrections) : !any(isnothing, corrections)) ||
            throw(ArgumentError("a row of $path has ΔH_vap without both corrections, or " *
                                "corrections without ΔH_vap"))
        (temperature_k=value(row, "temperature_k"),
         pressure_bar=value(row, "pressure") * bar_per_unit[unit],
         label="$(row[column("temperature_k")])K_$(row[column("pressure")])$(unit)",
         density_kg_per_m3=value(row, "density_kg_per_m3"),
         hvap_kj_per_mol=hvap,
         hvap_quantum_kj_per_mol=corrections[1],
         hvap_nonideality_kj_per_mol=corrections[2],
         thermal_expansion_1e4_per_k=value(row, "thermal_expansion_1e-4_per_k"),
         compressibility_1e6_per_bar=value(row, "compressibility_1e-6_per_bar"),
         heat_capacity_cal_per_mol_k=value(row, "heat_capacity_cal_per_mol_k"),
         heat_capacity_quantum_cal_per_mol_k=
             value(row, "heat_capacity_quantum_correction_cal_per_mol_k"),
         dielectric=value(row, "dielectric"))
    end
end

"""
    tip3pfb_path_derivatives(row, pressure_slope)

The temperature derivatives of a [`load_tip3pfb_reference`](@ref) `row` along a path whose
pressure changes by `pressure_slope` bar/K (a ladder state on the saturation line between
neighbours at other pressures): `thermal_expansion_1e4_per_k`, −d ln ρ/dT = α − κ_T·dP/dT
(10⁻⁴ K⁻¹), and `heat_capacity_cal_per_mol_k`, dH/dT = C_p + V(1 − Tα)·dP/dT (cal/mol/K, with
V = M/ρ), of the classical model: C_p is the table's minus its quantum correction. At
constant pressure they are the table's α and corrected C_p.
"""
function tip3pfb_path_derivatives(row, pressure_slope)
    α = row.thermal_expansion_1e4_per_k * 1e-4                    # K⁻¹
    κ = row.compressibility_1e6_per_bar * 1e-6                    # bar⁻¹
    molar_volume = 0.01801528 / row.density_kg_per_m3             # m³/mol
    enthalpy_slope = molar_volume * (1 - row.temperature_k * α) * pressure_slope * 1e5 / 4.184
    return (thermal_expansion_1e4_per_k=(α - κ * pressure_slope) * 1e4,
            heat_capacity_cal_per_mol_k=row.heat_capacity_cal_per_mol_k -
                row.heat_capacity_quantum_cal_per_mol_k + enthalpy_slope)
end
