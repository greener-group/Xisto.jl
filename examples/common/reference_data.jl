# Loaders of the experimental reference tables in `artifacts/` shared by the examples. The
#   tables come from the NIST Chemistry WebBook fluid tables (water) and the literature.
#   Each loader returns one row per requested temperature (or composition), in the
#   requested order, and throws an `ArgumentError` that names the table when a column,
#   temperature or composition is missing.

"""Header and rows (string fields) of a CSV table with a header line."""
function read_csv_table(path)
    lines = filter(!isempty ∘ strip, readlines(path))
    isempty(lines) && throw(ArgumentError("empty table: $path"))
    header = String.(strip.(split(first(lines), ',')))
    rows = map(enumerate(lines[2:end])) do (row_i, line)
        fields = String.(strip.(split(line, ',')))
        length(fields) == length(header) ||
            throw(ArgumentError("invalid row $(row_i + 1) in $path"))
        fields
    end
    return header, rows
end

"""Index of the column `name` of `header`."""
function table_column(header, name, path)
    i = findfirst(==(name), header)
    isnothing(i) && throw(ArgumentError("$path has no column $(repr(name))"))
    return i
end

"""Field `i` of `row` as a finite `Float64`."""
function table_value(row, i, path)
    value = tryparse(Float64, row[i])
    !isnothing(value) && isfinite(value) ||
        throw(ArgumentError("invalid value $(repr(row[i])) in $path"))
    return value
end

"""A temperature field in °C that must be a whole number of degrees."""
function table_temperature(row, i, path)
    value = table_value(row, i, path)
    isinteger(value) ||
        throw(ArgumentError("temperature $(row[i]) °C in $path is not a whole degree"))
    return Int(value)
end

"""
The requested `temperatures` (°C) of a NIST-format isobar table, liquid at 1 bar: a
`Dict` from temperature to the values of `columns` (column name => field name).
"""
function isobar_rows(path; temperatures, columns)
    header, rows = read_csv_table(path)
    temperature_i, pressure_i, phase_i = map(
        name -> table_column(header, name, path),
        ("Temperature (C)", "Pressure (bar)", "Phase"))
    value_columns = [table_column(header, first(column), path) for column in columns]
    found = Dict{Int,NamedTuple}()
    for row in rows
        temperature = table_temperature(row, temperature_i, path)
        isapprox(table_value(row, pressure_i, path), 1.0; atol=1e-8, rtol=0) &&
            row[phase_i] == "liquid" ||
            throw(ArgumentError("row at $temperature °C of $path is not liquid at 1 bar"))
        haskey(found, temperature) &&
            throw(ArgumentError("duplicate temperature $temperature °C in $path"))
        found[temperature] = NamedTuple{map(last, columns)}(
            map(i -> table_value(row, i, path), value_columns))
    end
    missing = setdiff(temperatures, keys(found))
    isempty(missing) || throw(ArgumentError("$path has no rows at $missing °C"))
    return found
end

"""
Liquid enthalpies at 1 bar from a NIST-format isobar table, referenced to the lowest of
`temperatures`.
"""
function load_enthalpy_targets(path; temperatures)
    rows = isobar_rows(path; temperatures, columns=("Enthalpy (kJ/mol)" => :enthalpy,))
    reference = rows[minimum(temperatures)].enthalpy
    return [(temperature_c=c, enthalpy_kjmol=rows[c].enthalpy,
             delta_enthalpy_kjmol=rows[c].enthalpy - reference)
            for c in temperatures]
end

"""
Density (kg/L), enthalpy (kJ/mol, also relative to the lowest of `temperatures`) and
isothermal compressibility of the liquid at 1 bar from a NIST-format isobar table. The
table has no κ_T, so it comes from the adiabatic compressibility of the sound speed:
κ_T = (C_p/C_v)/(ρc²), in GPa⁻¹.
"""
function load_isobar_table(path; temperatures)
    rows = isobar_rows(path; temperatures, columns=(
        "Density (g/ml)" => :density, "Enthalpy (kJ/mol)" => :enthalpy,
        "Cp (J/mol*K)" => :cp, "Cv (J/mol*K)" => :cv, "Sound Spd. (m/s)" => :sound_speed))
    reference = rows[minimum(temperatures)].enthalpy
    return map(temperatures) do c
        r = rows[c]
        density = r.density * u"g/mL"
        compressibility = (r.cp / r.cv) / (density * (r.sound_speed * u"m/s")^2)
        (temperature_c=c, density_kgl=r.density, enthalpy_kjmol=r.enthalpy,
         delta_enthalpy_kjmol=r.enthalpy - reference,
         compressibility_per_gpa=ustrip(u"GPa^-1", compressibility))
    end
end

"""
Liquid and vapour densities (g/mL) on the saturation line at `temperature` (°C) from a
NIST-format saturation table.
"""
function load_saturation_densities(path; temperature)
    header, rows = read_csv_table(path)
    temperature_i, liquid_i, vapour_i = map(
        name -> table_column(header, name, path),
        ("Temperature (C)", "Density l (g/ml)", "Density v (g/ml)"))
    matches = filter(row -> table_temperature(row, temperature_i, path) == temperature, rows)
    length(matches) == 1 || throw(ArgumentError(
        "$path has $(length(matches)) rows at $temperature °C; expected one"))
    row = only(matches)
    return (temperature_c=temperature, liquid_density_gml=table_value(row, liquid_i, path),
            vapour_density_gml=table_value(row, vapour_i, path))
end

"""
    load_isotherm_densities(path; temperature, pressures)

Liquid densities (g/mL) at `temperature` (°C) and each of `pressures` (bar), in that order,
from a NIST-format isotherm table (the isobar tables' columns).
`artifacts/water_isotherm_25C.csv` is the NIST Chemistry WebBook fluid isotherm of water
(NIST SRD 69; water from the IAPWS-95 formulation) at 25 °C and 1, 250, 500, 750 and
1000 bar, retrieved 2026-11-04.
"""
function load_isotherm_densities(path; temperature, pressures)
    header, rows = read_csv_table(path)
    temperature_i, pressure_i, density_i, phase_i = map(
        name -> table_column(header, name, path),
        ("Temperature (C)", "Pressure (bar)", "Density (g/ml)", "Phase"))
    return map(pressures) do pressure
        matches = filter(rows) do row
            table_temperature(row, temperature_i, path) == temperature &&
                isapprox(table_value(row, pressure_i, path), pressure; atol=1e-8, rtol=0)
        end
        length(matches) == 1 || throw(ArgumentError(
            "$path has $(length(matches)) rows at $temperature °C and $pressure bar; " *
            "expected one"))
        row = only(matches)
        row[phase_i] == "liquid" || throw(ArgumentError(
            "row at $temperature °C and $pressure bar of $path is not liquid"))
        (temperature_c=temperature, pressure_bar=pressure,
         density_gml=table_value(row, density_i, path))
    end
end

"""Load dielectric targets whose temperatures exactly overlap the temperature `ladder`."""
function load_dielectric_targets(path; temperatures, ladder)
    rows = Dict{Float64,Float64}()
    for (line_i, raw_line) in enumerate(eachline(path))
        fields = strip.(split(raw_line, ','))
        length(fields) == 2 || throw(ArgumentError("invalid dielectric row $line_i"))
        temperature = tryparse(Float64, fields[1])
        dielectric = tryparse(Float64, fields[2])
        isnothing(temperature) &&
            throw(ArgumentError("invalid dielectric temperature on row $line_i"))
        isnothing(dielectric) &&
            throw(ArgumentError("invalid dielectric value on row $line_i"))
        isfinite(temperature) ||
            throw(ArgumentError("non-finite dielectric temperature on row $line_i"))
        isfinite(dielectric) && dielectric > 0 ||
            throw(ArgumentError("invalid dielectric value on row $line_i"))
        haskey(rows, temperature) &&
            throw(ArgumentError("duplicate dielectric temperature $temperature"))
        rows[temperature] = dielectric
    end
    missing = filter(temperature -> !haskey(rows, Float64(temperature)), temperatures)
    isempty(missing) ||
        throw(ArgumentError("dielectric table is missing temperatures $missing"))
    all(temperature -> temperature in ladder, temperatures) ||
        throw(ArgumentError("dielectric targets must lie on the temperature ladder"))
    return [(temperature_c=temperature, dielectric=rows[Float64(temperature)])
            for temperature in temperatures]
end

"""The experimental hydration free energy (kJ/mol) of `solute` from the FreeSolv table."""
function load_hydration_free_energy(path; solute)
    header, rows = read_csv_table(path)
    solute_i, temperature_i, value_i, uncertainty_i = map(
        name -> table_column(header, name, path),
        ("Solute", "Temperature (C)", "Hydration free energy (kJ/mol)",
         "Uncertainty (kJ/mol)"))
    matches = filter(row -> row[solute_i] == solute, rows)
    length(matches) == 1 || throw(ArgumentError(
        "$path has $(length(matches)) rows for $(repr(solute)); expected one"))
    row = only(matches)
    return (solute=solute, temperature_c=table_temperature(row, temperature_i, path),
            free_energy_kjmol=table_value(row, value_i, path),
            uncertainty_kjmol=table_value(row, uncertainty_i, path))
end
