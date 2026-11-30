# Taproom β-cyclodextrin definitions

These are verbatim copies from Taproom (slochower/host-guest-benchmarks), commit
`06fe6e8ff316e2574f66dd8c849fda29c6868ca2` (2023-08-07), path `taproom/systems/bcd/`. Taproom is
MIT licensed; see `LICENSE`. It is the host–guest set that Setiadi et al. 2024 (SRC-0021)
use, through OpenFF-Evaluator and pAPRika.

- `host-p.yaml`, `host-s.yaml`: the β-CD APR setup for the guest's primary (`-p`) and
  secondary (`-s`) binding pose. Each file contains:
  - the Boresch-style static restraints between the host and the dummy atoms;
  - the conformational restraints;
  - the APR windows (attach 15, pull 46, release 15; pull to 24 Å).
- `cpe/guest.yaml`: the cyclopentanol guest restraints: the attach and pull restraints, and
  the wall restraints that keep it near the cavity.
- `cpe/measurement.yaml`: the ITC binding free energy, ΔG = −12.76 ± 0.04 kJ/mol at 298.15 K
  (Rekharsky 1997, doi:10.1021/jp962715n, Table 2).
- `README.md`: Taproom's list of β-CD guests.

The structures (`bcd.pdb`, `bcd.mol2`, `bcd.sdf`, `MGO.mol2`, and `cpe/b-cpe-{p,s}.pdb`,
`cpe/cpe.{mol2,sdf}`) are in `$XISTO_INPUT_DIR/structures/taproom_bcd/`. They are kept
local and untracked, like every structure.

## Host conformational restraints

There are 14 dihedral restraints, two per glycosidic link (residue n → n+1, cyclic). Each
has a force constant of 6 kcal mol⁻¹ rad⁻² (25.1 kJ mol⁻¹ rad⁻²), harmonic in the angle:

| dihedral (Taproom MGO names) | target |
|---|---|
| φ: O5(n)–C1(n)–O1(n)–C4(n+1) | 108.7° |
| ψ: C1(n)–O1(n)–C4(n+1)–C5(n+1) | −112.5° |

- O1 is the glycosidic oxygen. These are the dihedrals that the cyclodextrin example finds
  from the bond graph:
  - φ = ring O5, anomeric C1, glycosidic O, C4′;
  - ψ = C1, glycosidic O, C4′, C5′.
- The targets are the values in Taproom's own symmetric host structure. Measured on
  `bcd.pdb` and both complexes: φ = 109° and ψ = −112/−113° on every link.

For comparison, Garnet geometries measured on 2026-11-13 by the pose-equilibration runs:

| host | φ | ψ |
|---|---|---|
| `cyclodextrin_garnet.pdb` (the example's source host) | −177 to 150°, asymmetric | 73 to −150° |
| Garnet NPT, moderate host (seed 1, 40–50 ns) | mostly 50–105° (one link 144°) | −87 to 170° (mostly −110 to −170°) |
| Garnet NPT, collapsed host (seed 2, 40–50 ns) | 54–121° (one link 173°) | about −80 to −90° on several links, otherwise −110 to −176° |
