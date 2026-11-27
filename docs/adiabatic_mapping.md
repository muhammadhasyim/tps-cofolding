# Adiabatic mapping and force fields

A string of the model is a path between two states of its landscape on a plane of two collective variables.
Adiabatic mapping asks what a physical energy makes of that route: one molecular system is carried along the
string, and at every string point the collective variables are held at the point's values while the energy is
minimized over all other degrees of freedom. The profile of the constrained minimum energy along the string, and
the forces that hold the system on it, are then set against the model's landscape.

## The method

`tps_cofolding.adiabatic_mapping.minimizer.constrained_minimize` finds the minimum of an energy `U(x)` with
collective variables `s_i(x)` held at targets `s_i*` by the augmented Lagrangian. Each outer iteration minimizes

    L(x) = U(x) - sum_i lam_i (s_i(x) - s_i*) + (k / 2) sum_i (s_i(x) - s_i*)^2

with L-BFGS-B and updates the multipliers, `lam_i <- lam_i - k (s_i(x) - s_i*)`. At convergence
`grad U = sum_i lam_i grad s_i`, and `lam_i = dE*/ds_i*` is the force that holds the system at the point.

`adiabatic_mapping.drag.drag_structure` walks the string from its first point to its last and back, each point
starting from the structure of the previous one, so the system follows one continuous branch of constrained
minima; where a branch ends the two legs differ. A refinement sweep then re-minimizes every point from the
lower-energy neighbour and removes most of that dependence on direction. The work of the holding forces along the
string (`report.work`) accounts for the change of energy along a single branch.

| Module | What it does |
|---|---|
| `minimizer` | the augmented-Lagrangian minimizer (flat coordinates, any energy and CV callables) |
| `drag` | `drag_structure`: the walk out and back and the refinement sweep; `subsample` of a string |
| `relax` | `relax_structure`: the same minimization started from the model's own structures at marked points, with no dragging between points |
| `exact_band` | a score that takes discrete levels (the exact SuCOS score of the Runs N' Poses complexes) held within a band, by a sequential linear program with a trust region |
| `cvs` | collective variables as differentiable functions of the model's heavy atoms (Å) with their Jacobians: `distance`, `make_cvs` |
| `structure_checks` | `Geometry`: chirality, bond lengths, contacts and the distance to model structures of every dragged structure |
| `report` | profiles relative to the first point, medians over starts, the configurational temperature |
| `discrepancy` | dragged structures against the model's own structures at the same points |

Energies are in kcal/mol and lengths in Å throughout.

## The energies

`tps_cofolding.forcefields` builds an energy function on one model structure (mmCIF written by the package). Both
kinds expose `x0` (every atom of the physical system, hydrogens included), `heavy` (where each heavy atom of the
model is in `x0`) and `energy_grad(x) -> (kcal/mol, kcal/mol/Å)`:

| Energy | Class | What it is | Needs |
|---|---|---|---|
| AMBER | `forcefields.energy.AmberEnergy` | ff14SB for proteins, OL3 for RNA, GAFF 2.11 with AM1-BCC charges for ligands, TIP3P ion parameters, in OBC2 implicit solvent (or vacuum), through OpenMM | the `forcefields` extra, and AmberTools (`antechamber`, `sqm`) from conda-forge for ligand charges not in the parameter cache |
| AMARO | `forcefields.amaro.AmaroEnergy` | the machine-learned coarse-grained potential of proteins, on the polypeptide's heavy atoms; other atoms feel no force | the `amaro` extra and the AMARO weights (`TPS_AMARO_CKPT`; CC BY-NC-ND 4.0, not shipped) |

`forcefields.build.build_system` turns a model structure into an OpenMM system: hydrogens added, termini repaired,
ligand parameters from the cache or from one AM1-BCC calculation, and a check that every atom has parameters.
`forcefields.energy.energy_function("amber" | "amaro", structure, coords)` builds either kind.

## Example: chignolin along its first string points

The test `tests/adiabatic_mapping/test_chignolin_amber_drag.py` drags chignolin on its two hydrogen-bond distances
in ff14SB/OBC2 on the CPU:

```python
import numpy as np

from tps_cofolding.adiabatic_mapping import cvs as CV
from tps_cofolding.adiabatic_mapping.drag import drag_structure
from tps_cofolding.adiabatic_mapping.structure_checks import Geometry
from tps_cofolding.forcefields.energy import AmberEnergy
from tps_cofolding.forcefields.structure import read_heavy_atoms

cif = "tests/forcefields/reference/chignolin_S1.cif"           # a model structure of the native state
atoms, xh0 = read_heavy_atoms(cif)                             # heavy atoms in the model's order, Å
ix = {(a[0], a[2]): i for i, a in enumerate(atoms)}            # (residue number, atom name) -> index
cv = CV.make_cvs([CV.distance(ix[(3, "N")], ix[(7, "O")]),     # Asp3 N - Gly7 O
                  CV.distance(ix[(3, "N")], ix[(8, "O")])])    # Asp3 N - Thr8 O
energy = AmberEnergy(cif, xh0, ligand=None, platform="CPU")
path = np.array([[6.36, 2.76], [6.37, 2.85], [6.38, 2.94]])    # string points, Å
result = drag_structure(energy, cv, path, xh0, observe=Geometry(atoms, xh0, [], cv), sweeps=1)
result["u"], result["lam"], result["converged"]                 # energy, holding forces, per record
```

## The paper's systems

The seventeen systems of the paper (chignolin, Src, MAP2K1, p38α with its ligands, the EF-Tu inputs and the Runs
N' Poses complexes), with their collective variables, strings, starting structures and force-field options, are in
`reproduce/paper_analysis/tps_cofolding_paper/adiabatic_mapping`:

```bash
export PYTHONPATH=$PWD/reproduce/paper_analysis
python -m tps_cofolding_paper.adiabatic_mapping.run chignolin amber --replicates 8 --platform CPU
python -m tps_cofolding_paper.adiabatic_mapping.report chignolin amber
```

They read the landscape documents and structures written by `python -m tps_cofolding_paper.landscapes analyze`
and `python -m tps_cofolding_paper.structures` (or fetched with `tps-cofolding fetch --for adiabatic_mapping`),
and the extra parameters of the EF-Tu systems in `reproduce/inputs/forcefields/eftu/`.
