# Third-party material

`tps-cofolding` is released under the MIT licence (`LICENSE`). Some files are ports of, or carry data from, work by
others. Those files keep the terms of their source, listed here, and each of them names its terms in an SPDX line
and a notice at its top. The licence texts are in `LICENSES/`.

## Code ported into this package

| Files | Source | Licence | What this repository does |
|---|---|---|---|
| `src/tps_cofolding/cvs/sucos/rdkit_exact/o3a_crippen.py`, `shape_protrude.py`, `featmap.py`, `mol_prep.py`, `_triton_protrude.py`, and the RDKit parts of `canonical_frame.py`, `pubchem_shape.py`, and `_numba_kernels.py` | RDKit (`Code/GraphMol/MolAlign`, `Code/Numerics/Alignment`, `Code/GraphMol/MolTransforms`, `Code/Geometry`, `rdShapeHelpers`, `rdkit/Chem/FeatMaps`, the `External/pubchem_shape` wrapper), Copyright (c) 2006-2015, Rational Discovery LLC, Greg Landrum, and Julie Penzotti and others | BSD-3-Clause | Line-by-line Python, Numba, and Triton ports that give RDKit's numbers without RDKit. RDKit's copyright notice is in each file; the notice and licence are in `LICENSES/RDKit-BSD-3-Clause.txt` |
| `src/tps_cofolding/cvs/sucos/rdkit_exact/canonical_frame.py` | Eigen 3.4.0, `SelfAdjointEigenSolver<Matrix3d>` | MPL-2.0 | Python port of the solver. The whole file is distributed under MPL-2.0 (`LICENSES/MPL-2.0.txt`), with the RDKit notice for its RDKit parts; the rest of the package is not affected |
| `src/tps_cofolding/cvs/sucos/rdkit_exact/pubchem_shape.py`, `_numba_kernels.py` | pubchem-align3d (https://github.com/ncbi/pubchem-align3d), written by the PubChem team of the National Center for Biotechnology Information, as vendored in RDKit `External/pubchem_shape` | United States Government Work, public domain; its notice asks that the authors be cited in any work or product based on it | Python and Numba ports. The authors are cited in the files, here (below) and in `CITATION.cff` |
| `src/tps_cofolding/cvs/sucos/rdkit_exact/oracle.py`, `sucos_paper.py` | Runs N' Poses, `similarity_scoring.py` (`align_molecules_crippen`, `align_molecules`, `get_feature_map_score`, `get_sucos_score`), Copyright 2024 Schwede Lab | Apache-2.0 | `oracle.py` keeps the scoring calls; `sucos_paper.py` composes the same score from the RDKit-free ports. Each file carries the Apache notice and a statement of its changes; licence in `LICENSES/Apache-2.0.txt` |
| `src/tps_cofolding/io/allatom/ccd_templates.py` | Protenix, `protenix/data/core/ccd.py`, Copyright 2024 ByteDance and/or its affiliates | Apache-2.0 | Adapted to keep hydrogens; the file carries the Apache notice and a statement of its changes |
| `src/tps_cofolding/enhanced/opes/bias.py`, `serialization.py` | The OPES method (Invernizzi & Parrinello, J. Phys. Chem. Lett. 11, 2731 (2020); Invernizzi, Piaggi & Parrinello, Phys. Rev. X 10, 041034 (2020); Invernizzi & Parrinello, J. Chem. Theory Comput. 18, 3988 (2022)) as implemented in PLUMED 2, `src/opes/OPESmetad.cpp` (Michele Invernizzi; PLUMED is LGPL-3.0) | MIT | An independent PyTorch implementation of the published method, written to give the numbers of PLUMED's `OPES_METAD` and checked against stored PLUMED outputs (`tests/parity/`); it reads and writes PLUMED's OPES state-file format. No PLUMED code is copied. PLUMED and the OPES papers are credited here and in the files |

The OPES method and PLUMED: G. A. Tribello, M. Bonomi, D. Branduardi, C. Camilloni and G. Bussi, PLUMED 2: New
feathers for an old bird, Comput. Phys. Commun. 185, 604 (2014); The PLUMED consortium, Promoting transparency and
reproducibility in enhanced molecular simulations, Nat. Methods 16, 670 (2019).

pubchem-align3d: the authors ask to be cited. Cite the repository, https://github.com/ncbi/pubchem-align3d
(National Center for Biotechnology Information, PubChem), and the description of PubChem's three-dimensional shape
overlay: E. E. Bolton et al., PubChem3D: a new resource for scientists, J. Cheminform. 3, 32 (2011),
doi:10.1186/1758-2946-3-32.

## Data in this repository

| Files | Source | Licence or terms |
|---|---|---|
| `reproduce/inputs/msa/*/A.a3m`, `reproduce/inputs/msa/chignolin/chignolin_0.csv` | Alignments returned by the ColabFold MSA server, from UniRef30/UniRef100, ColabFoldDB and the BFD/MGnify environmental sequences | ColabFold databases: CC BY 4.0; UniProt (UniRef): CC BY 4.0. Attribution here and in `README.md` |
| `reproduce/inputs/forcefields/eftu/*.xml`, `ligand_ff_cache.json` | Built with AmberTools from its `dat/leap` parameter files (parm10, ff14SB, GAFF 2.11, `terminal_monophosphate.lib`) and OpenMM's amber14 files (`build_eftu_parameters.py` writes them; `parameter_provenance.json` records the inputs) | AmberTools states that its `dat/leap` parameter files are in the public domain; the derived files are released here under MIT |
| `tests/analysis/reference/structures/*.cif` | mmCIF files written by this package from model structures and reference coordinates; reference coordinates of deposited structures derive from Protein Data Bank entries | PDB entries: CC0 1.0; the rest MIT |
| `tests/parity/golden/` | The bias that live PLUMED 2 runs of four OPES scenarios returned on a grid, beside the state the torch implementation wrote in the same session | Program outputs; PLUMED is credited above |

## Data that the reproduction fetches and this repository does not ship

| What | Source | Licence or terms |
|---|---|---|
| Crystal structures and references built from them (`reproduce/data/`, fetched) | Protein Data Bank (RCSB file server), and the public dataset of this project | PDB entries: CC0 1.0 |
| Runs N' Poses neighbour tables of 8A3A, 8C3U and 8CJG | Cut out of `all_similarity_scores.parquet` of Zenodo record 10.5281/zenodo.14794785 by `tps-cofolding fetch` | The record is CC BY 4.0 and also attaches the AlphaFold 3 Output Terms of Use, so the tables are fetched from the record, not redistributed here |

## Software and weights that are installed or downloaded, not shipped

| What | Licence | Note |
|---|---|---|
| Boltz-2 code and weights (`boltz==2.2.1`) | MIT | the `boltz2` extra; the weights are downloaded by Boltz or by `tps-cofolding fetch` |
| AMARO v1.0 weights (`amaro_v1.0.ckpt`, Hugging Face `compsciencelab/AMARO`) | CC BY-NC-ND 4.0 (model card) | Non-commercial use. Never shipped; `tps-cofolding fetch` downloads them from the authors' repository only with `--accept-licence`. Needed only for the AMARO energies and the Runs N' Poses campaigns. The AMARO bead-type table in `src/tps_cofolding/cvs/energy.py` follows the AMARO repository, which states no licence |
| torchmd-net | MIT | the `amaro` extra |
| OpenMM (MIT and LGPL-3.0), openmmforcefields (MIT), OpenFF Toolkit (MIT), RDKit (BSD-3-Clause), gemmi (MPL-2.0), biotite (BSD-3-Clause), numba (BSD-2-Clause), AmberTools (GPL-3.0 and others, from conda-forge) | as stated | the `forcefields` and `structures` extras |
| huggingface_hub (Apache-2.0), pyarrow (Apache-2.0) | as stated | the `fetch` extra |
