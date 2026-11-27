"""Adiabatic mapping as run for the paper: the systems, and the drivers that ran them.

``systems``       the table of systems; chignolin; strings and starting structures
``mek1``, ``src``, ``p38``, ``p38_ligands``, ``eftu_apo``, ``eftu_nucleotides``, ``eftu_complexes``,
``runs_n_poses``  one module per protein, with its collective variables and force-field options
``run``           drag a system out and back from several starts:   python -m tps_cofolding_paper.adiabatic_mapping.run <system> <amber|amaro>
``run_exact``     the same with the exact score held in a band (Runs N' Poses complexes)
``direct_relax``  relax the model's own structures at the states of a string
``report``, ``discrepancy``, ``overview``, ``tconf``, ``validate_p38``   numbers from finished runs

The methods are in :mod:`tps_cofolding.adiabatic_mapping` and :mod:`tps_cofolding.forcefields`.

What the systems read below the folder of landscapes, and the command that writes it:

``<name>.json``, ``<name>_surface.npz``                    ``python -m tps_cofolding_paper.landscapes analyze``
``structures/<name>_<mark>.cif``, ``<name>_structures.json``  ``python -m tps_cofolding_paper.structures``
``chignolin_mis.json``, ``structures/chignolin_M.cif``     ``python -m tps_cofolding_paper.chignolin_misfold features mark``

What the EF-Tu systems with a ligand read below the folder of the EF-Tu planes, and the command that writes it:

``cells/<input>__<method>.npz``                            ``python -m tps_cofolding_paper.eftu cache``
``<plane>.json``, ``<plane>_surface.npz``                  ``python -m tps_cofolding_paper.eftu analyze``
``structures/<plane>_<mark>.cif``, ``<plane>_structures.json``,
``<plane>_route.json``                                     ``python -m tps_cofolding_paper.eftu structures``
"""
