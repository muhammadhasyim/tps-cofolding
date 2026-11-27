"""Generators of the run definitions under ``reproduce/campaigns``.

Each module writes one group of campaign files from the survey campaigns in ``templates/`` and the tables in
``reproduce/inputs/tables``; later groups are cloned from earlier ones, so they run in this order:

    matrix         15 single-replica cells of the five Boltz-2 targets (independent generation, OPES MetaD, OPES
                   Explore; p38alpha's OPES cells with the occupancy freeze off)
    tilt           10 composite cells of the same targets, on tilt ladders
    cryptic_swing  5 EF-Tu cells biased on the domain swing
    p38_two_site   15 p38alpha cells of the two-site study
    eftu_inputs    25 EF-Tu cells, five input conditions
    runs_n_poses   3 Runs N' Poses cells on the exact SuCOS
    activation     2 cells on active-like Src and DFG-out p38alpha

    python -m reproduce.generators --out <folder>      # all 75 files into <folder>/<case>/

Written into ``reproduce/campaigns`` the files are byte-identical to the released ones
(``tests/reproduce/test_generators.py``). Headers name the scripts of the working repository that first wrote
the files, so that the regenerated files equal the released ones.
"""
