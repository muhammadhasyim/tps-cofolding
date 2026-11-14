"""Drag one molecular system along a model string and record the physical energy it traverses.

At each point of a string in the plane of two collective variables (CVs) the two CVs are held at the string's values
by Lagrange multipliers (augmented Lagrangian) while a force field is minimized over all other degrees of freedom.
Each point starts from the structure of the previous one, so the system follows one continuous branch of constrained
minima; the path is walked out and back to expose branches that end (hysteresis). See ``minimizer``, ``drag``,
``backends``, ``systems`` and ``report``.
"""
