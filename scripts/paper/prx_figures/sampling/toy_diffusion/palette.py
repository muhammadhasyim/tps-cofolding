"""Colors shared with the manuscript's existing vector figures.

Method colors are the exact RGB values in fig_overview.pdf / fig_agnostic.pdf.
The blue ramp is used in fig_tempering.pdf; reweighting blue is from
fig_composite.pdf. Unbiased TPS stays neutral: it is not independent generation.
"""
from matplotlib.colors import to_rgb

TPS = '#444444'
OPES = '#5b2a86'
COMPOSITE = '#b57a00'
BLUE = '#2f6f9f'
REWEIGHT = '#1f5c7a'
INDEPENDENT = '#1f9d63'
BLUE_RAMP = ['#9ecae1', '#4292c6', '#08519c', '#08306b']


def tint(color, strength=.25):
    """Mix a palette color with white, keeping old states legible."""
    return tuple(1-strength*(1-x) for x in to_rgb(color))
