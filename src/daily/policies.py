"""Risky-share policies as piecewise-linear functions of the multiple M = assets / annual budget."""
import numpy as np

GRID = np.r_[0.0, np.arange(1, 201, 0.5)]


def static(s):
    return np.array([0.0, 1e9]), np.array([s, s])


def cppi(floor, mult, cap=1.0):
    """risky share = clip(mult * (1 - floor / M), 0, cap): only the cushion above `floor`x is levered."""
    x = GRID[1:]
    y = np.clip(mult * (1 - floor / x), 0, cap)
    return np.r_[0.0, x], np.r_[0.0, y]


def switch_down(x_switch, low=1.0, high=0.0):
    """share=low below x_switch, high above (use with ratchet=True for a one-way switch)."""
    return np.array([0.0, x_switch - 1e-6, x_switch, 1e9]), np.array([low, low, high, high])
