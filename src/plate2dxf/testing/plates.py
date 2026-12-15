"""Synthetic plate shapes in mm (frame W) for the coverage planner (Phase 8c)."""

from __future__ import annotations

import numpy as np


def circle(cx: float, cy: float, d: float, n: int = 64) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[cx + d / 2 * np.cos(t), cy + d / 2 * np.sin(t)]


def box(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


# name -> (outline, holes)
PLATES: dict[str, tuple[np.ndarray, list[np.ndarray]]] = {
    "rect": (box(0, 0, 1000, 600), []),
    "notch": (np.array([[0, 0], [800, 0], [800, 200], [1000, 200], [1000, 600], [0, 600]],
                       float), []),
    "l": (np.array([[0, 0], [400, 0], [400, 600], [1000, 600], [1000, 1000], [0, 1000]],
                   float), []),
    "u": (np.array([[0, 0], [300, 0], [300, 500], [700, 500], [700, 0], [1000, 0],
                    [1000, 800], [0, 800]], float), []),
    # fits a UR5 without a track (reach 850 mm); a 30 mm hole
    "small": (box(0, 0, 500, 300), [circle(250, 150, 30)]),
    # a 40 mm hole, a 150 x 100 slot, a 50 mm hole 25 mm from the top edge
    "holes": (box(0, 0, 1000, 600),
              [circle(250, 300, 40), box(525, 200, 675, 300), circle(880, 50, 50)]),
}


def _u_cutout(w=720.0, h=360.0, cx=360.0, cy=-30.0, r=230.0, n=40) -> np.ndarray:
    """Plate w x h with a round cutout from its top edge (y down), a U plate."""
    half = np.sqrt(r * r - cy * cy)
    t0, t1 = np.arctan2(-cy, -half), np.arctan2(-cy, half)
    t = np.linspace(t0, t1, n)
    arc = np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]          # left -> right, via the bottom
    return np.vstack([[0, 0], arc, [w, 0], [w, h], [0, h]])


# review shapes for the coverage planner (name -> (outline, holes)), mm, y down
EXAMPLES: dict[str, tuple[np.ndarray, list[np.ndarray]]] = {
    "1_rect_1520x590": (box(0, 0, 1520, 590), []),
    "2_rect_big_and_small_holes": (box(0, 0, 1200, 600),
                                   [circle(450, 300, 220), circle(950, 150, 40),
                                    circle(980, 460, 30)]),
    "3_l_shape": (np.array([[0, 0], [400, 0], [400, 450], [1100, 450], [1100, 750], [0, 750]],
                           float), []),
    "4_u_mirrored_turned": (_u_cutout()[:, ::-1] * [-1, 1] + [360, 0], []),
    # slanted right edge; a 240 mm round cutout up into the plate from the bottom edge
    "5_round_cutout_slanted_edge": (np.vstack([
        [[0, 0], [900, 0], [1100, 500]],
        np.c_[450 + 120 * np.cos(t := np.linspace(2 * np.pi, np.pi, 25)), 500 + 120 * np.sin(t)],
        [[0, 500]]]), []),
    "6_trapezoid": (np.array([[0, 0], [1000, 0], [750, 500], [150, 500]], float), []),
    "7_dumbbell_narrow_neck": (np.array([[0, 0], [400, 0], [400, 190], [600, 190], [600, 0],
                                         [1000, 0], [1000, 400], [600, 400], [600, 215],
                                         [400, 215], [400, 400], [0, 400]], float), []),
    "8_grid_of_4_holes": (box(0, 0, 1200, 800),
                          [circle(300, 220, 160), circle(900, 220, 160), circle(300, 580, 160),
                           circle(900, 580, 160)]),
}
