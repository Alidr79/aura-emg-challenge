"""Shared plotting style for the notebooks (light theme, recessive axes)."""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

from .data import CLASSES

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
# Fixed class colors: rest = neutral gray, gestures take categorical slots 1-5 in order.
CC = {"rest": "#9a9993", "fist": "#2a78d6", "open": "#eb6834", "point": "#1baf7a",
      "pinch": "#eda100", "thumb-up": "#e87ba4"}
# Fixed series colors (slots 1-3 validate for all-pairs use)
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
TRAIN_C, TEST_C = S1, S2
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#1c5cab", "#86b6ef", "#f0efec", "#ef8f8e", "#b8302f"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#f0efec", "#b7d3f6", "#6da7ec", "#2a78d6", "#184f95", "#0d366b"])


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#a3a29b",
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False, "font.size": 9.5,
    })


def class_legend():
    return [Patch(color=CC[c], label=c) for c in CLASSES]
