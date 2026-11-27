import matplotlib.pyplot as plt

TEXT_WIDTH = 150 / 25.4

DISPLAY = {
    "fixed random eps20": "fixed random, ε = 20",
    "SET": "SET, epoch 500",
    "SET post-prune": "SET, after final prune",
    "magnitude 125k": "magnitude prune, 125k",
    "magnitude 91k": "magnitude prune, 91k",
    "magnitude 125k per-layer": "magnitude prune, 125k per-layer",
    "random mask 125k": "random mask, 125k",
    "preferential eps20": "preferential, ε = 20",
    "inverse eps20": "inverse, ε = 20",
    "Fixed random (ε=20)": "fixed random, ε = 20",
    "SET (end of training)": "SET, epoch 500",
    "SET (after final prune)": "SET, after final prune",
    "Magnitude prune 125k": "magnitude prune, 125k",
    "Magnitude prune 91k": "magnitude prune, 91k",
}

LAYERS = {0: "input → h1", 1: "h1 → h2", 2: "h2 → h3"}


def apply() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.3,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
