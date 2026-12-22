"""Regenerate the figure used in the notebook and project overview."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAVY, MUTE, TEAL, LIGHT, GOLD = "#172f41", "#4b6473", "#087969", "#d6e1e8", "#b55621"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "text.color": NAVY,
                     "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True})
from matplotlib.colors import LinearSegmentedColormap
from tickets import OUT


def draw():
    fig = plt.figure(figsize=(12, 5.7))
    fig.text(.026, .913, "Where the ticket models make mistakes", size=19, weight="bold")
    fig.text(.027, .848, "Rows show the recorded class. Columns show predictions. Darker cells represent a larger share of each row.",
             size=10.7, color=MUTE)
    colors = LinearSegmentedColormap.from_list("volume", ["#f1f6f6", "#92ccc0", TEAL, "#085046"])
    for key, rect, title in [("category", [.148, .19, .485, .55], "Routing category"),
                             ("priority", [.742, .393, .225, .347], "Priority")]:
        ax = fig.add_axes(rect)
        cm = pd.read_csv(OUT / f"{key}_confusion.csv", index_col=0)
        if key == "priority":
            cm = cm.loc[["high", "medium", "low"], ["high", "medium", "low"]]
        frac = cm.div(cm.sum(axis=1), axis=0).to_numpy()
        ax.imshow(frac, cmap=colors, vmin=0, vmax=1, aspect="auto")
        labels = [t.capitalize() if t != "HR" else t for t in cm.columns]
        ax.set_xticks(np.arange(len(cm)), labels, rotation=26, ha="right")
        ax.set_yticks(np.arange(len(cm)), labels)
        ax.tick_params(pad=6, labelsize=9.5)
        for (i, j), v in np.ndenumerate(cm.to_numpy()):
            ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=10,
                    weight="bold" if i == j else "normal", color="white" if frac[i, j] > .55 else NAVY)
        ax.set_title(title, loc="left", pad=12, color=NAVY, fontsize=12, weight="bold")
        if key == "priority":
            missed = int(cm.loc["high", ["medium", "low"]].sum())
            fig.text(.727, .162, f"{missed:,} high-priority requests", color=GOLD, weight="bold", fontsize=11)
            fig.text(.727, .115, "received a lower suggestion.", fontsize=10)
            fig.text(.727, .068, "Keep a human escalation route.", fontsize=10)
    fig.savefig(OUT / "confusion.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    draw()
