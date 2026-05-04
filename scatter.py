import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations
from pathlib import Path


window_features = pd.read_excel("window_features.xlsx")

scatter_dir = Path("scatter_plots")
scatter_dir.mkdir(exist_ok=True)

features_to_compare = [
    "visible_mean",
    #"reflected_mean",
    "infrared_mean",

    "visible_std",
    #"reflected_std",
    "infrared_std",

    "visible_rms",
    #"reflected_rms",
    "infrared_rms",

    "visible_energy",
    #"reflected_energy",
    "infrared_energy",

    "visible_to_infrared_mean_ratio",
    #"visible_to_reflected_mean_ratio",
    #"infrared_to_reflected_mean_ratio",

    #"corr_visible_reflected",
    "corr_visible_infrared",
    #"corr_reflected_infrared",
]

POWER_COLORS = {
    1.5: "#66130F",
    2.0: "#B7743B",
    3.5: "#142421",
}


for feature_x, feature_y in combinations(features_to_compare, 2):
    plt.figure(figsize=(7, 5))

    for power in sorted(window_features["power"].unique()):
        subset = window_features[window_features["power"] == power]

        plt.scatter(
            subset[feature_x],
            subset[feature_y],
            label=f"{power} кВт",
            color=POWER_COLORS[power],
            alpha=0.75,
            s=28,
            edgecolors="white",
            linewidths=0.3,
        )

    plt.xlabel(feature_x)
    plt.ylabel(feature_y)
    plt.title(f"{feature_x} vs {feature_y}")
    plt.grid(True, alpha=0.25)
    plt.legend(title="Мощность")

    plt.tight_layout()
    plt.savefig(scatter_dir / f"scatter_{feature_x}_vs_{feature_y}.png", dpi=600)
    plt.close()