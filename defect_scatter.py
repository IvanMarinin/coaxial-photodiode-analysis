import matplotlib.pyplot as plt

from itertools import combinations
from pathlib import Path

from classification_utils import load_window_features


INPUT_FILE = "window_features.xlsx"
OUTPUT_DIR = "defect_scatter_plots"


FEATURES_TO_COMPARE = [
    "visible_mean",
    "visible_std",
    "visible_rms",
    "visible_energy",
    "visible_peak_to_peak",

    #"reflected_mean",
    #"reflected_std",
    #"reflected_rms",
    #"reflected_energy",
    #"reflected_peak_to_peak",

    "infrared_mean",
    "infrared_std",
    "infrared_rms",
    "infrared_energy",
    "infrared_peak_to_peak",

    "visible_to_infrared_mean_ratio",
    #"visible_to_reflected_mean_ratio",
    #"infrared_to_reflected_mean_ratio",

    #"corr_visible_reflected",
    "corr_visible_infrared",
    #"corr_reflected_infrared",

    "visible_fft_high_energy_ratio",
    "visible_fft_spectral_centroid",
    "visible_fft_high_to_low_ratio",

    #"reflected_fft_high_energy_ratio",
    #"reflected_fft_spectral_centroid",
    #"reflected_fft_high_to_low_ratio",

    "infrared_fft_high_energy_ratio",
    "infrared_fft_spectral_centroid",
    "infrared_fft_high_to_low_ratio",
]


def plot_scatter_by_defect(data, feature_x, feature_y, output_dir):
    """
    Построить диаграмму рассеяния для пары признаков.

    Цвет точки соответствует классу:
    - full_penetration — полное проплавление;
    - incomplete_penetration — неполное проплавление.
    """
    class_colors = {
        "full_penetration": "#142421",
        "incomplete_penetration": "#66130F",
    }

    class_labels = {
        "full_penetration": "Полное проплавление",
        "incomplete_penetration": "Неполное проплавление",
    }

    plt.figure(figsize=(7, 5))

    for defect_label in ["full_penetration", "incomplete_penetration"]:
        subset = data[data["defect_label"] == defect_label]

        plt.scatter(
            subset[feature_x],
            subset[feature_y],
            label=class_labels[defect_label],
            color=class_colors[defect_label],
            alpha=0.75,
            s=28,
            edgecolors="white",
            linewidths=0.3,
        )

    plt.xlabel(feature_x)
    plt.ylabel(feature_y)
    plt.title(f"{feature_x} vs {feature_y}")
    plt.grid(True, alpha=0.25)
    plt.legend(title="Класс")

    plt.tight_layout()

    output_path = output_dir / f"scatter_{feature_x}_vs_{feature_y}.png"
    plt.savefig(output_path, dpi=600)
    plt.close()


def plot_all_scatter_pairs(data, features, output_dir):
    """
    Построить диаграммы рассеяния для всех пар выбранных признаков.
    """
    for feature_x, feature_y in combinations(features, 2):
        plot_scatter_by_defect(
            data=data,
            feature_x=feature_x,
            feature_y=feature_y,
            output_dir=output_dir,
        )


def main():
    """
    Основной сценарий построения диаграмм рассеяния.
    """
    data = load_window_features(INPUT_FILE)

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(exist_ok=True)

    plot_all_scatter_pairs(
        data=data,
        features=FEATURES_TO_COMPARE,
        output_dir=output_dir,
    )


main()