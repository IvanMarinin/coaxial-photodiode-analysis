import pandas as pd
import matplotlib.pyplot as plt

from itertools import combinations
from pathlib import Path


INPUT_FILE = "window_fft_features.xlsx"
OUTPUT_DIR = "fft_scatter_plots"


# Признаки, по которым строятся попарные scatter-графики.
# Reflected-признаки оставлены закомментированными намеренно:
# при необходимости их можно включить в анализ.
FEATURES_TO_COMPARE = [
    "visible_fft_total_energy",
    "visible_fft_low_energy",
    "visible_fft_mid_energy",
    "visible_fft_high_energy",
    "visible_fft_high_to_low_ratio",
    "visible_fft_dominant_frequency",
    "visible_fft_spectral_centroid",
    "visible_fft_peak_magnitude",
    "visible_fft_low_energy_ratio",
    "visible_fft_mid_energy_ratio",
    "visible_fft_high_energy_ratio",

    # "reflected_fft_total_energy",
    # "reflected_fft_low_energy",
    # "reflected_fft_mid_energy",
    # "reflected_fft_high_energy",
    # "reflected_fft_high_to_low_ratio",
    # "reflected_fft_dominant_frequency",
    # "reflected_fft_spectral_centroid",
    # "reflected_fft_peak_magnitude",
    # "reflected_fft_low_energy_ratio",
    # "reflected_fft_mid_energy_ratio",
    # "reflected_fft_high_energy_ratio",

    "infrared_fft_total_energy",
    "infrared_fft_low_energy",
    "infrared_fft_mid_energy",
    "infrared_fft_high_energy",
    "infrared_fft_high_to_low_ratio",
    "infrared_fft_dominant_frequency",
    "infrared_fft_spectral_centroid",
    "infrared_fft_peak_magnitude",
    "infrared_fft_low_energy_ratio",
    "infrared_fft_mid_energy_ratio",
    "infrared_fft_high_energy_ratio",
]


def plot_scatter_by_power(data, feature_x, feature_y, output_dir):
    """
    Построить scatter-график для пары FFT-признаков.

    Цвет точек соответствует мощности лазерного излучения.
    """

    POWER_COLORS = {
        1.5: "#66130F",
        2.0: "#B7743B",
        3.5: "#142421",
    }

    plt.figure(figsize=(7, 5))

    for power in sorted(data["power"].unique()):
        subset = data[data["power"] == power]

        plt.scatter(
            subset[feature_x],
            subset[feature_y],
            label=f"{power} кВт",
            color=POWER_COLORS[float(power)],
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

    output_path = output_dir / f"scatter_{feature_x}_vs_{feature_y}.png"
    plt.savefig(output_path, dpi=600)
    plt.close()

def plot_all_scatter_pairs(data, features, output_dir):
    """
    Построить scatter-графики для всех попарных комбинаций признаков.
    """
    for feature_x, feature_y in combinations(features, 2):
        plot_scatter_by_power(
            data=data,
            feature_x=feature_x,
            feature_y=feature_y,
            output_dir=output_dir,
        )


def main():
    """
    Основной сценарий построения scatter-графиков по FFT-признакам.
    """
    fft_features = pd.read_excel(INPUT_FILE)

    scatter_dir = Path(OUTPUT_DIR)
    scatter_dir.mkdir(exist_ok=True)

    plot_all_scatter_pairs(
        data=fft_features,
        features=FEATURES_TO_COMPARE,
        output_dir=scatter_dir,
    )


main()