import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


INPUT_FILE = "window_features.xlsx"
OUTPUT_DIR = "boxplots"


FEATURES_TO_PLOT = [
    "visible_mean",
    "visible_std",
    "visible_rms",
    "visible_energy",
    "reflected_mean",
    "reflected_std",
    "reflected_rms",
    "infrared_mean",
    "infrared_std",
    "visible_to_infrared_mean_ratio",
    "visible_to_reflected_mean_ratio",
    "corr_visible_reflected",
]


def plot_boxplot_by_power(data, feature, output_dir):
    """
    Построить boxplot для одного признака.

    По оси X откладывается мощность лазерного излучения,
    по оси Y — значение выбранного признака.
    """
    power_colors = {
        1.5: "#66130F",
        2.0: "#B7743B",
        3.5: "#142421",
    }

    powers = sorted(data["power"].unique())

    data_by_power = [
        data.loc[data["power"] == power, feature].dropna()
        for power in powers
    ]

    plt.figure(figsize=(7, 5))

    box = plt.boxplot(
        data_by_power,
        tick_labels=[str(power) for power in powers],
        patch_artist=True,
        widths=0.6,
    )

    # Заливка boxplot в соответствии с мощностью
    for patch, power in zip(box["boxes"], powers):
        patch.set_facecolor(power_colors[float(power)])
        patch.set_alpha(0.75)
        patch.set_edgecolor("#222222")
        patch.set_linewidth(1.0)

    # Оформление медианы, усов и выбросов
    for median in box["medians"]:
        median.set_color("white")
        median.set_linewidth(1.5)

    for whisker in box["whiskers"]:
        whisker.set_color("#222222")
        whisker.set_linewidth(1.0)

    for cap in box["caps"]:
        cap.set_color("#222222")
        cap.set_linewidth(1.0)

    for flier in box["fliers"]:
        flier.set_marker("o")
        flier.set_markerfacecolor("#222222")
        flier.set_markeredgecolor("#222222")
        flier.set_alpha(0.35)
        flier.set_markersize(3)

    plt.title(feature)
    plt.xlabel("Мощность лазерного излучения, кВт")
    plt.ylabel(feature)
    plt.grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_dir / f"boxplot_{feature}.png", dpi=600)
    plt.close()


def plot_all_boxplots(data, features, output_dir):
    """
    Построить boxplot-графики для списка признаков.
    """
    for feature in features:
        plot_boxplot_by_power(
            data=data,
            feature=feature,
            output_dir=output_dir,
        )


def main():
    """
    Основной сценарий построения boxplot-графиков
    по оконным временным признакам.
    """
    window_features = pd.read_excel(INPUT_FILE)

    boxplot_dir = Path(OUTPUT_DIR)
    boxplot_dir.mkdir(exist_ok=True)

    plot_all_boxplots(
        data=window_features,
        features=FEATURES_TO_PLOT,
        output_dir=boxplot_dir,
    )


main()