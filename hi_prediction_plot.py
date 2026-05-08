import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from regression_utils import (
    load_window_features,
    get_regression_data,
    get_regression_model_by_name,
)


INPUT_FILE = "window_features.xlsx"
OUTPUT_FILE = "hi_true_vs_predicted.png"

MODEL_NAME = "GradientBoosting"
 # "RandomForest"

def plot_prediction_boxplot(y_true, y_pred, output_file, model_name):
    """
    Построить boxplot предсказанных значений h_i
    для каждого фактического значения h_i.

    По оси X отложены фактические значения h_i.
    По оси Y — распределение предсказаний модели по окнам.

    Boxplot размещается непосредственно в координате фактического h_i,
    поэтому линия y = x показывает идеальное соответствие.
    """
    main_color = "#66130F"
    accent_color = "#B7743B"
    dark_color = "#142421"
    background_color = "#DDD8D2"

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    true_values = np.sort(np.unique(y_true))

    data_by_hi = [
        y_pred[y_true == value]
        for value in true_values
    ]

    plt.figure(figsize=(8, 6))

    # Ширина boxplot задаётся в единицах оси X.
    # Берём небольшую ширину, чтобы коробки не перекрывались.
    if len(true_values) > 1:
        min_distance = np.min(np.diff(true_values))
        box_width = 0.35 * min_distance
    else:
        box_width = 0.2

    box = plt.boxplot(
        data_by_hi,
        positions=true_values,
        widths=box_width,
        patch_artist=True,
        showfliers=True,
        manage_ticks=False,
    )

    for patch in box["boxes"]:
        patch.set_facecolor(main_color)
        patch.set_alpha(0.75)
        patch.set_edgecolor(dark_color)
        patch.set_linewidth(1.0)

    for median in box["medians"]:
        median.set_color("white")
        median.set_linewidth(1.6)

    for whisker in box["whiskers"]:
        whisker.set_color(dark_color)
        whisker.set_linewidth(1.4)

    for cap in box["caps"]:
        cap.set_color(dark_color)
        cap.set_linewidth(1.4)

    for flier in box["fliers"]:
        flier.set_marker("o")
        flier.set_markerfacecolor(accent_color)
        flier.set_markeredgecolor(dark_color)
        flier.set_alpha(0.45)
        flier.set_markersize(3)

    min_value = min(y_true.min(), y_pred.min())
    max_value = max(y_true.max(), y_pred.max())

    padding = 0.08 * (max_value - min_value)
    if padding == 0:
        padding = 0.1

    plot_min = min_value - padding
    plot_max = max_value + padding

    # Линия идеального соответствия y = x
    plt.plot(
        [plot_min, plot_max],
        [plot_min, plot_max],
        color=dark_color,
        linewidth=1.5,
        linestyle="--",
        label="Идеальное соответствие $y=x$",
        zorder=2,
    )

    # Реперные фактические значения h_i.
    # Они расположены на линии y = x.
    plt.scatter(
        true_values,
        true_values,
        color=accent_color,
        edgecolors=dark_color,
        linewidths=0.7,
        s=55,
        zorder=4,
        label="Фактическое значение $h_i$",
    )

    plt.xlim(plot_min, plot_max)
    plt.ylim(plot_min, plot_max)

    plt.xlabel("Фактическое значение $h_i$, мм")
    plt.ylabel("Предсказанное значение $h_i$, мм")
    plt.title(f"Распределение предсказаний $h_i$ по окнам: {model_name}")

    plt.text(
        0.03,
        0.97,
        f"MAE = {mae:.3f} мм\nRMSE = {rmse:.3f} мм\n$R^2$ = {r2:.3f}",
        transform=plt.gca().transAxes,
        verticalalignment="top",
        bbox={
            "boxstyle": "round",
            "facecolor": background_color,
            "edgecolor": accent_color,
            "alpha": 0.9,
        },
    )

    plt.grid(True, alpha=0.25, color=dark_color)
    plt.legend()

    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(dark_color)
    ax.spines["bottom"].set_color(dark_color)

    plt.tight_layout()
    plt.savefig(output_file, dpi=600)
    plt.show()


def main():
    """
    Основной сценарий построения графика true/predicted для h_i.
    """
    data = load_window_features(INPUT_FILE)

    X, y, feature_columns = get_regression_data(
        data=data,
        exclude_reflected=False,
    )

    model = get_regression_model_by_name(MODEL_NAME)

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    y_pred = cross_val_predict(
        model,
        X,
        y,
        cv=cv,
    )

    plot_prediction_boxplot(
        y_true=y,
        y_pred=y_pred,
        output_file=OUTPUT_FILE,
        model_name=MODEL_NAME,
    )


main()