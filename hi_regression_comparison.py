import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import KFold, cross_validate

from regression_utils import (
    load_window_features,
    get_regression_data,
    get_regression_models,
)


INPUT_FILE = "window_features.xlsx"
OUTPUT_FILE = "hi_regression_comparison.xlsx"
PLOT_FILE = "hi_regression_comparison.png"


def compare_regressors(X, y, n_splits=5):
    """
    Сравнить регрессионные модели для оценки h_i.

    Используется оконная кросс-валидация, соответствующая приближённой
    постановке анализа в реальном времени.
    """
    models = get_regression_models()

    cv = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42,
    )

    rows = []

    for name, model in models.items():
        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring={
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            },
        )

        row = {
            "model": name,
            "mean_MAE": -scores["test_mae"].mean(),
            "std_MAE": scores["test_mae"].std(),
            "mean_RMSE": -scores["test_rmse"].mean(),
            "std_RMSE": scores["test_rmse"].std(),
            "mean_R2": scores["test_r2"].mean(),
            "std_R2": scores["test_r2"].std(),
        }

        for i, score in enumerate(-scores["test_mae"], start=1):
            row[f"fold_{i}"] = score

        rows.append(row)

    return pd.DataFrame(rows)


def plot_regressor_comparison(results, output_file):
    """
    Построить диаграмму сравнения регрессоров.

    Основная метрика — MAE. Чем меньше значение, тем лучше модель.
    """
    main_color = "#66130F"
    accent_color = "#B7743B"
    dark_color = "#142421"

    results = (
        results
        .sort_values("mean_MAE", ascending=True)
        .reset_index(drop=True)
    )

    x_positions = range(len(results))

    plt.figure(figsize=(10, 5))

    plt.bar(
        x_positions,
        results["mean_MAE"],
        yerr=results["std_MAE"],
        capsize=10,
        color=main_color,
        edgecolor=dark_color,
        linewidth=0.8,
        alpha=0.85,
        error_kw={
            "ecolor": dark_color,
            "elinewidth": 2.5,
            "capthick": 2.5,
        },
    )

    fold_columns = [
        column for column in results.columns
        if column.startswith("fold_")
    ]

    for i, row in results.iterrows():
        fold_scores = [row[column] for column in fold_columns]

        plt.scatter(
            [i] * len(fold_scores),
            fold_scores,
            color=accent_color,
            edgecolors=dark_color,
            linewidths=0.5,
            s=35,
            zorder=3,
        )

    plt.xticks(
        ticks=x_positions,
        labels=results["model"],
        rotation=30,
        ha="right",
    )

    plt.ylabel("MAE по $h_i$, мм")
    plt.xlabel("Регрессионная модель")
    plt.title("Сравнение моделей регрессии для оценки $h_i$")
    plt.grid(axis="y", alpha=0.25, color=dark_color)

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
    Основной сценарий сравнения регрессионных моделей.
    """
    data = load_window_features(INPUT_FILE)

    X, y, feature_columns = get_regression_data(
        data=data,
        exclude_reflected=False,
    )

    results = compare_regressors(
        X=X,
        y=y,
        n_splits=5,
    )

    results.to_excel(OUTPUT_FILE, index=False)

    plot_regressor_comparison(
        results=results,
        output_file=PLOT_FILE,
    )

    print(results)


main()