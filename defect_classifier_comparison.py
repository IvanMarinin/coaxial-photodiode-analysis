import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, cross_validate

from classification_utils import (
    load_window_features,
    get_classification_data,
    get_models,
)


INPUT_FILE = "window_features.xlsx"
OUTPUT_FILE = "defect_classifier_comparison.xlsx"
PLOT_FILE = "defect_classifier_comparison.png"


def compare_classifiers(X, y, n_splits=5):
    """
    Сравнить классификаторы для бинарной задачи обнаружения
    неполного проплавления.

    Используется оконная стратифицированная кросс-валидация.
    Это соответствует приближённой постановке анализа в реальном времени,
    где каждое окно рассматривается как локальный фрагмент процесса.
    """
    models = get_models()

    cv = StratifiedKFold(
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
                "accuracy": "accuracy",
                "balanced_accuracy": "balanced_accuracy",
                "f1": "f1_macro",
            },
        )

        row = {
            "model": name,
            "mean_accuracy": scores["test_accuracy"].mean(),
            "std_accuracy": scores["test_accuracy"].std(),
            "mean_balanced_accuracy": scores["test_balanced_accuracy"].mean(),
            "std_balanced_accuracy": scores["test_balanced_accuracy"].std(),
            "mean_f1_macro": scores["test_f1"].mean(),
            "std_f1_macro": scores["test_f1"].std(),
        }

        for i, score in enumerate(scores["test_balanced_accuracy"], start=1):
            row[f"fold_{i}"] = score

        rows.append(row)

    return pd.DataFrame(rows)


def plot_classifier_comparison(results, output_file):
    """
    Построить диаграмму сравнения классификаторов.

    Основная метрика — balanced accuracy, так как классы могут быть
    представлены неравномерно.
    """
    main_color = "#66130F"
    accent_color = "#B7743B"
    dark_color = "#142421"

    results = (
        results
        .sort_values("mean_balanced_accuracy", ascending=False)
        .reset_index(drop=True)
    )

    x_positions = range(len(results))

    plt.figure(figsize=(10, 5))

    plt.bar(
        x_positions,
        results["mean_balanced_accuracy"],
        yerr=results["std_balanced_accuracy"],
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

    plt.ylim(0, 1)
    plt.ylabel("Balanced accuracy")
    plt.xlabel("Классификатор")
    plt.title("Сравнение классификаторов для обнаружения неполного проплавления")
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
    Основной сценарий сравнения классификаторов.
    """
    data = load_window_features(INPUT_FILE)

    X, y, feature_columns = get_classification_data(data)

    results = compare_classifiers(
        X=X,
        y=y,
        n_splits=5,
    )

    results.to_excel(OUTPUT_FILE, index=False)

    plot_classifier_comparison(
        results=results,
        output_file=PLOT_FILE,
    )

    print(results)


main()