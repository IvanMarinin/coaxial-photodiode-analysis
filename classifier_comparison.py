import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupKFold, cross_val_score

from classification_utils import (
    load_fft_features,
    get_classification_data,
    get_models,
)


INPUT_FILE = "window_fft_features.xlsx"
OUTPUT_FILE = "fft_classifier_comparison.xlsx"
PLOT_FILE = "fft_classifier_comparison.png"


def compare_classifiers(X, y, groups, n_splits=3):
    """
    Сравнить несколько классификаторов по accuracy.

    Используется GroupKFold, чтобы окна одного файла не попадали
    одновременно в обучающую и тестовую выборки.
    """
    models = get_models()
    cv = GroupKFold(n_splits=n_splits)

    rows = []

    for name, model in models.items():
        scores = cross_val_score(
            model,
            X,
            y,
            cv=cv,
            groups=groups,
            scoring="accuracy",
        )

        row = {
            "model": name,
            "mean_accuracy": scores.mean(),
            "std_accuracy": scores.std(),
            "scores": str(scores),
        }

        # Сохраняем accuracy на каждом фолде отдельными столбцами,
        # чтобы затем отобразить эти значения на графике.
        for i, score in enumerate(scores, start=1):
            row[f"fold_{i}"] = score

        rows.append(row)

    return pd.DataFrame(rows)


def plot_classifier_comparison(results, output_file):
    """
    Построить диаграмму сравнения классификаторов.

    Столбцы показывают среднюю accuracy.
    Вертикальные линии показывают стандартное отклонение.
    Точки показывают accuracy на отдельных фолдах.
    """
    main_color = "#B7743B"
    accent_color = "#66130F"
    dark_color = "#142421"

    results = (
        results
        .sort_values("mean_accuracy", ascending=False)
        .reset_index(drop=True)
    )

    x_positions = range(len(results))

    plt.figure(figsize=(10, 5))

    plt.bar(
        x_positions,
        results["mean_accuracy"],
        yerr=results["std_accuracy"],
        capsize=12,
        color=main_color,
        edgecolor=dark_color,
        linewidth=1,
        alpha=0.85,
        error_kw={
            "ecolor": dark_color,
            "elinewidth": 2,
            "capthick": 2,
        },
    )

    # Отображаем значения accuracy на отдельных фолдах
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
    plt.ylabel("Accuracy")
    plt.xlabel("Классификатор")
    plt.title("Сравнение классификаторов по FFT-признакам")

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
    Основной сценарий сравнения классификаторов
    по оконным FFT-признакам visible и infrared.
    """
    data = load_fft_features(INPUT_FILE)

    X, y, groups = get_classification_data(
        data=data,
        exclude_reflected=True,
    )

    results = compare_classifiers(
        X=X,
        y=y,
        groups=groups,
        n_splits=3,
    )

    results.to_excel(OUTPUT_FILE, index=False)

    plot_classifier_comparison(
        results=results,
        output_file=PLOT_FILE,
    )

    print(results)


main()