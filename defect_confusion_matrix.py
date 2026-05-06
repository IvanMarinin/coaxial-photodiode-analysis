import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from classification_utils import (
    load_window_features,
    get_classification_data,
    get_model_by_name,
)


INPUT_FILE = "window_features.xlsx"
OUTPUT_FILE = "defect_confusion_matrix.png"

MODEL_NAME = "LDA"


def get_custom_colormap():
    """
    Создать цветовую карту для матрицы ошибок.
    """
    return LinearSegmentedColormap.from_list(
        "custom_confusion_matrix",
        [
            "#DDD8D2",
            "#B7743B",
            "#66130F",
        ],
    )


def plot_confusion_matrix(X, y, model_name, output_file, n_splits=5):
    """
    Построить нормированную матрицу ошибок для выбранного классификатора.
    """
    model = get_model_by_name(model_name)

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42,
    )

    y_pred = cross_val_predict(
        model,
        X,
        y,
        cv=cv,
    )

    labels = [
        "full_penetration",
        "incomplete_penetration",
    ]

    display_labels = [
        "Полное\nпроплавление",
        "Неполное\nпроплавление",
    ]

    cm = confusion_matrix(
        y,
        y_pred,
        labels=labels,
        normalize="true",
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=display_labels,
    )

    cmap = get_custom_colormap()

    disp.plot(
        values_format=".2f",
        cmap=cmap,
        colorbar=True,
    )

    plt.title(f"Матрица ошибок: {model_name}")
    plt.tight_layout()
    plt.savefig(output_file, dpi=600)
    plt.show()


def defect_main():
    """
    Основной сценарий построения матрицы ошибок.
    """
    data = load_window_features(INPUT_FILE)

    X, y, feature_columns = get_classification_data(data)

    plot_confusion_matrix(
        X=X,
        y=y,
        model_name=MODEL_NAME,
        output_file=OUTPUT_FILE,
        n_splits=5,
    )

defect_main()