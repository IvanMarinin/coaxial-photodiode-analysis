import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap

from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from classification_utils import (
    load_fft_features,
    get_classification_data,
    get_binary_classification_data,
    get_lda_model,
)


INPUT_FILE = "window_fft_features.xlsx"

MULTICLASS_OUTPUT_FILE = "confusion_matrix_lda_fft.png"
BINARY_OUTPUT_FILE = "confusion_matrix_binary_lda_fft.png"


def get_custom_colormap():
    """
    Создать цветовую карту для матрицы ошибок на основе выбранной палитры.
    """
    return LinearSegmentedColormap.from_list(
        "custom_confusion_matrix",
        [
            "#DDD8D2",  # светлый фон для малых значений
            "#B7743B",  # охристо-коричневый
            "#66130F",  # тёмно-бордовый
        ],
    )


def plot_confusion_matrix(
    X,
    y,
    groups,
    labels,
    output_file,
    title,
    normalize="true",
    values_format=".2f",
    n_splits=3,
):
    """
    Построить и сохранить матрицу ошибок.

    normalize=None      — обычная матрица с количеством объектов;
    normalize="true"    — нормировка по строкам, удобно для процентов.
    """
    model = get_lda_model()
    cv = GroupKFold(n_splits=n_splits)

    y_pred = cross_val_predict(
        model,
        X,
        y,
        cv=cv,
        groups=groups,
    )

    cm = confusion_matrix(
        y,
        y_pred,
        labels=labels,
        normalize=normalize,
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels,
    )

    cmap = get_custom_colormap()

    disp.plot(
        values_format=values_format,
        cmap=cmap,
        colorbar=True,
    )

    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_file, dpi=600)
    plt.show()


def plot_multiclass_confusion_matrix(data):
    """
    Построить матрицу ошибок для трёх классов мощности:
    1.5, 2.0 и 3.5 кВт.
    """
    X, y, groups = get_classification_data(
        data=data,
        exclude_reflected=True,
    )

    labels = sorted(np.unique(y))

    plot_confusion_matrix(
        X=X,
        y=y,
        groups=groups,
        labels=labels,
        output_file=MULTICLASS_OUTPUT_FILE,
        title="Матрица ошибок: LDA, FFT-признаки",
        normalize="true",
        values_format=".2f"
    )


def plot_binary_confusion_matrix(data):
    """
    Построить нормированную матрицу ошибок для бинарной задачи:
    1.5 кВт против 2.0–3.5 кВт.
    """
    X, y, groups = get_binary_classification_data(
        data=data,
        exclude_reflected=True,
    )

    labels = ["1.5 кВт", "2.0–3.5 кВт"]

    plot_confusion_matrix(
        X=X,
        y=y,
        groups=groups,
        labels=labels,
        output_file=BINARY_OUTPUT_FILE,
        title="Нормированная матрица ошибок: 1.5 кВт против 2.0–3.5 кВт",
        normalize="true",
        values_format=".2f"
    )


def main():
    """
    Основной сценарий построения матриц ошибок.
    """
    data = load_fft_features(INPUT_FILE)

    plot_multiclass_confusion_matrix(data)
    plot_binary_confusion_matrix(data)


main()