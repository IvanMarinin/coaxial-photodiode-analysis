import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


INPUT_FILE = "window_fft_features.xlsx"
OUTPUT_FILE = "pca_fft_features.png"


def get_feature_columns(data, exclude_reflected=True):
    """
    Получить список признаков для PCA.

    Из анализа исключаются служебные столбцы:
    filename, power, window_index, begin, end.

    При exclude_reflected=True дополнительно исключаются признаки
    reflected-канала, чтобы анализировать только visible и infrared.
    """
    feature_columns = [
        column for column in data.columns
        if column not in ["filename", "power", "window_index", "begin", "end"]
    ]

    if exclude_reflected:
        feature_columns = [
            column for column in feature_columns
            if not column.startswith("reflected")
        ]

    return feature_columns


def calculate_pca(data, feature_columns):
    """
    Выполнить PCA по выбранным признакам.

    Перед PCA признаки стандартизируются, так как они имеют разные масштабы.
    """
    x = data[feature_columns]
    y = data["power"]

    x_scaled = StandardScaler().fit_transform(x)

    pca = PCA(n_components=2)
    x_pca = pca.fit_transform(x_scaled)

    return x_pca, y, pca


def plot_pca(x_pca, y, pca, output_file):
    """
    Построить двумерную PCA-проекцию FFT-признаков.

    Цвет точек соответствует мощности лазерного излучения.
    """
    power_colors = {
        1.5: "#66130F",
        2.0: "#B7743B",
        3.5: "#142421",
    }

    plt.figure(figsize=(7, 5))

    for power in sorted(y.unique()):
        mask = y == power

        plt.scatter(
            x_pca[mask, 0],
            x_pca[mask, 1],
            label=f"{power} кВт",
            color=power_colors[float(power)],
            alpha=0.75,
            s=28,
            edgecolors="white",
            linewidths=0.3,
        )

    pc1_variance = pca.explained_variance_ratio_[0] * 100
    pc2_variance = pca.explained_variance_ratio_[1] * 100

    plt.xlabel(f"PC1 ({pc1_variance:.1f} %)")
    plt.ylabel(f"PC2 ({pc2_variance:.1f} %)")
    plt.title("PCA-проекция FFT-признаков")
    plt.grid(True, alpha=0.25)
    plt.legend(title="Мощность")

    plt.tight_layout()
    plt.savefig(output_file, dpi=600)
    plt.show()


def main():
    """
    Основной сценарий PCA-анализа FFT-признаков.
    """
    data = pd.read_excel(INPUT_FILE)

    feature_columns = get_feature_columns(
        data=data,
        exclude_reflected=True,
    )

    x_pca, y, pca = calculate_pca(
        data=data,
        feature_columns=feature_columns,
    )

    plot_pca(
        x_pca=x_pca,
        y=y,
        pca=pca,
        output_file=OUTPUT_FILE,
    )


main()