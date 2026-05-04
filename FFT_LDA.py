import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


INPUT_FILE = "window_fft_features.xlsx"
OUTPUT_FILE = "lda_fft_features.png"


def get_feature_columns(data, exclude_reflected=True):
    """
    Получить список FFT-признаков для LDA.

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


def calculate_lda(data, feature_columns):
    """
    Выполнить LDA по выбранным FFT-признакам.

    Перед LDA признаки стандартизируются, так как они имеют разные масштабы.
    Метки мощности переводятся в строковый тип, чтобы рассматривать их
    как классы, а не как непрерывную числовую величину.
    """
    x = data[feature_columns]
    y = data["power"].astype(str)

    x_scaled = StandardScaler().fit_transform(x)

    lda = LinearDiscriminantAnalysis(n_components=2)
    x_lda = lda.fit_transform(x_scaled, y)

    return x_lda, y


def plot_lda(x_lda, y, output_file):
    """
    Построить двумерную LDA-проекцию FFT-признаков.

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
            x_lda[mask, 0],
            x_lda[mask, 1],
            label=f"{power} кВт",
            color=power_colors[float(power)],
            alpha=0.75,
            s=28,
            edgecolors="white",
            linewidths=0.3,
        )

    plt.xlabel("LD1")
    plt.ylabel("LD2")
    plt.title("LDA-проекция FFT-признаков")
    plt.grid(True, alpha=0.25)
    plt.legend(title="Мощность")

    plt.tight_layout()
    plt.savefig(output_file, dpi=600)
    plt.show()


def main():
    """
    Основной сценарий LDA-анализа FFT-признаков.
    """
    data = pd.read_excel(INPUT_FILE)

    feature_columns = get_feature_columns(
        data=data,
        exclude_reflected=True,
    )

    x_lda, y = calculate_lda(
        data=data,
        feature_columns=feature_columns,
    )

    plot_lda(
        x_lda=x_lda,
        y=y,
        output_file=OUTPUT_FILE,
    )


main()