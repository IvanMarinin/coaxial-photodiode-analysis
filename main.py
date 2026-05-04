import os

import pandas as pd

from Parser import Parser


# Папка с исходными файлами измерений
DATA_PATH = r"C:\Users\marin\Desktop\Универ\00_Диплом\97_coaxial photodiode analysis\data"


def load_signals(path):
    """
    Загрузить все файлы измерений из указанной папки.

    Каждый файл считывается парсером и преобразуется в объект Signal.
    Файлы сортируются по имени, чтобы порядок сигналов был воспроизводимым.
    """
    signals = []

    for file in sorted(os.listdir(path)):
        file_path = os.path.join(path, file)
        parser = Parser(file_path)
        signals.append(parser.parse())

    return signals


def assign_power(signals):
    """
    Присвоить каждому измерению значение мощности лазерного излучения.

    Мощности задаются явно, так как порядок экспериментов известен заранее.
    Такой вид записи оставлен намеренно: он наглядно показывает соответствие
    между номером измерения и режимом мощности.
    """

    # power, kW
    signals[0].power = 1.5
    signals[1].power = 2.0
    signals[2].power = 3.5

    signals[3].power = 1.5
    signals[4].power = 2.0
    signals[5].power = 3.5

    signals[6].power = 1.5
    signals[7].power = 2.0
    signals[8].power = 3.5


def save_global_features(signals, filename="global_features.xlsx"):
    """
    Сохранить глобальные признаки сигналов.

    Одна строка таблицы соответствует одному измерению.
    Признаки рассчитываются по всему активному участку сигнала.
    """
    global_features = pd.DataFrame(
        [signal.get_features for signal in signals]
    )

    global_features.to_excel(filename, index=False)


def save_global_features_by_power(
    signals,
    filename="global_features_by_power.xlsx",
):
    """
    Сохранить агрегированные глобальные признаки по мощности.

    Для каждой мощности рассчитываются среднее значение и стандартное
    отклонение признаков по серии измерений.
    """
    global_features = pd.DataFrame(
        [signal.get_features for signal in signals]
    )

    summary_by_power = (
        global_features
        .drop(columns=["filename"])
        .groupby("power")
        .agg(["mean", "std"])
    )

    summary_by_power.to_excel(filename)


def save_window_features(
    signals,
    filename="window_features.xlsx",
    window_size=1000,
    step=500,
):
    """
    Сохранить оконные временные признаки.

    Сигнал делится на перекрывающиеся окна.
    Для каждого окна рассчитываются статистические признаки во временной области.
    """
    window_rows = []

    for signal in signals:
        window_rows.extend(
            signal.get_window_features(
                window_size=window_size,
                step=step,
            )
        )

    window_features = pd.DataFrame(window_rows)
    window_features.to_excel(filename, index=False)


def save_window_fft_features(
    signals,
    filename="window_fft_features.xlsx",
    window_size=500,
    step=250,
    fs=1,
):
    """
    Сохранить оконные FFT-признаки.

    Для каждого окна рассчитываются частотные признаки по каналам
    visible, reflected и infrared.

    Пока частота дискретизации условно принята равной 1.
    После уточнения реальной частоты дискретизации достаточно заменить fs.
    """
    fft_rows = []

    for signal in signals:
        fft_rows.extend(
            signal.get_window_fft_features(
                window_size=window_size,
                step=step,
                fs=fs,
            )
        )

    window_fft_features = pd.DataFrame(fft_rows)
    window_fft_features.to_excel(filename, index=False)


def main():
    """
    Основной сценарий обработки данных.

    Здесь выполняются:
    - загрузка сигналов;
    - присвоение мощности;
    - сохранение таблиц признаков.
    """
    signals = load_signals(DATA_PATH)

    assign_power(signals)

    # При необходимости можно быстро посмотреть один из сигналов
    #signals[4].plot_data()

    save_global_features(signals)
    save_global_features_by_power(signals)

    save_window_features(
        signals,
        window_size=1000,
        step=500,
    )

    save_window_fft_features(
        signals,
        window_size=1000,
        step=500,
        fs=1,
    )


if __name__ == "__main__":
    main()