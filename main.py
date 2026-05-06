import os

import pandas as pd

from Parser import Parser

# Папка с исходными файлами измерений
DATA_PATH = r"C:\Users\marin\Desktop\Универ\00_Диплом\97_coaxial photodiode analysis\data"

# Частота дискретизации, Гц.
# Сейчас указано временное значение; после уточнения нужно заменить на реальное.
SAMPLING_FREQUENCY = 1

# Параметры оконного анализа
WINDOW_SIZE = 1500
STEP = 750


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


def assign_experiment_parameters(signals):
    """
    Присвоить каждому измерению параметры эксперимента.

    Мощность и величина неполного проплавления задаются явно,
    так как порядок экспериментов известен заранее.

    power — мощность лазерного излучения, кВт;
    h_i   — величина неполного проплавления, мм.
    """

    signals[0].power = 1.5
    signals[0].h_i = 3.26

    signals[1].power = 2.0
    signals[1].h_i = 1.89

    signals[2].power = 3.5
    signals[2].h_i = 0

    signals[3].power = 1.5
    signals[3].h_i = 2.97

    signals[4].power = 2.0
    signals[4].h_i = 1.78

    signals[5].power = 3.5
    signals[5].h_i = 0

    signals[6].power = 1.5
    signals[6].h_i = 2.85

    signals[7].power = 2.0
    signals[7].h_i = 2.45

    # Последнее измерение временно исключено из анализа,
    # так как его статус требует отдельной интерпретации.
    signals[8].power = 3.5
    signals[8].h_i = 0.25


def remove_unlabeled_signals(signals):
    """
    Исключить измерения, для которых не задано значение h_i.

    Это позволяет временно оставлять отдельные эксперименты
    вне анализа без удаления файлов из папки data.
    """
    return [
        signal for signal in signals
        if signal.h_i is not None
    ]

def apply_filters(signals, median=False, savgol=False, butter=False):
    if median:
        for signal in signals:
            signal.median_filter(kernel_size=5)

    if savgol:
        for signal in signals:
            signal.savgol_filter(window_length=31, polyorder=3)

    if butter:
        for signal in signals:
            signal.butter_lowpass_filter(normal_cutoff=0.1, order=4)

    return signals



def save_window_features(
    signals,
    filename="window_features.xlsx",
    window_size=1000,
    step=500,
    fs=1,
):
    """
    Сохранить оконные признаки сигналов.

    Для каждого окна рассчитываются:
    - временные признаки;
    - межканальные признаки;
    - FFT-признаки.

    Каждому окну также сопоставляются power, h_i и defect_label.
    """
    rows = []

    for signal in signals:
        rows.extend(
            signal.get_window_features(
                window_size=window_size,
                step=step,
                fs=fs,
            )
        )

    features = pd.DataFrame(rows)
    features.to_excel(filename, index=False)


def main():
    """
    Основной сценарий обработки данных.

    Выполняются:
    - загрузка сигналов;
    - присвоение параметров эксперимента;
    - исключение измерений без разметки h_i;
    - сохранение таблицы оконных признаков.
    """
    signals = load_signals(DATA_PATH)

    assign_experiment_parameters(signals)

    signals = remove_unlabeled_signals(signals)

    signals = apply_filters(signals, median=False, savgol=False, butter=False)

    # При необходимости можно быстро построить временные сигналы
    # signals[0].plot_data()

    save_window_features(
        signals=signals,
        filename="window_features.xlsx",
        window_size=WINDOW_SIZE,
        step=STEP,
        fs=SAMPLING_FREQUENCY,
    )


main()
