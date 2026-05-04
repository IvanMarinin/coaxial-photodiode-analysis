import json
from pathlib import Path

import numpy as np

from Signal import Signal


class Parser:
    """
    Парсер бинарных файлов с сигналами фотодиодной системы.

    Файл содержит:
    - первые 4 байта: размер JSON-заголовка;
    - далее JSON-заголовок;
    - далее бинарные данные типа int16.

    Парсер извлекает четыре канала и обрезает неинформативные
    участки до включения и после выключения лазера.
    """

    # Индексы каналов в массиве data
    UNKNOWN_CHANNEL = 0
    VISIBLE_CHANNEL = 1
    REFLECTED_CHANNEL = 2
    INFRARED_CHANNEL = 3

    def __init__(
        self,
        path,
        threshold_factor=100,
        begin_offset=2500,
        end_offset=1000,
    ):
        self.path = Path(path)

        # Коэффициент порога для определения активного участка по reflected-каналу
        self.threshold_factor = threshold_factor

        # Дополнительный сдвиг начала активного участка вправо
        self.begin_offset = begin_offset

        # Дополнительный сдвиг конца активного участка влево
        self.end_offset = end_offset

    def parse(self):
        # Файл открывается в бинарном режиме, так как после заголовка
        # находятся не текстовые данные, а массив int16
        with self.path.open("rb") as file:
            # Первые 4 байта задают длину JSON-заголовка
            header_size = int.from_bytes(file.read(4), byteorder="little")

            # Чтение и декодирование JSON-заголовка
            header = json.loads(file.read(header_size).decode("utf-8"))

            # Оставшаяся часть файла интерпретируется как массив signed int16
            raw_data = np.frombuffer(file.read(), dtype="<i2")

        # Количество отсчётов и каналов берётся из заголовка
        n_samples = header["BasicInfo"]["length"]
        n_channels = len(header["ChannelList"])

        # Данные в файле записаны блоками по каналам:
        # [все отсчёты ch0, все отсчёты ch1, все отсчёты ch2, все отсчёты ch3].

        # После reshape получаем массив формы (n_channels, n_samples),
        # после транспонирования — форму (n_samples, n_channels),
        # где строки соответствуют отсчётам, а столбцы — каналам.
        data = raw_data.reshape(n_channels, n_samples).T

        # Для определения момента включения/выключения лазера
        # используется отражённый канал, так как он наиболее стабилен
        reflected = data[:, self.REFLECTED_CHANNEL]

        # Уровень фона оценивается по началу и концу записи,
        # где лазер ещё не включён или уже выключен
        background = np.mean(
            np.concatenate([
                reflected[:1000],
                reflected[-2000:],
            ])
        )

        # Активная область определяется как участок,
        # где reflected-сигнал существенно превышает фон
        active_indices = np.where(
            reflected > self.threshold_factor * background
        )[0]

        # Начало и конец активной области с дополнительной обрезкой хвостов
        begin = active_indices[0] + self.begin_offset
        end = active_indices[-1] - self.end_offset

        # Защита от выхода индексов за границы массива
        begin = max(0, begin)
        end = min(n_samples, end)

        # Пока частота дискретизации условно считается равной 1,
        # поэтому время задаётся в номерах отсчётов
        time = np.arange(end - begin)

        return Signal(
            filename=self.path.name,
            header=header,
            time=time,
            unknown=data[begin:end, self.UNKNOWN_CHANNEL],
            visible=data[begin:end, self.VISIBLE_CHANNEL],
            reflected=data[begin:end, self.REFLECTED_CHANNEL],
            infrared=data[begin:end, self.INFRARED_CHANNEL],
        )