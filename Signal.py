import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import skew, kurtosis, entropy


class Signal:
    """
    Класс для хранения и анализа сигналов коаксиальной трёхканальной
    фотодиодной системы.

    Основные каналы:
    - visible   — канал видимого диапазона;
    - reflected — канал отражённого лазерного излучения;
    - infrared  — инфракрасный канал.

    Канал unknown сохраняется, но в основной анализ пока не включается,
    так как его физический смысл не установлен.
    """

    CHANNEL_NAMES = ["visible", "reflected", "infrared"]

    def __init__(
        self,
        filename,
        header,
        time,
        unknown,
        visible,
        reflected,
        infrared,
        power=None,
    ):
        self.filename = filename
        self.header = header

        # Пока частота дискретизации считается равной 1,
        # поэтому time фактически соответствует номеру отсчёта.
        self.time = np.array(time, dtype=float)

        # Все сигналы переводятся в float, чтобы дальше корректно
        # выполнять нормировку, FFT и статистические вычисления.
        self.unknown = np.array(unknown, dtype=float)
        self.visible = np.array(visible, dtype=float)
        self.reflected = np.array(reflected, dtype=float)
        self.infrared = np.array(infrared, dtype=float)

        # Копии исходных сигналов нужны на случай, если позже будут
        # применяться фильтрация, нормировка или другая обработка.
        self.original_unknown = self.unknown.copy()
        self.original_visible = self.visible.copy()
        self.original_reflected = self.reflected.copy()
        self.original_infrared = self.infrared.copy()

        # Мощность лазерного излучения, соответствующая данному измерению.
        self.power = power

    # ------------------------------------------------------------------
    # Восстановление исходных сигналов
    # ------------------------------------------------------------------

    def restore_unknown(self):
        self.unknown = self.original_unknown.copy()

    def restore_visible(self):
        self.visible = self.original_visible.copy()

    def restore_reflected(self):
        self.reflected = self.original_reflected.copy()

    def restore_infrared(self):
        self.infrared = self.original_infrared.copy()

    def restore_all(self):
        """Восстановить все каналы к исходному состоянию."""
        self.restore_unknown()
        self.restore_visible()
        self.restore_reflected()
        self.restore_infrared()

    # ------------------------------------------------------------------
    # Визуализация временных сигналов
    # ------------------------------------------------------------------

    def plot_data(self):
        """
        Построить временные реализации основных трёх каналов:
        visible, reflected, infrared.
        """
        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

        channels = {
            "visible": {
                "values": self.visible,
                "color": "#66130F",
                "title": "Канал видимого излучения",
            },
            "reflected": {
                "values": self.reflected,
                "color": "#B7743B",
                "title": "Канал отражённого излучения",
            },
            "infrared": {
                "values": self.infrared,
                "color": "#142421",
                "title": "Канал инфракрасного излучения",
            },
        }

        for ax, channel in zip(axes, channels.values()):
            ax.plot(
                self.time,
                channel["values"],
                color=channel["color"],
                linewidth=0.4,
            )

            ax.set_title(channel["title"], fontsize=12, loc="left")
            ax.set_ylabel("Значение АЦП")
            ax.grid(True, alpha=0.25, linewidth=0.8)

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        axes[-1].set_xlabel("Номер отсчёта")

        fig.suptitle(
            f"Сигналы фотодиодной системы: {self.filename}",
            fontsize=14,
            fontweight="bold",
        )

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig("photodiode_time_signals.png", dpi=600)
        plt.show()

    # ------------------------------------------------------------------
    # Служебные методы для расчёта признаков
    # ------------------------------------------------------------------

    def _safe_div(self, numerator, denominator):
        """
        Безопасное деление.

        Если знаменатель равен нулю, возвращается NaN.
        Это удобнее, чем получать ошибку или бесконечность.
        """
        if denominator == 0:
            return np.nan
        return numerator / denominator

    def _rms(self, x):
        """Среднеквадратичное значение сигнала."""
        return np.sqrt(np.mean(x ** 2))

    def _energy(self, x):
        """Энергия сигнала как сумма квадратов отсчётов."""
        return np.sum(x ** 2)

    def _iqr(self, x):
        """Межквартильный размах."""
        return np.percentile(x, 75) - np.percentile(x, 25)

    def _snr(self, x):
        """
        Условная оценка отношения сигнал/шум.

        В качестве уровня сигнала используется RMS,
        в качестве уровня шума — стандартное отклонение.
        """
        return self._safe_div(self._rms(x), np.std(x))

    def _spike_count(self, x, k=5):
        """
        Число выраженных всплесков сигнала.

        Всплеском считается отсчёт, превышающий mean + k * std.
        """
        threshold = np.mean(x) + k * np.std(x)
        return np.sum(x > threshold)

    def _signal_entropy(self, x, bins=2048):
        """
        Энтропия распределения амплитуд сигнала.

        Признак характеризует сложность/разброс распределения
        значений сигнала во временной области.
        """
        hist, _ = np.histogram(x, bins=bins, density=True)
        hist = hist[hist > 0]
        return entropy(hist)

    def _corr(self, x, y):
        """
        Коэффициент корреляции между двумя сигналами.
        """
        return np.corrcoef(x, y)[0, 1]

    def _time_features(self, x, prefix):
        """
        Рассчитать набор базовых временных признаков для одного канала.
        """
        return {
            f"{prefix}_mean": np.mean(x),
            f"{prefix}_std": np.std(x),
            f"{prefix}_rms": self._rms(x),
            f"{prefix}_min": np.min(x),
            f"{prefix}_max": np.max(x),
            f"{prefix}_peak_to_peak": np.ptp(x),
            f"{prefix}_sum": np.sum(x),
            f"{prefix}_energy": self._energy(x),
            f"{prefix}_skewness": skew(x),
            f"{prefix}_kurtosis": kurtosis(x),
            f"{prefix}_iqr": self._iqr(x),
            f"{prefix}_snr": self._snr(x),
            f"{prefix}_entropy": self._signal_entropy(x),
            f"{prefix}_spike_count": self._spike_count(x),
        }

    def _interchannel_features(self, visible, reflected, infrared):
        """
        Рассчитать межканальные признаки для visible, reflected и infrared.
        """
        visible_mean = np.mean(visible)
        reflected_mean = np.mean(reflected)
        infrared_mean = np.mean(infrared)

        visible_energy = self._energy(visible)
        reflected_energy = self._energy(reflected)
        infrared_energy = self._energy(infrared)

        return {
            "visible_to_infrared_mean_ratio": self._safe_div(visible_mean, infrared_mean),
            "visible_to_reflected_mean_ratio": self._safe_div(visible_mean, reflected_mean),
            "infrared_to_reflected_mean_ratio": self._safe_div(infrared_mean, reflected_mean),

            "visible_to_infrared_energy_ratio": self._safe_div(visible_energy, infrared_energy),
            "visible_to_reflected_energy_ratio": self._safe_div(visible_energy, reflected_energy),
            "infrared_to_reflected_energy_ratio": self._safe_div(infrared_energy, reflected_energy),

            "corr_visible_reflected": self._corr(visible, reflected),
            "corr_visible_infrared": self._corr(visible, infrared),
            "corr_reflected_infrared": self._corr(reflected, infrared),
        }

    # ------------------------------------------------------------------
    # Свойства: признаки visible-канала
    # ------------------------------------------------------------------

    @property
    def visible_mean(self):
        return np.mean(self.visible)

    @property
    def visible_std(self):
        return np.std(self.visible)

    @property
    def visible_rms(self):
        return self._rms(self.visible)

    @property
    def visible_min(self):
        return np.min(self.visible)

    @property
    def visible_max(self):
        return np.max(self.visible)

    @property
    def visible_peak_to_peak(self):
        return np.ptp(self.visible)

    @property
    def visible_sum(self):
        return np.sum(self.visible)

    @property
    def visible_energy(self):
        return self._energy(self.visible)

    @property
    def visible_skewness(self):
        return skew(self.visible)

    @property
    def visible_kurtosis(self):
        return kurtosis(self.visible)

    @property
    def visible_iqr(self):
        return self._iqr(self.visible)

    @property
    def visible_snr(self):
        return self._snr(self.visible)

    @property
    def visible_entropy(self):
        return self._signal_entropy(self.visible)

    @property
    def visible_spike_count(self):
        return self._spike_count(self.visible)

    # ------------------------------------------------------------------
    # Свойства: признаки reflected-канала
    # ------------------------------------------------------------------

    @property
    def reflected_mean(self):
        return np.mean(self.reflected)

    @property
    def reflected_std(self):
        return np.std(self.reflected)

    @property
    def reflected_rms(self):
        return self._rms(self.reflected)

    @property
    def reflected_min(self):
        return np.min(self.reflected)

    @property
    def reflected_max(self):
        return np.max(self.reflected)

    @property
    def reflected_peak_to_peak(self):
        return np.ptp(self.reflected)

    @property
    def reflected_sum(self):
        return np.sum(self.reflected)

    @property
    def reflected_energy(self):
        return self._energy(self.reflected)

    @property
    def reflected_skewness(self):
        return skew(self.reflected)

    @property
    def reflected_kurtosis(self):
        return kurtosis(self.reflected)

    @property
    def reflected_iqr(self):
        return self._iqr(self.reflected)

    @property
    def reflected_snr(self):
        return self._snr(self.reflected)

    @property
    def reflected_entropy(self):
        return self._signal_entropy(self.reflected)

    @property
    def reflected_spike_count(self):
        return self._spike_count(self.reflected)

    # ------------------------------------------------------------------
    # Свойства: признаки infrared-канала
    # ------------------------------------------------------------------

    @property
    def infrared_mean(self):
        return np.mean(self.infrared)

    @property
    def infrared_std(self):
        return np.std(self.infrared)

    @property
    def infrared_rms(self):
        return self._rms(self.infrared)

    @property
    def infrared_min(self):
        return np.min(self.infrared)

    @property
    def infrared_max(self):
        return np.max(self.infrared)

    @property
    def infrared_peak_to_peak(self):
        return np.ptp(self.infrared)

    @property
    def infrared_sum(self):
        return np.sum(self.infrared)

    @property
    def infrared_energy(self):
        return self._energy(self.infrared)

    @property
    def infrared_skewness(self):
        return skew(self.infrared)

    @property
    def infrared_kurtosis(self):
        return kurtosis(self.infrared)

    @property
    def infrared_iqr(self):
        return self._iqr(self.infrared)

    @property
    def infrared_snr(self):
        return self._snr(self.infrared)

    @property
    def infrared_entropy(self):
        return self._signal_entropy(self.infrared)

    @property
    def infrared_spike_count(self):
        return self._spike_count(self.infrared)

    # ------------------------------------------------------------------
    # Межканальные свойства
    # ------------------------------------------------------------------

    @property
    def visible_to_infrared_mean_ratio(self):
        return self._safe_div(self.visible_mean, self.infrared_mean)

    @property
    def visible_to_reflected_mean_ratio(self):
        return self._safe_div(self.visible_mean, self.reflected_mean)

    @property
    def infrared_to_reflected_mean_ratio(self):
        return self._safe_div(self.infrared_mean, self.reflected_mean)

    @property
    def visible_to_infrared_energy_ratio(self):
        return self._safe_div(self.visible_energy, self.infrared_energy)

    @property
    def visible_to_reflected_energy_ratio(self):
        return self._safe_div(self.visible_energy, self.reflected_energy)

    @property
    def infrared_to_reflected_energy_ratio(self):
        return self._safe_div(self.infrared_energy, self.reflected_energy)

    @property
    def corr_visible_reflected(self):
        return self._corr(self.visible, self.reflected)

    @property
    def corr_visible_infrared(self):
        return self._corr(self.visible, self.infrared)

    @property
    def corr_reflected_infrared(self):
        return self._corr(self.reflected, self.infrared)

    # ------------------------------------------------------------------
    # Глобальные признаки всего сигнала
    # ------------------------------------------------------------------

    @property
    def get_features(self):
        """
        Получить глобальные признаки для всего активного участка сигнала.
        """
        features = {
            "filename": self.filename,
            "power": self.power,
        }

        features.update(self._time_features(self.visible, "visible"))
        features.update(self._time_features(self.reflected, "reflected"))
        features.update(self._time_features(self.infrared, "infrared"))

        features.update(
            self._interchannel_features(
                self.visible,
                self.reflected,
                self.infrared,
            )
        )

        return features

    # ------------------------------------------------------------------
    # Оконные временные признаки
    # ------------------------------------------------------------------

    def get_window_features(self, window_size=1000, step=500):
        """
        Рассчитать временные признаки в скользящих окнах.

        window_size — длина окна в отсчётах;
        step — шаг окна в отсчётах.
        """
        rows = []
        window_index = 0
        n = len(self.visible)

        for begin in range(0, n - window_size + 1, step):
            end = begin + window_size

            visible_window = self.visible[begin:end]
            reflected_window = self.reflected[begin:end]
            infrared_window = self.infrared[begin:end]

            row = {
                "filename": self.filename,
                "power": self.power,
                "window_index": window_index,
                "begin": begin,
                "end": end,
            }

            row.update(self._time_features(visible_window, "visible"))
            row.update(self._time_features(reflected_window, "reflected"))
            row.update(self._time_features(infrared_window, "infrared"))

            row.update(
                self._interchannel_features(
                    visible_window,
                    reflected_window,
                    infrared_window,
                )
            )

            rows.append(row)
            window_index += 1

        return rows

    # ------------------------------------------------------------------
    # FFT-признаки
    # ------------------------------------------------------------------

    def _fft_features(self, x, prefix, fs=1):
        """
        Рассчитать FFT-признаки для одного окна одного канала.

        Перед расчётом FFT сигнал центрируется и нормируется на стандартное
        отклонение. Это позволяет анализировать не абсолютный уровень сигнала,
        а относительную структуру его флуктуаций.
        """
        x = np.asarray(x, dtype=float)

        # Удаление постоянной составляющей
        x = x - np.mean(x)

        # Нормировка на стандартное отклонение.
        # Если сигнал постоянный, нормировка не выполняется.
        x_std = np.std(x)
        if x_std != 0:
            x = x / x_std

        n = len(x)

        spectrum = np.fft.rfft(x)
        frequencies = np.fft.rfftfreq(n, d=1 / fs)

        magnitude = np.abs(spectrum)
        power = magnitude ** 2

        total_energy = np.sum(power)

        # Поиск доминирующей частоты без учёта нулевой частоты
        if len(power) > 1:
            dominant_index = np.argmax(power[1:]) + 1
        else:
            dominant_index = 0

        dominant_frequency = frequencies[dominant_index]
        peak_magnitude = magnitude[dominant_index]

        max_freq = frequencies.max()

        # Грубое деление спектра на низкую, среднюю и высокую области
        low_mask = frequencies <= 0.2 * max_freq
        mid_mask = (frequencies > 0.2 * max_freq) & (frequencies <= 0.6 * max_freq)
        high_mask = frequencies > 0.6 * max_freq

        low_energy = np.sum(power[low_mask])
        mid_energy = np.sum(power[mid_mask])
        high_energy = np.sum(power[high_mask])

        if total_energy == 0:
            spectral_centroid = np.nan
            low_ratio = np.nan
            mid_ratio = np.nan
            high_ratio = np.nan
        else:
            spectral_centroid = np.sum(frequencies * power) / total_energy
            low_ratio = low_energy / total_energy
            mid_ratio = mid_energy / total_energy
            high_ratio = high_energy / total_energy

        high_to_low_ratio = self._safe_div(high_energy, low_energy)

        return {
            f"{prefix}_fft_total_energy": total_energy,
            f"{prefix}_fft_low_energy": low_energy,
            f"{prefix}_fft_mid_energy": mid_energy,
            f"{prefix}_fft_high_energy": high_energy,
            f"{prefix}_fft_high_to_low_ratio": high_to_low_ratio,
            f"{prefix}_fft_dominant_frequency": dominant_frequency,
            f"{prefix}_fft_spectral_centroid": spectral_centroid,
            f"{prefix}_fft_peak_magnitude": peak_magnitude,
            f"{prefix}_fft_low_energy_ratio": low_ratio,
            f"{prefix}_fft_mid_energy_ratio": mid_ratio,
            f"{prefix}_fft_high_energy_ratio": high_ratio,
        }

    def get_window_fft_features(self, window_size=1000, step=500, fs=1):
        """
        Рассчитать FFT-признаки в скользящих окнах.
        """
        rows = []
        window_index = 0
        n = len(self.visible)

        for begin in range(0, n - window_size + 1, step):
            end = begin + window_size

            visible_window = self.visible[begin:end]
            reflected_window = self.reflected[begin:end]
            infrared_window = self.infrared[begin:end]

            row = {
                "filename": self.filename,
                "power": self.power,
                "window_index": window_index,
                "begin": begin,
                "end": end,
            }

            row.update(self._fft_features(visible_window, "visible", fs=fs))
            row.update(self._fft_features(reflected_window, "reflected", fs=fs))
            row.update(self._fft_features(infrared_window, "infrared", fs=fs))

            rows.append(row)
            window_index += 1

        return rows