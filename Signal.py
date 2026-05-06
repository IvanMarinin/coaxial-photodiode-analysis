import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import skew, kurtosis, entropy
from scipy.signal import savgol_filter, medfilt, butter, filtfilt

class Signal:
    """
    Класс для хранения и оконного анализа сигналов коаксиальной
    фотодиодной системы.

    Основной объект анализа — окно сигнала. Для каждого окна рассчитываются
    временные, межканальные и FFT-признаки.
    """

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
        h_i=None,
    ):
        self.filename = filename
        self.header = header

        self.time = np.array(time, dtype=float)

        self.unknown = np.array(unknown, dtype=float)
        self.visible = np.array(visible, dtype=float)
        self.reflected = np.array(reflected, dtype=float)
        self.infrared = np.array(infrared, dtype=float)

        self.original_visible = self.visible.copy()
        self.original_reflected = self.reflected.copy()
        self.original_infrared = self.infrared.copy()

        self.power = power
        self.h_i = h_i

    def restore_signals(self):
        """
        Восстановить исходные сигналы после фильтрации.
        """
        self.visible = self.original_visible.copy()
        self.reflected = self.original_reflected.copy()
        self.infrared = self.original_infrared.copy()

    # ------------------------------------------------------------------
    # Визуализация
    # ------------------------------------------------------------------

    def plot_data(self, output_file="photodiode_time_signals.png", show=True):
        """
        Построить временные реализации трёх основных каналов.
        """
        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

        channels = [
            {
                "name": "visible",
                "title": "Канал видимого излучения",
                "values": self.visible,
                "color": "#66130F",
            },
            {
                "name": "reflected",
                "title": "Канал отражённого излучения",
                "values": self.reflected,
                "color": "#B7743B",
            },
            {
                "name": "infrared",
                "title": "Канал инфракрасного излучения",
                "values": self.infrared,
                "color": "#142421",
            },
        ]

        for ax, channel in zip(axes, channels):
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
        plt.savefig(output_file, dpi=600)

        if show:
            plt.show()
        else:
            plt.close()

    # ------------------------------------------------------------------
    # Служебные методы
    # ------------------------------------------------------------------

    def _safe_div(self, numerator, denominator):
        """
        Безопасное деление.
        """
        if denominator == 0:
            return np.nan
        return numerator / denominator

    def _rms(self, x):
        """
        Среднеквадратичное значение сигнала.
        """
        return np.sqrt(np.mean(x ** 2))

    def _energy(self, x):
        """
        Энергия сигнала.
        """
        return np.sum(x ** 2)

    def _iqr(self, x):
        """
        Межквартильный размах.
        """
        return np.percentile(x, 75) - np.percentile(x, 25)

    def _snr(self, x):
        """
        Условная оценка отношения сигнал/шум.
        """
        return self._safe_div(self._rms(x), np.std(x))

    def _spike_count(self, x, k=5):
        """
        Число выраженных всплесков сигнала.
        """
        threshold = np.mean(x) + k * np.std(x)
        return np.sum(x > threshold)

    def _signal_entropy(self, x, bins=512):
        """
        Энтропия распределения амплитуд сигнала.
        """
        hist, _ = np.histogram(x, bins=bins, density=True)
        hist = hist[hist > 0]

        if len(hist) == 0:
            return np.nan

        return entropy(hist)

    def _corr(self, x, y):
        """
        Коэффициент корреляции между двумя сигналами.
        """
        if np.std(x) == 0 or np.std(y) == 0:
            return np.nan

        return np.corrcoef(x, y)[0, 1]

    def _defect_label(self):
        """
        Бинарная метка по h_i.

        h_i = 0  — полное проплавление;
        h_i > 0  — неполное проплавление.
        """
        if self.h_i is None:
            return None

        if np.isclose(self.h_i, 0):
            return "full_penetration"

        return "incomplete_penetration"

    # ------------------------------------------------------------------
    # Временные признаки
    # ------------------------------------------------------------------

    def _time_features(self, x, prefix):
        """
        Рассчитать временные признаки одного канала в пределах окна.
        """
        return {
            f"{prefix}_mean": np.mean(x),
            f"{prefix}_std": np.std(x),
            f"{prefix}_rms": self._rms(x),
            f"{prefix}_min": np.min(x),
            f"{prefix}_max": np.max(x),
            f"{prefix}_peak_to_peak": np.ptp(x),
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
        Рассчитать межканальные признаки в пределах окна.
        """
        visible_mean = np.mean(visible)
        reflected_mean = np.mean(reflected)
        infrared_mean = np.mean(infrared)

        visible_energy = self._energy(visible)
        reflected_energy = self._energy(reflected)
        infrared_energy = self._energy(infrared)

        return {
            "visible_to_infrared_mean_ratio": self._safe_div(
                visible_mean,
                infrared_mean,
            ),
            "visible_to_reflected_mean_ratio": self._safe_div(
                visible_mean,
                reflected_mean,
            ),
            "infrared_to_reflected_mean_ratio": self._safe_div(
                infrared_mean,
                reflected_mean,
            ),
            "visible_to_infrared_energy_ratio": self._safe_div(
                visible_energy,
                infrared_energy,
            ),
            "visible_to_reflected_energy_ratio": self._safe_div(
                visible_energy,
                reflected_energy,
            ),
            "infrared_to_reflected_energy_ratio": self._safe_div(
                infrared_energy,
                reflected_energy,
            ),
            "corr_visible_reflected": self._corr(visible, reflected),
            "corr_visible_infrared": self._corr(visible, infrared),
            "corr_reflected_infrared": self._corr(reflected, infrared),
        }

    # ------------------------------------------------------------------
    # FFT-признаки
    # ------------------------------------------------------------------

    def _fft_features(self, x, prefix, fs=1):
        """
        Рассчитать FFT-признаки одного канала в пределах окна.
        """
        x = np.asarray(x, dtype=float)

        # Удаляем постоянную составляющую
        x = x - np.mean(x)

        # Нормируем сигнал, чтобы сравнивать структуру колебаний
        x_std = np.std(x)
        if x_std != 0:
            x = x / x_std

        n = len(x)

        spectrum = np.fft.rfft(x)
        frequencies = np.fft.rfftfreq(n, d=1 / fs)

        magnitude = np.abs(spectrum)
        power = magnitude ** 2

        total_energy = np.sum(power)

        if len(power) > 1:
            dominant_index = np.argmax(power[1:]) + 1
        else:
            dominant_index = 0

        dominant_frequency = frequencies[dominant_index]
        peak_magnitude = magnitude[dominant_index]

        max_freq = frequencies.max()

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

    # ------------------------------------------------------------------
    # Основной метод оконного анализа
    # ------------------------------------------------------------------

    def get_window_features(self, window_size=1000, step=500, fs=1):
        """
        Рассчитать признаки для всех окон сигнала.

        В таблицу включаются:
        - служебные параметры окна;
        - временные признаки;
        - межканальные признаки;
        - FFT-признаки.
        """
        rows = []
        n = len(self.visible)
        window_index = 0

        for begin in range(0, n - window_size + 1, step):
            end = begin + window_size

            visible_window = self.visible[begin:end]
            reflected_window = self.reflected[begin:end]
            infrared_window = self.infrared[begin:end]

            row = {
                "filename": self.filename,
                "power": self.power,
                "h_i": self.h_i,
                "defect_label": self._defect_label(),
                "window_index": window_index,
                "begin": begin,
                "end": end,
            }

            # Временные признаки
            row.update(self._time_features(visible_window, "visible"))
            row.update(self._time_features(reflected_window, "reflected"))
            row.update(self._time_features(infrared_window, "infrared"))

            # Межканальные признаки
            row.update(
                self._interchannel_features(
                    visible_window,
                    reflected_window,
                    infrared_window,
                )
            )

            # Частотные признаки
            row.update(self._fft_features(visible_window, "visible", fs=fs))
            row.update(self._fft_features(reflected_window, "reflected", fs=fs))
            row.update(self._fft_features(infrared_window, "infrared", fs=fs))

            rows.append(row)
            window_index += 1

        return rows

    # ------------------------------------------------------------------
    # Методы фильтрации
    # ------------------------------------------------------------------

    def median_filter(self, kernel_size=5, visible=True, reflected=False, infrared=True):
        """
        Применить медианный фильтр к выбранным каналам.

        По умолчанию reflected не фильтруется, так как этот канал
        и так чрезмерно информативен для текущего набора данных.
        """
        if visible:
            self.visible = medfilt(self.visible, kernel_size=kernel_size)

        if reflected:
            self.reflected = medfilt(self.reflected, kernel_size=kernel_size)

        if infrared:
            self.infrared = medfilt(self.infrared, kernel_size=kernel_size)

    def savgol_filter(self, window_length=31, polyorder=3, visible=True, reflected=False, infrared=True):
        """
        Применить фильтр Савицкого--Голея к выбранным каналам.

        window_length должен быть нечётным числом.
        """
        if visible:
            self.visible = savgol_filter(
                self.visible,
                window_length=window_length,
                polyorder=polyorder,
            )

        if reflected:
            self.reflected = savgol_filter(
                self.reflected,
                window_length=window_length,
                polyorder=polyorder,
            )

        if infrared:
            self.infrared = savgol_filter(
                self.infrared,
                window_length=window_length,
                polyorder=polyorder,
            )

    def butter_lowpass_filter(self, normal_cutoff=0.1, order=4, visible=True, reflected=False, infrared=True):
        """
        Применить низкочастотный фильтр Баттерворта к выбранным каналам.

        normal_cutoff задаётся относительно частоты Найквиста:
        0.1 означает 10 % от максимальной частоты дискретного спектра.
        """
        b, a = butter(
            N=order,
            Wn=normal_cutoff,
            btype="low",
            analog=False,
        )

        if visible:
            self.visible = filtfilt(b, a, self.visible)

        if reflected:
            self.reflected = filtfilt(b, a, self.reflected)

        if infrared:
            self.infrared = filtfilt(b, a, self.infrared)