from scipy.signal import savgol_filter
import numpy as np
from scipy.signal import butter, filtfilt, lfilter_zi, lfilter


def SavgolFilter_(data):
    """
    :param data: numpy array, shape (n_frames, n_joints, 3)
    Apply Savitzky-Golay filter to data.
    """
    data_fil = data.copy()
    for i in range(data.shape[1]):
        for j in range(3):
            data_fil[:, i, j] = savgol_filter(data[:, i, j], 99, 3)
    return data_fil


def ButterworthFilter_(data):
    """
    :param data: numpy array, shape (n_frames, n_joints, 3)
    :param cutoff_freq: int, cutoff frequency of the filter
    :param sampling_rate: int, sampling rate of the data
    Apply Butterworth filter to data.
    """
    data_fil = data.copy()
    for i in range(data.shape[1]):
        for j in range(3):
            butterworth_filter = ButterworthFilter(order=2, cutoff_freq=20, sampling_rate=60)
            data_fil[:, i, j] = butterworth_filter.filter(data[:, i, j])
    return data_fil
    
    
class ClippingMovingAverageFilter:
    def __init__(self, num_dimensions, window_size, amplitude_limit):
        """
        初始化移动平均滤波器，并添加限幅功能。
        :param num_dimensions: 数据的维度。
        :param window_size: 窗口大小。
        :param amplitude_limit: 允许的最大变化幅度。
        """
        self.num_dimensions = num_dimensions
        self.window_size = window_size
        self.amplitude_limit = amplitude_limit
        self.window = np.zeros((window_size, num_dimensions))
        self.index = 0
        self.last_data = np.zeros(num_dimensions)

    def filter(self, data):
        """
        对单个数据点（多维向量）应用移动平均滤波器，并实施限幅。
        :param data: 输入数据点（多维向量）。
        :return: 滤波后的数据点（多维向量）。
        """
        # 实施限幅
        delta = data - self.last_data
        limited_delta = np.clip(delta, -self.amplitude_limit, self.amplitude_limit)
        data = self.last_data + limited_delta

        # 更新滤波器状态
        self.window[self.index % self.window_size] = data
        self.index += 1
        self.last_data = data

        # 计算窗口内所有数据的平均值
        return np.mean(self.window, axis=0) if self.index >= self.window_size else np.mean(self.window[:self.index], axis=0)


class MovingAverageFilter:
    def __init__(self, num_dimensions, window_size):
        """
        初始化移动平均滤波器。
        :param num_dimensions: 数据的维度。
        :param window_size: 窗口大小。
        """
        self.num_dimensions = num_dimensions
        self.window_size = window_size
        self.window = np.zeros((window_size, num_dimensions))
        self.index = 0

    def filter(self, data):
        """
        对单个数据点（多维向量）应用移动平均滤波器。
        :param data: 输入数据点（多维向量）。
        :return: 滤波后的数据点（多维向量）。
        """
        self.window[self.index % self.window_size] = data
        self.index += 1
        # 计算窗口内所有数据的平均值
        return np.mean(self.window, axis=0) if self.index >= self.window_size else np.mean(self.window[:self.index], axis=0)


class ButterworthFilter:
    def __init__(self, order=2, cutoff_freq=10, sampling_rate=60):
        """
        初始化巴特沃斯滤波器。
        :param order: 滤波器的阶数。
        :param cutoff_freq: 截止频率。
        :param sampling_rate: 采样率。
        """
        self.order = order
        self.cutoff_freq = cutoff_freq
        self.sampling_rate = sampling_rate
        self.b, self.a = butter(self.order, self.cutoff_freq / (0.5 * sampling_rate), btype='low', analog=False)

    def filter(self, data):
        """
        对输入数据应用巴特沃斯低通滤波器。
        :param data: 输入数据（时间序列），每行是一个时刻的数据。
        :return: 滤波后的数据。
        """
        return filtfilt(self.b, self.a, data, axis=0)


class RealTimeButterworthFilter:
    def __init__(self, num_dimensions, order=2, cutoff_freq=10, sampling_rate=60):
        """
        初始化实时巴特沃斯滤波器。
        :param num_dimensions: 数据的维度。
        :param order: 滤波器的阶数。
        :param cutoff_freq: 截止频率。
        :param sampling_rate: 采样率。
        """
        self.num_dimensions = num_dimensions
        nyquist = 0.5 * sampling_rate
        normal_cutoff = cutoff_freq / nyquist
        self.b, self.a = butter(order, normal_cutoff, btype='low', analog=False)
        self.zi = [lfilter_zi(self.b, self.a) for _ in range(self.num_dimensions)]
        self.last_data = np.zeros(num_dimensions)

    def filter(self, data):
        """
        对单个数据点（多维向量）应用巴特沃斯低通滤波器。
        :param data: 输入数据点（多维向量）。
        :return: 滤波后的数据点（多维向量）。
        """
        filtered_data = np.zeros(self.num_dimensions)
        for i in range(self.num_dimensions):
            filtered_data[i], self.zi[i] = lfilter(self.b, self.a, [data[i]], zi=self.zi[i])
        
        return filtered_data
