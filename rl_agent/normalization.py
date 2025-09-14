import numpy as np


class RunningMeanStd:
    # 动态的计算平均值和标准差
    def __init__(self, shape):  # shape:the dimension of input data
        self.n = 0
        self.mean = np.zeros(shape)
        self.S = np.zeros(shape)
        self.std = np.sqrt(self.S)

    def update(self, x):
        x = np.array(x)
        self.n += 1
        if self.n == 1:
            self.mean = x
            self.std = x
        else:
            old_mean = self.mean.copy()
            self.mean = old_mean + (x - old_mean) / self.n
            self.S = self.S + (x - old_mean) * (x - self.mean)
            self.std = np.sqrt(self.S / self.n)


class Normalization:
    def __init__(self, shape):
        # 实例化RunningMeanStd类
        self.running_ms = RunningMeanStd(shape=shape)

    def __call__(self, x, update=True):
        # 是否更新平均值和std。在评估过程中，update=False
        # 当评估的时候，使用的是训练的时候的mean和std。所以当使用了归一化之后，评估时的输入也要进行归一化。归一化以训练完结的数值为准。
        if update:
            self.running_ms.update(x)
        x = (x - self.running_ms.mean) / (self.running_ms.std + 1e-8)

        return x  # numpy类型


class RewardScaling:
    def __init__(self, shape, gamma):
        self.shape = shape  # reward shape=1
        self.gamma = gamma  # 折扣因子
        self.running_ms = RunningMeanStd(shape=self.shape)  # 实时计算平均值和标准差
        self.R = np.zeros(self.shape)  # array([0.])  用于存放已获得的累积折扣奖励

    def __call__(self, x):
        self.R = self.gamma * self.R + x  # 计算已获得的累积折扣奖励
        self.running_ms.update(self.R)  # 对累积折扣奖励实时计算平均值和方差
        x = x / (self.running_ms.std + 1e-8)  # 将当前奖励除以根据已获得累积折扣奖励计算的标准差
        return x  # 返回一个

    def reset(self):  # When an trajectory is done,we should reset 'self.R'
        self.R = np.zeros(self.shape)