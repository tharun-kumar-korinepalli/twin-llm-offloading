import bisect
import math

import numpy as np
from river.drift import ADWIN


class EmpiricalPit:
    def __init__(self, sample):
        self.s = np.sort(np.asarray(sample, dtype=float)).tolist()
        self.scale = 1.0 / (2.0 * len(self.s))

    def __call__(self, x):
        return (bisect.bisect_left(self.s, x) + bisect.bisect_right(self.s, x)) * self.scale


class ExponentialPit:
    def __init__(self, rate):
        self.rate = float(rate)

    def __call__(self, x):
        return 1.0 - math.exp(-self.rate * x)


class Identity:
    def __call__(self, x):
        return float(x)


class TimeBuffer:
    def __init__(self, capacity=1024):
        self.data = np.empty(capacity)
        self.n = 0

    def append(self, t):
        if self.n == len(self.data):
            self.data = np.concatenate([self.data, np.empty(len(self.data))])
        self.data[self.n] = t
        self.n += 1

    def keep_last(self, width):
        width = max(1, min(int(width), self.n))
        self.data[:width] = self.data[self.n - width:self.n]
        self.n = width
        return float(self.data[0])

    def clear(self):
        self.n = 0


class Monitor:
    def __init__(self, name, adwin_args, delta):
        self.name = name
        self.args = dict(adwin_args)
        self.args["delta"] = delta
        self.pit = None
        self.det = None
        self.times = TimeBuffer()
        self.window_start = -math.inf
        self.detections = []

    def reset(self, pit):
        self.pit = pit
        self.det = ADWIN(**self.args)
        self.times.clear()

    def add(self, t, x):
        if self.pit is None:
            return False
        self.det.update(self.pit(x))
        self.times.append(t)
        width = int(self.det.width)
        if width < self.times.n:
            self.window_start = self.times.keep_last(width)
        if self.det.drift_detected:
            self.detections.append(t)
            return True
        return False


def bonferroni(delta, streams):
    return delta / streams
