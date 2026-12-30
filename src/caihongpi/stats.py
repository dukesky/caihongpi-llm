"""胜率、置信区间和一致率。全部按题目 bootstrap。"""

from typing import NamedTuple

import numpy as np


class CI(NamedTuple):
    mean: float
    low: float
    high: float


def win_rate_ci(scores: list[float], n_boot: int = 10_000, seed: int = 0) -> CI:
    """平均分和 95% 置信区间。每道题一个分数，对题目有放回地重抽。"""
    if not len(scores):
        raise ValueError("没有分数")
    x = np.asarray(scores, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(x), size=(n_boot, len(x)))
    low, high = np.percentile(x[picks].mean(axis=1), [2.5, 97.5])
    return CI(float(x.mean()), float(low), float(high))


def paired_diff_ci(a: list[float], b: list[float], n_boot: int = 10_000, seed: int = 0) -> CI:
    """同一批题上 a − b 的平均差。先逐题相减再重抽，题目难度的影响会抵消。"""
    if len(a) != len(b):
        raise ValueError(f"两组题数不同：{len(a)} 和 {len(b)}")
    return win_rate_ci(list(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)), n_boot, seed)


def agreement(human: list[str], judge: list[str]) -> CI:
    """裁判和人的一致率。去掉人选平局的题；裁判选平局算一半。"""
    if len(human) != len(judge):
        raise ValueError(f"两组题数不同：{len(human)} 和 {len(judge)}")
    return win_rate_ci([0.5 if j == "tie" else float(h == j) for h, j in zip(human, judge) if h != "tie"])
