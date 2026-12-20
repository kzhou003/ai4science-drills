"""B2 · MoLE 线性层：从逐体系循环到分组批量 — your implementation (run ./check.sh b2).

UMA（fairchem）的 MoLE（mixture of linear experts）层：每个体系 s 有一组专家系数 C[s, :]，
它的线性层权重是 W_s = Σ_e C[s,e] · W[e]。一个 batch 里的原子行按体系连续排列（sizes 给出每个
体系的行数）。fairchem 的 `MOLE.forward` 对每个体系发一次 matmul：issue #2305 实测 64 个体系时
每次前向多出约 3,700 次小 matmul，A100 被 CPU 发 kernel 的速度卡住，反而比 A2000 慢。
提议的修复：按行数排序，把行数相近的体系分组，每组 padding 后发一次批量 matmul（bmm）。

这道题用 numpy 复刻两条路径，并用 LaunchCounter 数“kernel launch”。

规则（测试会检查）：
- 输入 x 的形状 (rows, in)。sizes[s] 是体系 s 的行数，体系按顺序排列，sum(sizes) 是全局行数。
  y[r] = x[r] @ W_s.T (+ bias)，s 是第 r 行所属体系。
- mole_loop(x, W, C, sizes, counter, bias=None, start=0)：x 可以只是全局行 [start, start+len(x))
  的一个片段（激活检查点会把输入切块）。只对和这个片段有交集的体系计算，每个非空交集算一次
  counter.launch("mm")。返回形状 (len(x), out)。
- plan_groups(sizes, max_pad=2.0)：忽略行数为 0 的体系；其余按行数从大到小排序（行数相同按下标
  从小到大）；顺序扫描，把下一个体系加入当前组的条件是：加入后 len(组) * 组内最大行数 <=
  max_pad * 组内行数之和；否则开新组。返回 list[list[体系下标]]，组和组内都按扫描顺序。
- mole_grouped(x, W, C, sizes, counter, bias=None, max_pad=2.0)：只处理完整输入（start=0）。
  每组：把组内各体系的行放进 (组大小, 最大行数, in) 的零填充数组，取出对应的 W_s 堆成
  (组大小, out, in)，做一次批量 matmul，counter.launch("bmm")，再把有效行写回原位置。
  结果与 mole_loop 在 1e-9 内一致；launch 次数 = 组数。
- mixed_weights(W, C) 返回 (S, out, in) 的 W_s（given；它本身算一次 einsum，不计入 launch）。

API
    LaunchCounter()                                    given：.launch(name)、.counts（dict）、.total
    mixed_weights(W, C) -> ndarray                     given
    mole_loop(x, W, C, sizes, counter, bias=None, start=0) -> ndarray
    plan_groups(sizes, max_pad=2.0) -> list[list[int]]
    mole_grouped(x, W, C, sizes, counter, bias=None, max_pad=2.0) -> ndarray
"""
from __future__ import annotations

from collections import Counter

import numpy as np


class LaunchCounter:
    """数 kernel launch：每次 launch(name) 计一次。"""

    def __init__(self) -> None:
        self.counts: Counter = Counter()

    def launch(self, name: str) -> None:
        self.counts[name] += 1

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def mixed_weights(W: np.ndarray, C: np.ndarray) -> np.ndarray:
    """W: (E, out, in)，C: (S, E) → 每个体系的混合权重 (S, out, in)。"""
    return np.einsum("eoi,se->soi", W, C)


def mole_loop(x, W, C, sizes, counter: LaunchCounter, bias=None, start: int = 0):
    """fairchem MOLE.forward 的循环版本（支持激活检查点切出来的片段）。"""
    raise NotImplementedError("mole_loop")


def plan_groups(sizes, max_pad: float = 2.0) -> list[list[int]]:
    """按行数分组，保证每组 padding 后的行数 <= max_pad × 实际行数。"""
    raise NotImplementedError("plan_groups")


def mole_grouped(x, W, C, sizes, counter: LaunchCounter, bias=None, max_pad: float = 2.0):
    """分组批量版本：每组一次 bmm。"""
    raise NotImplementedError("mole_grouped")
