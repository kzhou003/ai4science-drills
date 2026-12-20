"""B3 · 显存估计、装箱与 in-flight 批调度 — reference solution.

TorchSim 把成百上千个体系拼成一个 batch 一起做 MD / 结构弛豫（原子势推理的“continuous batching”）。
它用“memory scaler”估计每个体系占多少显存，再：
- 离线：`to_constant_volume_bins` 用 best-fit decreasing 把体系装进容量为 max_scaler 的箱子；
- 在线：`InFlightAutoBatcher` 让收敛的体系离开 batch，空出来的预算按队列顺序放新体系进来。
issue #644 报告 autobatcher 用不满显存——这道题让你看到“队头阻塞”是原因之一。

规则（测试会检查）：
- memory_scaler(n_atoms, volume_nm3, metric)：metric "n_atoms" → n_atoms；
  "n_atoms_x_density" → n_atoms² / volume_nm3（volume <= 0 时退化为 n_atoms）；其它值抛 ValueError。
- best_fit_decreasing(weights, max_volume)：weights 是 {id: weight}。按 weight 从大到小处理
  （相同 weight 保持输入顺序）；放进“放得下的箱子中当前最满的那个”（同样满取下标小的），都放不下
  就开新箱。任何 weight > max_volume 抛 ValueError。返回 list[dict]（每个箱子 {id: weight}，
  箱子按创建顺序，箱内按放入顺序）。
- InFlightBatcher(scalers, max_scaler, max_iterations=None, skip_ahead=False)：scalers[i] 是体系 i 的
  memory scaler，体系按 0..n-1 排队。
  * first_batch() 返回第一个 batch 的体系 id 列表。
  * 准入规则：按队列顺序看队头；放得下（当前总和 + scaler <= max_scaler）就放入并继续；放不下时，
    skip_ahead=False 立即停止（队头阻塞，TorchSim 的默认行为）；skip_ahead=True 则跳过它继续往后找
    能放下的（被跳过的仍留在队列原位置）。队头元素单独就超过 max_scaler 时抛 ValueError。
  * next_batch(converged)：converged 与当前 batch 的顺序一一对应。先给 batch 中每个体系的迭代计数
    +1；converged 为 True 或迭代数 >= max_iterations 的体系完成，按 batch 顺序记入 completed；
    剩下的保持原相对顺序，再按准入规则补充新体系（追加在末尾）。返回 (新 batch, 本轮完成的 id 列表)。
    全部处理完时新 batch 为 []。converged 长度不对抛 ValueError。
  * utilization()：当前 batch 的 scaler 之和 / max_scaler。
  * completed_order：至今所有完成的 id，按完成顺序。

API
    memory_scaler(n_atoms, volume_nm3, metric) -> float
    best_fit_decreasing(weights, max_volume) -> list[dict]
    InFlightBatcher(scalers, max_scaler, max_iterations=None, skip_ahead=False)
        .first_batch() -> list[int]
        .next_batch(converged) -> (list[int], list[int])
        .utilization() -> float
        .completed_order -> list[int]
"""
from __future__ import annotations

from typing import Sequence


def memory_scaler(n_atoms: int, volume_nm3: float, metric: str) -> float:
    """估计显存占用的代理指标。"""
    # 半径截断的模型，边数 ≈ 原子数 × 每个原子的邻居数 ∝ n × 密度 = n²/V。
    # 固定邻居数的模型直接用 n。都只是“相对大小”，真正的上限 max_scaler 要靠实测
    # （TorchSim 的 estimate_max_memory_scaler 会逐步加大 batch 直到 OOM）。
    if metric == "n_atoms":
        return float(n_atoms)
    if metric == "n_atoms_x_density":
        return n_atoms * n_atoms / volume_nm3 if volume_nm3 > 0 else float(n_atoms)
    raise ValueError(f"unknown metric {metric!r}")


def best_fit_decreasing(weights: dict, max_volume: float) -> list[dict]:
    """离线装箱：大的先放，放进放得下的最满箱子。"""
    items = list(weights.items())
    for k, w in items:
        if w > max_volume:
            raise ValueError(f"item {k} weight {w} exceeds bin volume {max_volume}")
    # sorted 是稳定排序：相同 weight 保持输入顺序，保证结果确定。
    items.sort(key=lambda kv: -kv[1])
    bins: list[dict] = []
    sums: list[float] = []
    for k, w in items:
        fits = [b for b, s in enumerate(sums) if s + w <= max_volume]
        if fits:
            # best fit：选剩余空间最小的箱子，大块空间留给后面可能出现的大物体。
            # max 在并列时返回第一个，也就是下标最小的箱子。
            b = max(fits, key=lambda i: sums[i])
        else:
            b = len(bins)
            bins.append({})
            sums.append(0.0)
        bins[b][k] = w
        sums[b] += w
    return bins


class InFlightBatcher:
    def __init__(self, scalers: Sequence[float], max_scaler: float,
                 max_iterations: int | None = None, skip_ahead: bool = False) -> None:
        self.scalers = list(scalers)
        self.max_scaler = max_scaler
        self.max_iterations = max_iterations
        self.skip_ahead = skip_ahead
        self.pending = list(range(len(self.scalers)))   # 排队中的体系，保持原顺序
        self.current: list[int] = []
        self.iterations = [0] * len(self.scalers)
        self.completed_order: list[int] = []

    def _admit(self) -> None:
        total = sum(self.scalers[i] for i in self.current)
        if self.pending and self.scalers[self.pending[0]] > self.max_scaler:
            # 永远放不下的体系必须报错，否则它会一直堵在队头，调度器空转。
            raise ValueError(f"system {self.pending[0]} alone exceeds max_scaler")
        kept = []
        stopped = False
        for i in self.pending:
            if stopped:
                kept.append(i)
                continue
            s = self.scalers[i]
            if total + s <= self.max_scaler:
                self.current.append(i)
                total += s
            elif self.skip_ahead:
                # 跳过放不下的，继续找小的：利用率更高，但大体系可能一直被小体系“插队”而饿死；
                # 生产系统通常加老化（等待越久优先级越高）来折中。
                kept.append(i)
            else:
                # 队头阻塞：TorchSim 的 _admit_groups 在这里 break。顺序公平、实现简单，
                # 代价是队头的大体系放不下时，后面放得下的小体系也只能等——显存用不满。
                kept.append(i)
                stopped = True
        self.pending = kept

    def first_batch(self) -> list[int]:
        self._admit()
        return list(self.current)

    def next_batch(self, converged: Sequence[bool]):
        if len(converged) != len(self.current):
            raise ValueError(f"{len(converged)=} != batch size {len(self.current)}")
        done, keep = [], []
        for i, c in zip(self.current, converged):
            self.iterations[i] += 1
            if c or (self.max_iterations is not None and self.iterations[i] >= self.max_iterations):
                done.append(i)
            else:
                keep.append(i)
        self.current = keep
        self.completed_order += done
        self._admit()
        return list(self.current), done

    def utilization(self) -> float:
        return sum(self.scalers[i] for i in self.current) / self.max_scaler
