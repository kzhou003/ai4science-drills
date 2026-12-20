"""B1 · 周期边界的 linked-cell 邻居表（多体系 batch） — your implementation (run ./check.sh b1).

原子势模型（UMA、MACE、Orb）的第一步永远是“找出每个原子 cutoff 半径内的邻居”，把原子图建出来。
朴素做法两两算距离，O(N²)；TorchSim 的 `torch_nl_linked_cell` 把盒子切成边长 ≥ cutoff 的小格子，
每个原子只和自己格子及 26 个相邻格子里的原子比较，O(N)。MD 每一步都要重建（或更新）邻居表，
所以它常常是推理之外最大的开销。

约定：
- 每个体系是一个立方周期盒，边长 box[s]；原子 i 属于体系 system_idx[i]，坐标 positions[i]
  可以在盒子外（未 wrap）。不同体系之间永远不是邻居。
- 只支持 box[s] >= 2*cutoff（最小像约定下每对原子至多一个像在 cutoff 内），否则抛 ValueError。
- 一对邻居记为 (i, j, shift)：shift 是 3 个整数，使 positions[j] + shift*box - positions[i] 是
  最小像位移，且其长度 < cutoff（严格小于）。i != j；(i, j) 和 (j, i) 都要出现。
- 返回的 pairs 按 (i, j) 升序排序（shift 作为元组跟在后面）。
- 格子数 nc = floor(box / cutoff)（至少 1）。nc < 3 时，相邻格子的 -1/0/+1 偏移会绕回到同一个格子，
  必须去重，否则同一对原子会被数两次。
- n_checks：实际计算距离的原子对次数（有序对，含 i 与 j 交换），用来说明 cell list 省了多少工作。

API
    brute_force_pairs(positions, system_idx, box, cutoff) -> list           given：O(N²) 参考实现
    cell_list_pairs(positions, system_idx, box, cutoff) -> (pairs, n_checks)
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Sequence


def _min_image(pi, pj, L):
    """返回 (位移向量, shift)：pj + shift*L - pi 落在 [-L/2, L/2]。"""
    d = [pj[k] - pi[k] for k in range(3)]
    shift = tuple(-round(d[k] / L) for k in range(3))
    vec = [d[k] + shift[k] * L for k in range(3)]
    return vec, shift


def brute_force_pairs(positions, system_idx, box, cutoff) -> list:
    """O(N²) 参考：对每个有序对算最小像距离。"""
    out = []
    n = len(positions)
    for i in range(n):
        for j in range(n):
            if i == j or system_idx[i] != system_idx[j]:
                continue
            L = box[system_idx[i]]
            vec, shift = _min_image(positions[i], positions[j], L)
            if math.sqrt(sum(v * v for v in vec)) < cutoff:
                out.append((i, j, shift))
    return sorted(out)


def cell_list_pairs(positions: Sequence, system_idx: Sequence[int], box: Sequence[float],
                    cutoff: float):
    """linked-cell 邻居搜索。返回 (排好序的 pairs, n_checks)。"""
    raise NotImplementedError("cell_list_pairs")
