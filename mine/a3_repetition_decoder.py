"""A3 · 重复码的最小权匹配解码与逻辑错误率 — your implementation (run ./check.sh a3).

量子纠错要在微秒级时间内把“校验结果（syndrome）”翻译成“该翻转哪些比特（correction）”。
PyMatching 用最小权完美匹配（MWPM）做这件事，Riverlane 的产品就是把它做成实时硬件。
这道题在最简单的码——一维重复码——上实现带权 MWPM，并用蒙特卡洛估计逻辑错误率。

模型（比特翻转噪声，测量无误差）：
- n 个数据比特排成一行，比特 i 独立地以概率 p[i] 翻转（error[i] = 1）。
- n-1 个校验：syndrome[j] = error[j] XOR error[j+1]（j = 0..n-2）。syndrome 为 1 的校验叫“缺陷”。
- 匹配图是一条线：校验 j-1 和 j 之间的边就是数据比特 j；最左的比特 0 连接校验 0 和“左边界”，
  最右的比特 n-1 连接校验 n-2 和“右边界”。边权 w[i] = log((1-p[i])/p[i])（given：edge_weights）。

规则（测试会检查）：
- matching_cost(syndrome, w)：把所有缺陷两两配对或各自连到边界，总代价最小值。
  缺陷 a<b 配对的代价 = w[a+1] + … + w[b]；缺陷 a 连左边界 = w[0] + … + w[a]，连右边界 =
  w[a+1] + … + w[n-1]。没有缺陷时代价为 0。
- decode(syndrome, w) 返回长度 n 的 0/1 列表 correction：把匹配中每条路径上的数据比特翻转
  （配对 a,b 翻 a+1..b；左边界翻 0..a；右边界翻 a+1..n-1），多条路径重叠处按异或抵消。
  correction 的 syndrome 必须等于输入 syndrome，且其代价等于 matching_cost。
- 平局规则：同代价时优先“和前一个缺陷配对”，其次“连左边界”，最后“连右边界”。
- logical_error_rate(p, shots, seed)：rng = random.Random(seed)；每个 shot 依次对 i = 0..n-1 抽
  rng.random() < p[i] 决定 error[i]；解码后 residual = error XOR correction。residual 的 syndrome
  一定全 0，所以它要么全 0（成功）要么全 1（逻辑错误）。返回逻辑错误次数 / shots。

API
    edge_weights(p) -> list[float]                      given
    syndrome(error) -> list[int]
    matching_cost(syndrome, w) -> float
    decode(syndrome, w) -> list[int]
    logical_error_rate(p, shots, seed) -> float
"""
from __future__ import annotations

import math
import random
from typing import Sequence


def edge_weights(p: Sequence[float]) -> list[float]:
    """每个数据比特的边权 log((1-p)/p)：越可能翻转，权越小，越“便宜”。"""
    return [math.log((1 - pi) / pi) for pi in p]


def syndrome(error: Sequence[int]) -> list[int]:
    """相邻数据比特的奇偶校验。"""
    raise NotImplementedError("syndrome")




def matching_cost(synd: Sequence[int], w: Sequence[float]) -> float:
    """最小匹配代价。"""
    raise NotImplementedError("matching_cost")


def decode(synd: Sequence[int], w: Sequence[float]) -> list[int]:
    """返回 correction（长度 n 的 0/1 列表）。"""
    raise NotImplementedError("decode")


def logical_error_rate(p: Sequence[float], shots: int, seed: int) -> float:
    """蒙特卡洛估计逻辑错误率（抽样顺序见模块 docstring）。"""
    raise NotImplementedError("logical_error_rate")
