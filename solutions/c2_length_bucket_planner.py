"""C2 · 显存模型、长度分桶与 OOM 二分重试 — reference solution.

结构模型的批推理（虚拟筛选要对大量复合物跑预测）和 LLM serving 很不一样：没有 KV cache，但 pair
表示是 N×N，单个样本的显存 ≈ a·N² + b·N + c，长度差两倍显存差四倍。常见做法：
- 按 token 数分桶（padding 到桶长），同一桶内凑 batch，batch 大小由显存预算决定；
- 估计不准时真的 OOM：把 batch 对半拆开重试，拆到单个样本仍 OOM 才判失败；
- 有失败就必须让进程返回非零退出码（Boltz issue #167：OOM 后打印警告、跳过 batch，
  命令却“成功”退出，脚本和调度系统根本不知道没出结果）。

规则（测试会检查）：
- bucket_len(n, buckets)：buckets 升序；返回 >= n 的最小桶长；n 超过最大桶时返回 n 本身。
- plan(requests, buckets, budget, mem_fn, max_batch)：requests 是 [(id, n_tokens)]，按到达顺序。
  每个请求的桶长 L = bucket_len(n)。同一 L 的请求按到达顺序依次装 batch，batch 容量
  B = min(max_batch, floor(budget / mem_fn(L)))。B == 0 的请求放进 too_big（按到达顺序），不进 batch。
  返回 Plan(batches, too_big, padding_tokens)：batches 是 [(L, [id…])]，先按 L 升序，同一 L 内按装入顺序；
  padding_tokens = 所有 batch 中 Σ(L - n)。
- execute(plan, true_mem_fn, budget)：按 plan.batches 的顺序执行。一个 batch 的真实显存 =
  len(batch) × true_mem_fn(L)，大于 budget 即 OOM：n_ooms += 1，把 batch 拆成前 ceil(k/2) 个和后面的，
  先执行前半再执行后半（递归）；单个请求 OOM 则记入 failed。
  返回 Report(succeeded, failed, n_ooms, exit_code)：succeeded / failed 按执行顺序；
  exit_code = 1 若 failed 或 plan.too_big 非空，否则 0。

API
    Plan(batches, too_big, padding_tokens)               given（NamedTuple）
    Report(succeeded, failed, n_ooms, exit_code)         given（NamedTuple）
    quadratic_mem(a, b, c) -> mem_fn                     given：返回 n ↦ a·n² + b·n + c
    bucket_len(n, buckets) -> int
    plan(requests, buckets, budget, mem_fn, max_batch) -> Plan
    execute(plan, true_mem_fn, budget) -> Report
"""
from __future__ import annotations

import bisect
from collections import defaultdict
from typing import Callable, NamedTuple, Sequence


class Plan(NamedTuple):
    batches: list
    too_big: list
    padding_tokens: int


class Report(NamedTuple):
    succeeded: list
    failed: list
    n_ooms: int
    exit_code: int


def quadratic_mem(a: float, b: float, c: float) -> Callable[[int], float]:
    """单样本显存模型：pair 表示 O(N²)、单序列表示 O(N)、常数项（权重、workspace）。"""
    return lambda n: a * n * n + b * n + c


def bucket_len(n: int, buckets: Sequence[int]) -> int:
    """>= n 的最小桶长；超过最大桶就按实际长度。"""
    # 桶太细：batch 凑不满、编译/图捕获的形状太多；桶太粗：padding 浪费 O(L²-n²) 的显存和算力。
    i = bisect.bisect_left(buckets, n)
    return buckets[i] if i < len(buckets) else n


def plan(requests, buckets: Sequence[int], budget: float, mem_fn, max_batch: int) -> Plan:
    by_len: dict[int, list] = defaultdict(list)
    too_big = []
    for rid, n in requests:
        L = bucket_len(n, buckets)
        if int(budget // mem_fn(L)) == 0:
            # 单个都放不下：提前拒绝比“试了再 OOM”便宜得多，也能给出明确的错误原因。
            too_big.append(rid)
        else:
            by_len[L].append((rid, n))
    batches = []
    padding = 0
    for L in sorted(by_len):
        cap = min(max_batch, int(budget // mem_fn(L)))
        items = by_len[L]
        for start in range(0, len(items), cap):
            chunk = items[start:start + cap]
            batches.append((L, [rid for rid, _ in chunk]))
            padding += sum(L - n for _, n in chunk)
    return Plan(batches, too_big, padding)


def execute(p: Plan, true_mem_fn, budget: float) -> Report:
    succeeded, failed = [], []
    n_ooms = 0

    def run(L: int, ids: list) -> None:
        nonlocal n_ooms
        if len(ids) * true_mem_fn(L) <= budget:
            succeeded.extend(ids)
            return
        n_ooms += 1
        if len(ids) == 1:
            # 拆到单个仍然 OOM：这个请求在这块卡上就是跑不了，记失败而不是无限重试。
            failed.extend(ids)
            return
        # 对半拆而不是逐个减一：k 个请求最多 O(log k) 层就找到能跑的大小，
        # 每层的 OOM 代价（一次失败的前向）都很贵。
        h = (len(ids) + 1) // 2
        run(L, ids[:h])
        run(L, ids[h:])

    for L, ids in p.batches:
        run(L, ids)
    # 退出码是给机器看的：有任何请求没产出结果就必须非零。只打印警告等于把错误吞掉。
    code = 1 if failed or p.too_big else 0
    return Report(succeeded, failed, n_ooms, code)
