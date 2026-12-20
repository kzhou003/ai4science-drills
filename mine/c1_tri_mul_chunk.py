"""C1 · 三角乘法更新：分块计算与 chunk size 调优 — your implementation (run ./check.sh c1).

AlphaFold3 类模型（OpenFold3、Boltz、Chai、Protenix）的主干对 N×N 的 pair 表示反复做“三角乘法更新”：
    outgoing:  p[i, j, c] = Σ_k a[i, k, c] · b[j, k, c]
    incoming:  p[i, j, c] = Σ_k a[k, i, c] · b[k, j, c]
计算 O(N³·C)，结果 O(N²·C)。长序列时显存先爆。OpenFold3 的 `_combine_projections` 支持
`_inplace_chunk_size`：按行分块计算，把结果写回 a 的存储，峰值临时显存从 N²·C 降到 chunk·N·C；
`ChunkSizeTuner` 用二分搜索找“不 OOM 的最大 chunk size”，并按输入形状缓存结果。

这道题用 numpy 实现两种计算和调优器，用 MemTracker 记录临时显存（按 8 字节一个元素计）。

规则（测试会检查）：
- tri_mul(a, b, outgoing=True)：形状 (N, N, C) → (N, N, C)，按上面的公式；
  tracker 不为 None 时，记一次 N·N·C 的临时分配（输出），返回前不释放（输出交给调用方）。
- tri_mul_chunked(a, b, chunk, outgoing=True, tracker=None)：返回的数组与 tri_mul 的结果相同
  （1e-9 内），并且和 a 共享内存（结果写回 a 的存储，不另开 N×N×C 的输出）。
  incoming 时先把 a、b 按前两维转置成视图，再按 outgoing 的方式分块（转置不计显存），
  返回写回后的那个转置视图。
  每个块分配一个 rows×N×C 的临时数组（rows = 本块实际行数，最后一块可能不足 chunk），
  写回后立刻释放。chunk <= 0 抛 ValueError。
- MemTracker（given）：alloc(n_elems)、free(n_elems)、current、peak（单位：字节）。
- ChunkSizeTuner.tune(fn, signature, max_chunk)：
  * 候选 = [1, 2, 4, …]（不超过 max_chunk 的所有 2 的幂），若 max_chunk 不是 2 的幂再把它追加在末尾。
  * fn(chunk) 抛 RuntimeError 视为“这个 chunk 太大”，正常返回视为可行。
  * 二分方式与 OpenFold3 相同：lo=0, hi=len(候选), i=len-1；当 lo < i < hi 时测试候选[i]，
    可行则 lo=i，否则 hi=i；i=(lo+hi)//2。返回候选[lo]。注意：候选[0]=1 被假定可行，从不测试。
  * 按 (signature, max_chunk) 缓存：命中缓存时不调用 fn。
  * calls 属性记录 fn 被调用的总次数。

API
    MemTracker()                                       given
    tri_mul(a, b, outgoing=True, tracker=None) -> ndarray
    tri_mul_chunked(a, b, chunk, outgoing=True, tracker=None) -> ndarray（与 a 共享内存）
    ChunkSizeTuner().tune(fn, signature, max_chunk) -> int；.calls
"""
from __future__ import annotations

import numpy as np

ELEM_BYTES = 8


class MemTracker:
    """记录临时显存：alloc/free 按元素数，current/peak 按字节。"""

    def __init__(self) -> None:
        self.current = 0
        self.peak = 0

    def alloc(self, n_elems: int) -> None:
        self.current += n_elems * ELEM_BYTES
        self.peak = max(self.peak, self.current)

    def free(self, n_elems: int) -> None:
        self.current -= n_elems * ELEM_BYTES


def tri_mul(a: np.ndarray, b: np.ndarray, outgoing: bool = True, tracker: MemTracker | None = None):
    """一次算出整个 p。"""
    raise NotImplementedError("tri_mul")


def tri_mul_chunked(a: np.ndarray, b: np.ndarray, chunk: int, outgoing: bool = True,
                    tracker: MemTracker | None = None):
    """按行分块，结果写回 a 的存储；返回结果（outgoing 时就是 a，incoming 时是 a 的转置视图）。"""
    raise NotImplementedError("tri_mul_chunked")


class ChunkSizeTuner:
    def __init__(self) -> None:
        raise NotImplementedError("ChunkSizeTuner.__init__")

    def tune(self, fn, signature, max_chunk: int) -> int:
        """二分找出不抛 RuntimeError 的最大候选 chunk。"""
        raise NotImplementedError("ChunkSizeTuner.tune")
