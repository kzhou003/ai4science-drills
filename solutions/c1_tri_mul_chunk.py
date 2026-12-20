"""C1 · 三角乘法更新：分块计算与 chunk size 调优 — reference solution.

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
    n, _, c = a.shape
    if tracker is not None:
        tracker.alloc(n * n * c)        # 整个 N×N×C 的输出同时存在
    if outgoing:
        return np.einsum("ikc,jkc->ijc", a, b)
    return np.einsum("kic,kjc->ijc", a, b)


def tri_mul_chunked(a: np.ndarray, b: np.ndarray, chunk: int, outgoing: bool = True,
                    tracker: MemTracker | None = None):
    """按行分块，结果写回 a 的存储；返回结果（outgoing 时就是 a，incoming 时是 a 的转置视图）。"""
    if chunk <= 0:
        raise ValueError("chunk must be positive")
    n, _, c = a.shape
    # incoming 等价于对转置后的 a、b 做 outgoing。转置只是改 stride 的视图，不复制。
    # 写回时也要写进同一个视图，这样 a 本身被正确覆盖。
    av = a if outgoing else a.transpose(1, 0, 2)
    bv = b if outgoing else b.transpose(1, 0, 2)
    # 为什么能原地写回？p 的第 i 行只依赖 av 的第 i 行和整个 bv。算完一块行之后，这些 av 行不再
    # 被任何后续块读取，可以安全覆盖；bv 必须完整保留，所以只能覆盖 a、不能覆盖 b。
    # 若 a 和 b 是同一块内存（自乘），原地写会破坏后续块的输入——真实代码对此有专门的处理。
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        rows = hi - lo
        if tracker is not None:
            tracker.alloc(rows * n * c)
        block = np.einsum("ikc,jkc->ijc", av[lo:hi], bv)
        av[lo:hi] = block
        if tracker is not None:
            tracker.free(rows * n * c)
    return av


class ChunkSizeTuner:
    def __init__(self) -> None:
        self.cache: dict = {}
        self.calls = 0

    def tune(self, fn, signature, max_chunk: int) -> int:
        """二分找出不抛 RuntimeError 的最大候选 chunk。"""
        key = (signature, max_chunk)
        if key in self.cache:
            # 形状相同就复用：真实推理里同一个模型会对同样长度的输入调用成百上千次，
            # 每次都试跑一遍代价太大。OpenFold3 缓存的是“去掉张量内容、只留 shape/dtype”的参数树。
            return self.cache[key]
        cands = []
        p = 1
        while p <= max_chunk:
            cands.append(p)
            p *= 2
        if cands[-1] < max_chunk:
            cands.append(max_chunk)

        def viable(cs: int) -> bool:
            self.calls += 1
            try:
                fn(cs)
                return True
            except RuntimeError:          # CUDA OOM 在 PyTorch 里是 RuntimeError 的子类
                return False

        # 与 OpenFold3 _determine_favorable_chunk_size 相同的二分：先试最大的候选。
        # 候选[0] 被假定可行、从不测试——如果连 chunk=1 都 OOM，调优器仍返回 1，
        # 错误会在真正运行时才暴露。这是一个值得在面试里指出的假设。
        lo, hi, i = 0, len(cands), len(cands) - 1
        while lo < i < hi:
            if viable(cands[i]):
                lo = i
            else:
                hi = i
            i = (lo + hi) // 2
        self.cache[key] = cands[lo]
        return cands[lo]
