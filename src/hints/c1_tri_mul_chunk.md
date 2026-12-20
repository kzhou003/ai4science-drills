lede: AlphaFold3 类模型的 pair 表示是 N×N，三角乘法更新的输出一次全算出来就是 N²·C 的临时显存。按行分块、写回输入的存储，峰值降到 chunk·N·C；再用二分搜索找出“不 OOM 的最大 chunk”。
# C1 · 三角乘法更新：分块计算与 chunk size 调优

## 题面速览

- **在系统中的位置**：OpenFold3 的 [[openfold3:openfold3/core/model/layers/triangular_multiplicative_update.py@BaseTriangleMultiplicativeUpdate._combine_projections|_combine_projections]] 支持 `_inplace_chunk_size`：分块做 einsum 并写回 `a`。[[openfold3:openfold3/core/utils/chunk_utils.py@ChunkSizeTuner|ChunkSizeTuner]] 在推理时二分搜索可行的 chunk size，并按输入形状缓存。
- **你要实现**：`tri_mul`（outgoing / incoming）、`tri_mul_chunked`、`ChunkSizeTuner.tune`。`MemTracker` 已经给出。
- **难点在这几条规则**：
  1. outgoing：`p[i,j,c] = Σ_k a[i,k,c]·b[j,k,c]`；incoming：`p[i,j,c] = Σ_k a[k,i,c]·b[k,j,c]`。
  2. 分块结果写回 a 的存储（返回值与 a 共享内存）；incoming 先转置成视图再按 outgoing 处理。
  3. 每块的临时数组用完立刻释放；最后一块可能不足 chunk。
  4. 调优的二分方式和 OpenFold3 完全相同，候选 1 被假定可行、从不测试。

**验收要点**：两个公式 · 各种 chunk 下结果一致且与 a 共享内存 · b 不被改动 · 峰值显存 N²C vs chunk·N·C · 最后一块更小 · chunk ≤ 0 报错 · 二分找到最大可行候选 · 先试最大值 · 非 2 的幂上限 · 候选 1 不测试 · 按 (形状, 上限) 缓存 · 试探次数是对数级。

## 直觉与类比

::: callout analogy 小桌子上抄大表格
你要把一张 N×N 的大表填满，但桌子只放得下几行。做法是一次只算几行：p 的第 i 行只需要 a 的第 i 行和整张 b。算完这几行就把它们写在 a 原来那几行的位置上——a 的那几行以后再也用不到了，等于“擦掉旧草稿、原地写答案”。b 是每一行都要参考的“字典”，不能擦。
:::

## 图解：分块与写回

::: flow outgoing 分块计算
cfg cw=200 rh=96 nw=160
n a 0 0 "a 的第 lo..hi 行" "chunk×N×C" k=acc
n b 0 1 "整个 b" "N×N×C，只读" k=vio
n blk 1 0.5 "einsum 一块" "临时 chunk×N×C" k=warn
n wb 2 0.5 "写回 a 的这几行" "然后释放临时数组" k=pass
n nx 3 0.5 "下一块" "lo += chunk" k=ghost
e a -> blk
e b -> blk
e blk -> wb
e wb -> nx dash
cap: 峰值临时显存从 N·N·C 降到 chunk·N·C。代价是 kernel 数变多（N/chunk 次）——这就是为什么要找“不 OOM 的最大 chunk”，而不是总用 1。
:::

## 逐步演示

::: steps N = 384、C = 128、float64，显存预算 20 MiB
::: flow
cfg cw=170 rh=84 nw=130
n c256 0 0 "试 256" "OOM" k=todo
n c16 1 0 "试 16" "可行" k=pass
n c64 2 0 "试 64" "OOM" k=todo
n c32 3 0 "试 32" "可行" k=pass
e c256 -> c16
e c16 -> c64
e c64 -> c32
:::
--- step 不分块要多少 {hl=c256}
整个输出 384×384×128×8 字节 = 144 MiB；chunk = 64 时临时数组只有 24 MiB，chunk = 32 时 12 MiB。
--- step 候选与第一次试探 {hl=c256}
max_chunk = 256 → 候选 `[1, 2, 4, …, 256]`（9 个）。lo = 0，hi = 9，i = 8：先试 256，OOM → hi = 8。
--- step 二分 {hl=c16,c64}
i = (0+8)//2 = 4：试 16，可行 → lo = 4。i = 6：试 64（24 MiB），OOM → hi = 6。
--- step 收敛 {hl=c32}
i = 5：试 32（12 MiB），可行 → lo = 5；i = 5 不再满足 lo < i，结束。返回 32，共试了 `[256, 16, 64, 32]` 四次。同样的形状再调一次，直接命中缓存，不再调用。
:::

## 易错点

- **把结果写回 b。** b 的每一行都被后续块使用，写回会污染结果；`test_b_is_left_untouched` 会抓到。
- **incoming 写回后返回 a 本身。** 写进的是转置视图，a 的布局是 pᵀ；要返回那个视图。
- **临时数组算成 chunk 而不是实际行数。** 最后一块不足 chunk 时峰值统计不同，`test_last_chunk_may_be_smaller` 会抓到。
- **忘记 free。** `tracker.current` 最后不为 0。
- **二分从中间开始试**，或者把候选 1 也测了：试探序列和测试不一致。
- **只按形状缓存，忽略 max_chunk。** 同一形状不同上限要重新调。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
t = MemTracker(); tri_mul(a, b, tracker=t); t.peak           # 384*384*128*8
t = MemTracker(); tri_mul_chunked(a, b, 64, tracker=t); t.peak  # 64*384*128*8
tuner = ChunkSizeTuner()
tuner.tune(fn, (384, 128), 256)     # 32，试探 [256, 16, 64, 32]
tuner.tune(fn, (384, 128), 256)     # 32，命中缓存，不再调用 fn
```

#### 关键问题

1. 为什么可以写回 a，却不能写回 b？
2. incoming 为什么可以转化为 outgoing？
3. OpenFold3 的二分为什么先试最大的候选？
4. 候选 1 不测试，有什么风险？
:::

::: hint 2 思路与常见坑
- `tri_mul`：`np.einsum("ikc,jkc->ijc", a, b)` 或 `"kic,kjc->ijc"`；tracker 记一次 N·N·C。
- `tri_mul_chunked`：`av = a if outgoing else a.transpose(1,0,2)`，b 同理；`for lo in range(0, n, chunk)`：alloc → `block = einsum(av[lo:hi], bv)` → `av[lo:hi] = block` → free；返回 `av`。
- `tune`：缓存命中直接返回；构造候选；`lo, hi, i = 0, len, len-1`；`while lo < i < hi`；可行 `lo = i` 否则 `hi = i`；`i = (lo+hi)//2`。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. p 的第 i 行只依赖 a 的第 i 行；算完第 lo..hi 行之后，这些 a 行不会再被读取。b 的每一行都参与所有行的计算，必须完整保留。
2. incoming 的 `a[k,i]` 就是转置后的 `aᵀ[i,k]`，所以 incoming(a, b) = outgoing(aᵀ, bᵀ)。转置只改 stride，不复制。
3. 大 chunk 最快（kernel 少）。先试最大的，如果可行一次就结束；只有在 OOM 时才往小的方向二分。
4. 如果连 chunk = 1 都 OOM，调优器仍返回 1，错误要到真正运行时才暴露。生产代码应该在这里给出明确的错误或者切换到更省显存的路径（比如 CPU offload）。
:::
:::

## 参考解

::: solution solutions/c1_tri_mul_chunk.py
{{code: solutions/c1_tri_mul_chunk.py}}
:::

## 面试官追问 & 对照源码

- OpenFold3 的完整推理路径 [[openfold3:openfold3/core/model/layers/triangular_multiplicative_update.py@TriangleMultiplicativeUpdate._inference_forward|_inference_forward]] 还把 a、b 的投影本身也分块，甚至在 a、b 共用一块缓冲区时分两半处理。为什么 a 与 b 共享内存时“原地写回”会出错？
- cuEquivariance 提供融合的三角乘法 kernel，kernel 级最高约 5× 加速。融合 kernel 和分块各自解决什么问题？能不能同时用？
- 调优器缓存的是“去掉张量内容、只保留 shape 和 dtype”的参数树：[[openfold3:openfold3/core/utils/chunk_utils.py@ChunkSizeTuner.tune_chunk_size|tune_chunk_size]]。如果显存被别的进程占用了一部分，缓存的结果还安全吗？
- 不同长度的请求混在一起时，每种长度都要调一次。结合 C2 的分桶，你会怎么减少调优次数？
